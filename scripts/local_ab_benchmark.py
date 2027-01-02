"""Compare Round 2 policies on two confirmed suites, optionally reusing the archived AB benchmark."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import replace
import json
import math
from pathlib import Path
import random
import time

import numpy as np
import torch

from labyrinth_nn.active_mining.identity import semantic_context_sha256, sha256_file, write_json_atomic
from labyrinth_nn.catalog.schema import GLOBAL_FEAT_NAMES, FeatureCatalog
from labyrinth_nn.data.dataset import build_vocab_maps, collate_battle_batch, featurize_sample, team_features
from labyrinth_nn.data.sample_schema import BattleSample
from labyrinth_nn.data.sim_client import SimClient, SimulationConfig, SimulationError
from labyrinth_nn.models.critic import TwoTowerEnsemble
from labyrinth_nn.train.losses import apply_bucket_calibration, batch_to_device
from local_diag_recall_vs_scoring import (
    OnnxCriticScorer, _team_sig, build_teacher_portfolio, load_role_profiles,
    run_onnx_search, summarize_runs,
)
from local_train_r2_ab import BUNDLE, LOCAL, ROOT, VERSIONS, BaselineOnnx, load_version

HARD_SEED = 20261299
CONFIRM = tuple(range(30001, 30022))
POLICIES = ("baseline", *VERSIONS, "teacher")
PART_B = "part_b_48"
ROLE_FILE = (ROOT.parent / "LimingjieDesktop/desktop/core/src/main/resources/assets/resource-packs"
             / "cn-bilibili/labyrinth-role-decision.json")


class SingleThreadOnnx(OnnxCriticScorer):
    def __init__(self, bundle, catalog):
        self.catalog, self.maps = catalog, build_vocab_maps(catalog)
        sessions = BaselineOnnx(bundle)
        self.sess_a, self.sess_b = sessions.a, sessions.b
        self.a_outputs = [o.name for o in self.sess_a.get_outputs()]
        self.b_outputs = [o.name for o in self.sess_b.get_outputs()]


class TorchScorer:
    """Run the diagnostic beam search against one checkpoint or a temperature-scaled ensemble."""

    def __init__(self, checkpoint, catalog, device="cpu"):
        paths = checkpoint if isinstance(checkpoint, (tuple, list)) else [checkpoint]
        members = [load_version(path, catalog) for path in paths]
        self.device = torch.device(device)
        self.ensemble = TwoTowerEnsemble([model for model, _ in members]).to(self.device)
        # Ensemble.score_teams averages members after each checkpoint's own global temperature.
        self.calibration = members[0][1] if len(members) == 1 else None
        self.catalog, self.maps = catalog, build_vocab_maps(catalog)

    @torch.no_grad()
    def encode_context(self, sample):
        c = self.ensemble.config
        row = featurize_sample(self.catalog, sample, **self.maps, roster_max_len=c.roster_max_len,
                               relic_max_len=c.relic_max_len)
        cache = self.ensemble.encode_context(batch_to_device(collate_battle_batch([row]), self.device))
        return {"sample": sample, "encoded": cache, "unit_affinity": cache["unit_affinity"][0].cpu().numpy(),
                "roster_index": {u: i for i, u in enumerate(row["roster_raw_ids"]) if u},
                "gold": row["global_feats"][GLOBAL_FEAT_NAMES.index("alpha_rupee_norm")],
                "owned": row["global_feats"][GLOBAL_FEAT_NAMES.index("owned_unit_count_25_norm")]}

    @torch.no_grad()
    def score_teams(self, ctx, teams, batch_size=64):
        sample = ctx["sample"]
        result = []
        for start in range(0, len(teams), batch_size):
            rows = []
            for team in teams[start:start + batch_size]:
                row = team_features(self.catalog, team, sample.relic_ids, ctx["gold"], ctx["owned"])
                row["team_roster_pos"] = [ctx["roster_index"].get(u, 0) for u in row["team_unit_ids_sorted"]]
                rows.append(row)
            pred = self.ensemble.score_teams(ctx["encoded"], batch_to_device(collate_battle_batch(rows), self.device))
            p = pred["outcome_probs"]
            if self.calibration is not None:
                p = apply_bucket_calibration(p, [sample.bucket] * len(rows), self.calibration)
            for row, win, rem in zip(rows, p[:, 0].tolist(), pred["win_rem_time"].flatten().tolist(), strict=True):
                ids = [u for u in row["team_unit_ids_sorted"] if u]
                result.append({"team_unit_ids": ids, "team_sig": _team_sig(ids), "p_win": win, "win_rem_time": rem})
        return result


def make_suites(diag, catalog, profiles):
    from local_collect_contrast_data import build_r2_contexts, replay_diagnostic_contexts

    unsupported = {int(u) for u, status in diag["unsupported_units_check"].items() if status != "ok"}
    supported = [u for u in catalog.sorted_unit_ids() if u not in unsupported]
    original = replay_diagnostic_contexts(diag, catalog, profiles)
    if len(original) != 128 or diag["per_bucket"] != 32:
        raise ValueError("expected the 128-context diagnostic")
    quotas = {"boss_3f_d5": 32, "boss_5f_d5": 32, "robot_ex": 64, "special_dual_ex": 64}
    hard = []
    for s in build_r2_contexts(catalog, profiles, supported, quotas, HARD_SEED):
        if s.bucket.endswith("_ex"):
            # The collector alternates tight and broad EX contexts, starting with tight.
            if int(s.context_id.rsplit("_", 1)[1]) % 2:
                continue
            if not 8 <= s.owned_unit_count <= 18 or (s.bucket == "robot_ex" and s.area > 2) or len(s.relic_ids) > 8:
                raise ValueError(f"unexpected tight EX context {s.context_id}")
        cid = f"hard_{HARD_SEED}_{s.context_id}"
        hard.append(replace(s, sample_id=cid, context_id=cid))
    if Counter(s.bucket for s in hard) != dict.fromkeys(quotas, 32):
        raise ValueError("Suite 2 hard quotas differ")
    if len({semantic_context_sha256(s) for s in original + hard}) != 256:
        raise ValueError("duplicate physical context in benchmark")
    return original, hard


def search(scorer, cache, part_b=False):
    return run_onnx_search(scorer, cache, max_candidates=48 if part_b else 384,
                           beam_size=4 if part_b else 8, search_rounds=0 if part_b else 2)


def check_replay(sample, result, archived):
    top = result["top1"]
    if (top["team_sig"] != archived["sig"]
            or not math.isclose(top["p_win"], archived["pred_p_win"], abs_tol=1e-5, rel_tol=1e-5)):
        raise ValueError(f"baseline replay differs for {sample.context_id}: {top['team_sig']} vs {archived['sig']}")


def simulate(client, catalog, sample, teams, seeds):
    """Return results keyed by canonical team. Confirm repeated choices once on identical seeds."""
    candidates = list(dict.fromkeys(tuple(sorted(team)) for team in teams))
    configs = [SimulationConfig(quest=catalog.quests[sample.quest_id], team_unit_ids=list(team),
                                owned_unit_ids=sample.owned_unit_ids, relic_ids=sample.relic_ids,
                                alpha_rupee=sample.alpha_rupee, difficulty=sample.difficulty,
                                use_fixed_random_seed=True, runs=len(seeds), run_seeds=seeds)
               for team in candidates]
    results = {}
    for start in range(0, len(configs), 32):
        chunk = configs[start:start + 32]
        groups = client.simulate_batch_single_runs(chunk, catalog=catalog)
        for config, group in zip(chunk, groups, strict=True):
            if tuple(run.seed for run in group) != tuple(seeds):
                raise ValueError(f"missing, reordered or unexpected confirmation seeds for {sample.context_id}")
            results[_team_sig(config.team_unit_ids)] = summarize_runs(group)
    return results


def select_teacher(client, catalog, profiles, sample, old, part_b, rng):
    teams = build_teacher_portfolio(sample, catalog, profiles, old["ranked"], tuple(part_b["team_unit_ids"]), rng)
    baseline = tuple(sorted(old["top1"]["team_unit_ids"]))

    def order(teams, stats):
        def quality(team):
            row = stats[_team_sig(team)]
            return row["win_rate"], row["mean_damage_ratio"], row["mean_win_rem_time"]
        return sorted(teams, key=quality, reverse=True)

    screen = simulate(client, catalog, sample, teams, (10001, 10002))
    shortlist = list(dict.fromkeys([baseline, *order(teams, screen)]))[:8]
    refine = simulate(client, catalog, sample, shortlist, tuple(range(20001, 20007)))
    return order(shortlist, refine)[0]


def part_b_value(baseline, sample):
    start = time.perf_counter_ns()
    result = search(baseline, baseline.encode_context(sample), part_b=True)
    return result, (time.perf_counter_ns() - start) / 1e6


def head_value(scorer, sample):
    start = time.perf_counter_ns()
    ctx = scorer.encode_context(sample)
    value = ctx["encoded"]["state_value"].item()
    return value, (time.perf_counter_ns() - start) / 1e6, ctx


ARCHIVE_POLICIES = ("baseline", PART_B, "r2a_b", "teacher")
DEFAULT_SIM_PROFILE = ROOT / "configs/sim_profile_round1_cn.json"


def parse_checkpoint_catalogs(spec, known_labels):
    """Parse comma-separated label=catalog.json overrides for multi-catalog checkpoint benchmarks."""
    out = {}
    for entry in spec.split(",") if spec else ():
        label, sep, path = (s.strip() for s in entry.partition("="))
        if not sep or not label or not path or label in out:
            raise ValueError(f"invalid or duplicate checkpoint catalog: {entry}")
        if label not in known_labels:
            raise ValueError(f"checkpoint catalog references unknown model label: {label}")
        out[label] = Path(path)
    return out


def validate_archive_sim_mode(profile, *, resimulate_archived: bool, only_new_policies: bool) -> None:
    """Prevent silently mixing archived AUTO win rates with freshly simulated SET win rates."""
    is_non_auto = bool(profile.get("is_set_mode")) or not bool(profile.get("is_auto_mode", True)) or bool(profile.get("is_seman_mode"))
    if is_non_auto and not (resimulate_archived or only_new_policies):
        raise ValueError(
            "Using --archive-ab with a non-AUTO --sim-profile (e.g. pure SET mode) requires "
            "--only-new-policies or --resimulate-archived so archived AUTO win rates are not mixed with SET results."
        )


def parse_models(checkpoints, ensembles):
    """Parse label=path and grouped ens=label,label declarations without splitting paths on '='."""
    paths, groups = {}, {}
    for entry in checkpoints.split(",") if checkpoints else ():
        label, sep, path = (s.strip() for s in entry.partition("="))
        if not sep or not label or not path or label in paths:
            raise ValueError(f"invalid or duplicate checkpoint: {entry}")
        paths[label] = Path(path)
    for spec in ensembles.split(";") if ensembles else ():
        label = None
        for token in spec.split(","):
            member = token.strip()
            if "=" in member:
                label, member = (s.strip() for s in member.split("=", 1))
                if not label or label in paths or label in groups:
                    raise ValueError(f"invalid or duplicate ensemble label: {label}")
                groups[label] = []
            if label is None or member not in paths or member in groups[label]:
                raise ValueError(f"unknown or duplicate ensemble member: {member}")
            groups[label].append(member)
    reserved = {"baseline", PART_B, "teacher", "state_value", *VERSIONS}
    if reserved.intersection(paths.keys() | groups.keys()) or "r2a_b" in groups:
        raise ValueError("model label conflicts with a built-in benchmark policy")
    return paths, groups


def archived_suites(archive, catalog, *, allow_version_mismatch: bool = False):
    if tuple(archive["confirmation_seeds"]) != CONFIRM or archive["cpu_threads"] != 1:
        raise ValueError("archive requires identical 21 confirmation seeds and single-thread CPU timings")
    suites, seen, ids = {}, set(), set()
    for name in ("suite1", "suite2"):
        rows = archive["records"][name]
        if len(rows) != 128:
            raise ValueError(f"expected 128 archived contexts in {name}")
        suites[name] = []
        for record in rows:
            sample = BattleSample.from_dict(record["context"])
            digest = semantic_context_sha256(sample)
            if digest in seen or sample.context_id in ids:
                raise ValueError(f"duplicate or incompatible archive context {sample.context_id}")
            if not allow_version_mismatch and sample.db_version != catalog.db_version:
                raise ValueError(f"duplicate or incompatible archive context {sample.context_id}")
            if (sample.quest_id not in catalog.quests
                    or not set(sample.owned_unit_ids).issubset(catalog.units)
                    or not set(sample.relic_ids).issubset(catalog.relics)):
                raise ValueError(f"archive context {sample.context_id} references entities absent from catalog")
            seen.add(digest)
            ids.add(sample.context_id)
            choices = dict(record["policies"])
            choices["r2a_b"] = choices[VERSIONS[1]]
            for policy in ARCHIVE_POLICIES:
                choice = choices[policy]
                rate = choice["actual_21"]
                team = set(map(int, choice["sig"].split(",")))
                if (not 0 <= rate <= 1 or not math.isclose(rate * 21, round(rate * 21), abs_tol=1e-8)
                        or len(team) != 5 or not team.issubset(sample.owned_unit_ids)
                        or ("stats" in choice and (choice["stats"]["runs"] != 21 or choice["stats"]["win_rate"] != rate))):
                    raise ValueError(f"invalid archived confirmation for {sample.context_id}/{policy}")
                choices[policy] = {**choice, "source": "archived_21"}
            # Retain the original R2 entries so an enriched archive can still replay the legacy comparison.
            sv_r2a = record["state_value"] if "state_value" in record else record["state_values"]["r2a_b"]
            lat_r2a = (record["latency_ms"]["state_value"] if "state_value" in record["latency_ms"]
                       else record["latency_ms"]["r2a_b"])
            row = {**record, "policies": choices, "state_values": {"r2a_b": sv_r2a},
                   "latency_ms": {**record["latency_ms"], "r2a_b": lat_r2a}}
            suites[name].append((sample, row))
    return suites


def evaluate_new_policies(sample, row, scorers, catalog, client, *, resimulate_policies=(), only_new_policies: bool = False):
    if only_new_policies:
        row = {
            "context": row["context"],
            "policies": {},
            "state_values": {},
            "latency_ms": {},
            "achievable_win_rate": 0.0,
        }
    choices = {}
    for label, scorer in scorers.items():
        start = time.perf_counter_ns()
        cache = scorer.encode_context(sample)
        if "state_value" in cache["encoded"]:
            row["state_values"][label] = cache["encoded"]["state_value"].item()
            row["latency_ms"][label] = (time.perf_counter_ns() - start) / 1e6
        result = search(scorer, cache)
        top = result["top1"]
        choices[label] = dict(sig=top["team_sig"], pred_p_win=top["p_win"], evaluated_candidates=result["evaluated_count"])

    teams_to_sim = [tuple(map(int, c["sig"].split(","))) for c in choices.values()]
    resim_names = [name for name in resimulate_policies if name in row["policies"] and name not in choices]
    for name in resim_names:
        teams_to_sim.append(tuple(map(int, row["policies"][name]["sig"].split(","))))

    if teams_to_sim:
        confirmed = simulate(client, catalog, sample, teams_to_sim, CONFIRM)
        for choice in choices.values():
            stats = confirmed[choice["sig"]]
            choice.update(actual_21=stats["win_rate"], stats=stats, source="simulated_21")
        for name in resim_names:
            old_choice = dict(row["policies"][name])
            stats = confirmed[old_choice["sig"]]
            old_choice.update(actual_21=stats["win_rate"], stats=stats, source="resimulated_21")
            row["policies"][name] = old_choice
        row["policies"].update(choices)
        row["achievable_win_rate"] = max(c["actual_21"] for c in row["policies"].values())
    return row


def compare_context(sample, archived, scorers, catalog, profiles, client, rng):
    baseline, a, b = scorers
    part, part_ms = part_b_value(baseline, sample)
    value, head_ms, b_cache = head_value(b, sample)
    old = search(baseline, baseline.encode_context(sample))
    searches = {"baseline": old, VERSIONS[0]: search(a, a.encode_context(sample)),
                VERSIONS[1]: search(b, b_cache), PART_B: part}
    choices = {}
    for name, result in searches.items():
        top = result["top1"]
        choices[name] = {"sig": top["team_sig"], "pred_p_win": top["p_win"],
                         "evaluated_candidates": result["evaluated_count"]}
    if archived:
        check_replay(sample, old, archived["old_top1"])
        check_replay(sample, part, archived[PART_B])
        choices["teacher"] = {"sig": archived["teacher_top1"]["sig"]}
        for name, key in (("teacher", "teacher_top1"), ("baseline", "old_top1"), (PART_B, PART_B)):
            choices[name]["actual_21"] = archived[key]["actual_21"]
            choices[name]["source"] = "archived_21"
    else:
        teacher = select_teacher(client, catalog, profiles, sample, old, part["top1"], rng)
        choices["teacher"] = {"sig": _team_sig(teacher)}
    fresh = [row for row in choices.values() if "actual_21" not in row]
    confirmed = simulate(client, catalog, sample, [tuple(map(int, row["sig"].split(","))) for row in fresh], CONFIRM)
    for row in fresh:
        row.update(actual_21=confirmed[row["sig"]]["win_rate"], source="simulated_21", stats=confirmed[row["sig"]])
    return {"context": sample.to_dict(), "policies": choices, "state_value": value,
            "achievable_win_rate": max(row["actual_21"] for row in choices.values()),
            "latency_ms": {PART_B: part_ms, "state_value": head_ms}}


def ranks(values):
    # Midranks are essential for discrete win rates on 21 confirmation seeds.
    _, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
    return (counts.cumsum() - (counts - 1) / 2)[inverse]


def correlation(x, y):
    if np.ptp(x) == 0 or np.ptp(y) == 0:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def summarize(rows, policy_names=None):
    actual = np.array([r["achievable_win_rate"] for r in rows])
    policies, valuation = {}, {}
    for name in (rows[0]["policies"] if policy_names is None else policy_names):
        win = np.array([r["policies"][name]["actual_21"] for r in rows])
        policies[name] = {"mean_win_rate": float(win.mean()), "clear_ge70_rate": float((win >= 0.7).mean()),
                          "mean_regret": float((actual - win).mean())}
    heads = rows[0].get("state_values", ("state_value",))
    val_keys = ([PART_B] if PART_B in rows[0]["policies"] else []) + list(heads)
    for key in val_keys:
        pred = np.array([r["policies"][PART_B]["pred_p_win"] if key == PART_B
                         else r.get("state_values", r)[key] for r in rows])
        valuation[key] = {"mae": float(np.abs(pred - actual).mean()), "pearson": correlation(pred, actual),
                          "spearman": correlation(ranks(pred), ranks(actual)), "collapse_lt05": float((pred < .05).mean()),
                          "cpu_ms_per_context": float(np.mean([r["latency_ms"][key] for r in rows]))}
    return {"contexts": len(rows), "policies": policies, "valuation": valuation}


def print_tables(summary, by_bucket=None):
    print("| Suite | N | Policy | Confirmed win | Clear ≥70% | Regret |")
    print("|---|---:|---|---:|---:|---:|")
    for suite, data in summary.items():
        for name, r in data["policies"].items():
            print(f"| {suite} | {data['contexts']} | {name} | {r['mean_win_rate']:.4f} | "
                  f"{r['clear_ge70_rate']:.1%} | {r['mean_regret']:.4f} |")
    print("\n| Suite | Valuation | MAE | Pearson | Spearman | <5% | CPU ms/context |")
    print("|---|---|---:|---:|---:|---:|---:|")
    for suite, data in summary.items():
        for name, r in data["valuation"].items():
            cells = ["n/a" if r[k] is None else f"{r[k]:.4f}" for k in
                     ("mae", "pearson", "spearman", "collapse_lt05", "cpu_ms_per_context")]
            print(f"| {suite} | {name} | " + " | ".join(cells) + " |")
    for suite, buckets in (by_bucket or {}).items():
        print(f"\n{suite} by bucket")
        print("| Bucket | N | Policy | Confirmed win | Clear >=70% | Regret |")
        print("|---|---:|---|---:|---:|---:|")
        for bucket, data in buckets.items():
            for label, r in data["policies"].items():
                print(f"| {bucket} | {data['contexts']} | {label} | {r['mean_win_rate']:.4f} | "
                      f"{r['clear_ge70_rate']:.1%} | {r['mean_regret']:.4f} |")


def load_progress(path, identity, prepared):
    state = json.loads(path.read_text(encoding="utf-8"))
    if state["identity"] != identity:
        raise ValueError(f"{path} belongs to a different benchmark or checkpoint set")
    suites = state["records"]
    for name, rows in suites.items():
        if (name not in prepared or len(rows) > len(prepared[name])
                or any(row["context"] != archived["context"] for row, (_, archived)
                       in zip(rows, prepared[name]))):
            raise ValueError(f"{path} does not match the archived suite order: {name}")
    return suites


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:18080")
    parser.add_argument("--sim-profile", type=Path, default=DEFAULT_SIM_PROFILE,
                        help="Simulator profile JSON (e.g. configs/sim_profile_cn_set.json for pure SET mode)")
    parser.add_argument("--catalog", type=Path, default=BUNDLE / "feature_pack.json",
                        help="Catalog feature_pack.json for simulator and default checkpoint loading")
    parser.add_argument("--checkpoint-catalogs", default="",
                        help="Optional comma-separated label=feature_pack.json overrides per checkpoint")
    parser.add_argument("--role-decision", type=Path, default=ROLE_FILE)
    parser.add_argument("--r2b-checkpoints", default="", help="comma-separated label=best.pt paths")
    parser.add_argument("--ensemble-labels", default="", help="name=member1,member2;other=member3,member4")
    parser.add_argument("--archive-ab", type=Path, help="reuse archived suites, confirmations and Part B timing")
    parser.add_argument("--resimulate-archived", action="store_true",
                        help="re-simulate archived policy teams under --sim-profile instead of reusing archived win rates")
    parser.add_argument("--only-new-policies", action="store_true",
                        help="with --archive-ab, evaluate and simulate only the newly specified checkpoints/ensembles")
    parser.add_argument("--resume", action="store_true", help="save and resume partial results with --archive-ab")
    parser.add_argument("--out", type=Path, default=LOCAL / "diag/ab_benchmark_r2.json")
    args = parser.parse_args(argv)
    progress = args.out.with_suffix(".partial.json") if args.resume else None
    if args.resume and not args.archive_ab:
        parser.error("--resume requires --archive-ab")
    if (args.resimulate_archived or args.only_new_policies) and not args.archive_ab:
        parser.error("--resimulate-archived and --only-new-policies require --archive-ab")
    if args.resimulate_archived and args.only_new_policies:
        parser.error("--resimulate-archived and --only-new-policies are mutually exclusive")
    if args.archive_ab and args.archive_ab.resolve() in {
            path.resolve() for path in (args.out, progress) if path is not None}:
        parser.error("benchmark output paths must differ from the archive")
    try:
        paths, groups = parse_models(args.r2b_checkpoints, args.ensemble_labels)
        ckpt_catalog_paths = parse_checkpoint_catalogs(args.checkpoint_catalogs, set(paths))
    except ValueError as exc:
        parser.error(str(exc))
    if args.only_new_policies and not (paths or groups):
        parser.error("--only-new-policies requires at least one --r2b-checkpoints entry")
    profile_path = args.sim_profile
    profile = json.loads(profile_path.read_text(encoding="utf-8"))
    if args.archive_ab:
        try:
            validate_archive_sim_mode(profile, resimulate_archived=args.resimulate_archived,
                                      only_new_policies=args.only_new_policies)
        except ValueError as exc:
            parser.error(str(exc))
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    catalog = FeatureCatalog.load(args.catalog)
    loaded_catalogs: dict[Path, FeatureCatalog] = {args.catalog.resolve(): catalog}

    def catalog_for(label: str) -> FeatureCatalog:
        p = ckpt_catalog_paths.get(label, args.catalog).resolve()
        if p not in loaded_catalogs:
            loaded_catalogs[p] = FeatureCatalog.load(p)
        return loaded_catalogs[p]

    if args.archive_ab:
        archive = json.loads(args.archive_ab.read_text(encoding="utf-8"))
        prepared = archived_suites(archive, catalog,
                                   allow_version_mismatch=bool(args.resimulate_archived or args.only_new_policies))
        suite1_seed, suite2_seed = archive.get("suite1_seed"), archive.get("suite2_seed")
        policies = [] if args.only_new_policies else list(ARCHIVE_POLICIES)
    else:
        baseline = SingleThreadOnnx(BUNDLE, catalog)
        a, b = [TorchScorer(LOCAL / "runs_r2" / name / "best.pt", catalog) for name in VERSIONS]
        profiles = load_role_profiles(args.role_decision, catalog)
        diag = json.loads((LOCAL / "diag/recall_vs_scoring_128.json").read_text(encoding="utf-8"))
        original, hard = make_suites(diag, catalog, profiles)
        prepared = {"suite1": list(zip(original, diag["records"], strict=True)), "suite2": [(s, None) for s in hard]}
        part_b_value(baseline, original[0])
        head_value(b, original[0])
        suite1_seed, suite2_seed = diag["seed"], HARD_SEED
        policies = [*POLICIES, PART_B]

    scorers = {label: TorchScorer(path, catalog_for(label)) for label, path in paths.items() if label not in policies}
    for label, members in groups.items():
        member_cats = {catalog_for(m).catalog_sha256 for m in members}
        if len(member_cats) != 1:
            parser.error(f"ensemble {label} members must share one catalog")
        scorers[label] = TorchScorer([paths[m] for m in members], catalog_for(members[0]))
    policies.extend(scorers)
    for scorer in scorers.values():
        scorer.encode_context(prepared["suite1"][0][0])  # Warm up before measuring head latency.
    client = SimClient(args.url, catalog, profile)
    rng = random.Random(HARD_SEED + 1)
    suites = {}
    if progress is not None:
        identity = {
            "archive": sha256_file(args.archive_ab), "catalog": catalog.catalog_sha256,
            "profile": sha256_file(profile_path), "seeds": list(CONFIRM), "ensembles": groups,
            "resimulate_archived": bool(args.resimulate_archived),
            "only_new_policies": bool(args.only_new_policies),
            "checkpoint_catalogs": {label: sha256_file(p) for label, p in ckpt_catalog_paths.items()},
            "checkpoints": {label: sha256_file(path) for label, path in paths.items()},
        }
        if progress.is_file():
            suites = load_progress(progress, identity, prepared)
    resim_targets = ARCHIVE_POLICIES if args.resimulate_archived else ()
    for suite, contexts in prepared.items():
        rows = suites.setdefault(suite, [])
        if rows:
            print(f"{suite}: resuming after {len(rows)}/{len(contexts)} contexts", flush=True)
        for i in range(len(rows), len(contexts)):
            sample, record = contexts[i]
            if args.archive_ab:
                row = record
            else:
                row = compare_context(sample, record, (baseline, a, b), catalog, profiles, client, rng)
                row["state_values"] = {"state_value": row["state_value"]}
            try:
                rows.append(evaluate_new_policies(sample, row, scorers, catalog, client,
                                                  resimulate_policies=resim_targets,
                                                  only_new_policies=args.only_new_policies))
            except SimulationError as exc:
                if progress is not None:
                    write_json_atomic(progress, {"identity": identity, "records": suites})
                exc.add_note(f"{suite} {i + 1}/{len(contexts)}: {sample.context_id}, quest {sample.quest_id}")
                raise
            if (i + 1) % 16 == 0:
                if progress is not None:
                    write_json_atomic(progress, {"identity": identity, "records": suites})
                print(f"{suite}: {i + 1}/{len(contexts)}", flush=True)
    summary = {name: summarize(rows, policies) for name, rows in suites.items()}
    summary["combined"] = summarize(suites["suite1"] + suites["suite2"], policies)
    by_bucket = {name: {bucket: summarize([r for r in rows if r["context"]["bucket"] == bucket], policies)
                        for bucket in sorted({r["context"]["bucket"] for r in rows})} for name, rows in suites.items()}
    write_json_atomic(args.out, {"confirmation_seeds": CONFIRM, "suite1_seed": suite1_seed, "suite2_seed": suite2_seed,
                                "sim_profile": {
                                    "path": str(profile_path),
                                    "sha256": sha256_file(profile_path),
                                    "is_auto_mode": bool(profile.get("is_auto_mode", True)),
                                    "is_set_mode": bool(profile.get("is_set_mode", False)),
                                    "is_seman_mode": bool(profile.get("is_seman_mode", False)),
                                },
                                "valuation_target": "maximum confirmed 21-seed win rate across evaluated policies",
                                "checkpoints": {k: str(v) for k, v in paths.items()}, "ensembles": groups,
                                "ensemble_calibration": "average member probabilities after member global temperature",
                                "cpu_threads": 1, "summary": summary, "by_bucket": by_bucket, "records": suites})
    if progress is not None:
        progress.unlink(missing_ok=True)
    print_tables(summary, by_bucket)
    print(args.out)


if __name__ == "__main__":
    main()
