"""Collect local Round 2 contrast-learning data (8 competitive teams per context) using WSL2 PCRCalculatorServer."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import time
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path
from typing import Any

from labyrinth_nn.active_mining.identity import (
    UNSUPPORTED_SIM_TEAM_UNITS, semantic_context_sha256, sha256_file, write_json_atomic,
)
from labyrinth_nn.catalog.schema import FeatureCatalog, QuestEntry
from labyrinth_nn.data.sample_schema import BattleSample, SingleRunResult, aggregate_runs
from labyrinth_nn.data.sampler import quest_stratum
from labyrinth_nn.data.sim_client import SimClient, SimulationConfig
from local_diag_recall_vs_scoring import (
    OnnxCriticScorer,
    RoleProfile,
    _team_sig,
    build_realistic_contexts,
    load_role_profiles,
    run_onnx_search,
    simulate_with_retry,
    warmup_assets,
)

BUCKET_QUOTAS: dict[str, int] = {
    "boss_3f_d5": 1100,
    "boss_5f_d5": 1100,
    "robot_ex": 500,
    "special_dual_ex": 500,
}


def _sample_id(round_id: str, db_version: str, quest_id: int, guild_id: int, team: list[int], owned: list[int], relics: list[int], gold: int | None) -> str:
    payload = (round_id, db_version, quest_id, 5, guild_id, sorted(team), sorted(owned), sorted(relics), gold)
    return hashlib.sha256(json.dumps(payload, separators=(",", ":")).encode("utf-8")).hexdigest()


def build_r2_contexts(
    catalog: FeatureCatalog,
    profiles: dict[int, RoleProfile],
    supported_units: list[int],
    quotas: dict[str, int],
    seed: int,
    *,
    context_prefix: str = "r2",
    tight_robot_frac: float = 0.5,
    tight_dual_frac: float = 0.5,
    excluded_hashes=(),
) -> list[BattleSample]:
    rng = random.Random(seed)
    supported_set = set(supported_units)
    quests_by_bucket: dict[str, list[QuestEntry]] = defaultdict(list)
    early_quests_by_bucket: dict[str, list[QuestEntry]] = defaultdict(list)
    for qid in catalog.sorted_quest_ids():
        q = catalog.quests[qid]
        b = quest_stratum(q)
        if b in quotas and q.wave_total_hp > 0 and q.limit_time > 0 and q.enemy_ids:
            quests_by_bucket[b].append(q)
            if q.area <= 2:
                early_quests_by_bucket[b].append(q)

    guilds = sorted(catalog.guilds.values(), key=lambda g: g.guild_id)
    guild_relics = {g.guild_id: g.add_relic_id for g in guilds if g.add_relic_id in catalog.relics}
    guild_only = {g.add_relic_id for g in guilds}
    relic_pool = [
        rid for rid in catalog.sorted_relic_ids()
        if rid not in guild_only and not (40000 < rid < 41000 or 50000 < rid < 51000)
    ]
    mark_relics = {
        m: [rid for rid in relic_pool if catalog.relics[rid].relic_mark_id == m and catalog.relics[rid].relic_mark_count > 0]
        for m in range(1, 6)
    }
    meta_weights = [max(1.0, (profiles[uid].user_score - 30.0) ** 2) for uid in supported_units]

    def sample_weighted_unique(k: int, meta_frac: float) -> list[int]:
        chosen: list[int] = []
        chosen_set: set[int] = set()
        meta_target = int(round(k * meta_frac))
        while len(chosen) < meta_target and len(chosen) < len(supported_units):
            pick = rng.choices(supported_units, weights=meta_weights, k=1)[0]
            if pick not in chosen_set:
                chosen_set.add(pick)
                chosen.append(pick)
        remaining = [u for u in supported_units if u not in chosen_set]
        if len(chosen) < k and remaining:
            chosen.extend(rng.sample(remaining, min(len(remaining), k - len(chosen))))
        return sorted(chosen)

    contexts: list[BattleSample] = []
    round_id = "round2_local_contrast" if context_prefix == "r2" else f"{context_prefix}_local_contrast"
    used = set(excluded_hashes)
    fractions = {"robot_ex": Fraction(str(tight_robot_frac)), "special_dual_ex": Fraction(str(tight_dual_frac))}
    if any(not 0 <= f <= 1 for f in fractions.values()):
        raise ValueError("tight EX fractions must be between 0 and 1")
    for bucket, count in quotas.items():
        qlist = quests_by_bucket[bucket]
        early_qlist = early_quests_by_bucket[bucket] or qlist
        fraction = fractions.get(bucket, 0)
        idx = 0
        while idx < count:
            tight_ex = math.ceil((idx + 1) * fraction) > math.ceil(idx * fraction)
            if tight_ex:
                quest = early_qlist[idx % len(early_qlist)]
                owned_n = rng.randint(8, 18)
                relic_n = 0 if rng.random() < 0.15 else rng.randint(1, 8)
                meta_frac = 0.65
                gold = rng.randint(0, 5000)
            elif bucket == "boss_3f_d5":
                quest = qlist[idx % len(qlist)]
                owned_n = rng.randint(18, 34)
                relic_n = rng.randint(10, 18)
                meta_frac = 0.75
                gold = rng.randint(1500, 11000)
            elif bucket == "boss_5f_d5":
                quest = qlist[idx % len(qlist)]
                owned_n = rng.randint(26, 46)
                relic_n = rng.randint(14, 26)
                meta_frac = 0.75
                gold = rng.randint(1500, 12000)
            else:
                quest = qlist[idx % len(qlist)]
                owned_n = rng.randint(20, 38)
                relic_n = rng.randint(10, 20)
                meta_frac = 0.75
                gold = rng.randint(1000, 11000)

            guild = rng.choice(guilds)
            owned = sample_weighted_unique(owned_n, meta_frac)
            if guild.guild_master_id in supported_set and guild.guild_master_id not in owned:
                owned = sorted(owned[:-1] + [guild.guild_master_id])

            relics: list[int] = []
            if relic_n > 0:
                if guild.guild_id in guild_relics:
                    relics.append(guild_relics[guild.guild_id])
                opt_relic = 40000 + guild.guild_id
                if opt_relic in catalog.relics and len(relics) < relic_n and rng.random() < 0.5:
                    relics.append(opt_relic)
                talent_counts = Counter(catalog.units[u].talent_id for u in owned if 1 <= catalog.units[u].talent_id <= 5)
                top_talents = [t for t, _ in talent_counts.most_common(2)] or [1, 2]
                cluster_budget = max(0, int((relic_n - len(relics)) * 0.65))
                cluster_cands = [rid for t in top_talents for rid in mark_relics.get(t, ()) if rid not in relics]
                if cluster_cands and cluster_budget > 0:
                    relics.extend(rng.sample(cluster_cands, min(len(cluster_cands), cluster_budget)))
                rest_pool = [rid for rid in relic_pool if rid not in relics]
                if len(relics) < relic_n and rest_pool:
                    relics.extend(rng.sample(rest_pool, min(len(rest_pool), relic_n - len(relics))))
                relics = sorted(relics)

            roles = Counter(catalog.units[u].role_id for u in owned)
            talents = Counter(catalog.units[u].talent_id for u in owned)
            team_init = sorted(owned[:5], key=lambda u: (catalog.units[u].search_area_width, u))
            ctx_id = f"{context_prefix}_{bucket}_{idx:04d}"
            sample = BattleSample(
                sample_id=ctx_id, context_id=ctx_id, round_id=round_id, source="sim",
                db_version=catalog.db_version, quest_id=quest.quest_id, canonical_wave_sig=quest.canonical_wave_sig,
                bucket=bucket, area=quest.area, difficulty=5, guild_id=guild.guild_id,
                team_unit_ids=team_init, owned_unit_ids=owned, owned_unit_count=len(owned),
                owned_role_counts=[roles[i] for i in range(1, 9)], owned_talent_counts=[talents[i] for i in range(1, 6)],
                relic_ids=relics, mark_stacks=catalog.mark_stacks_for_relics(relics), alpha_rupee=gold,
                revive_available=any(catalog.relics[r].is_revive for r in relics),
            )
            digest = semantic_context_sha256(sample)
            if digest not in used:
                used.add(digest)
                contexts.append(sample)
                idx += 1
    return contexts


def replay_diagnostic_contexts(diag, catalog, profiles):
    unsupported = {int(u) for u, status in diag["unsupported_units_check"].items() if status != "ok"}
    supported = [u for u in catalog.sorted_unit_ids() if u not in unsupported]
    contexts = build_realistic_contexts(catalog, profiles, supported, diag["per_bucket"], diag["seed"])
    for sample, row in zip(contexts, diag["records"], strict=True):
        fields = (sample.context_id, sample.bucket, sample.quest_id, sample.area,
                  len(sample.owned_unit_ids), len(sample.relic_ids))
        if fields != tuple(row[k] for k in ("context_id", "bucket", "quest_id", "area", "owned_count", "relic_count")):
            raise ValueError(f"could not replay diagnostic context {sample.context_id}")
        for key in ("old_top1", "teacher_top1"):
            team = row[key]
            if (team["stats"]["runs"] != 21 or team["stats"]["win_rate"] != team["actual_21"]
                    or not set(map(int, team["sig"].split(","))).issubset(sample.owned_unit_ids)):
                raise ValueError(f"invalid archived confirmation for {sample.context_id}/{key}")
    return contexts


def _context_digest(row):
    context = row.get("context", row)
    claimed = row.get("semantic_context_sha256", context.get("semantic_context_sha256"))
    if claimed is not None:
        if not isinstance(claimed, str) or len(claimed) != 64 or any(c not in "0123456789abcdef" for c in claimed):
            raise ValueError("invalid semantic_context_sha256 in exclusion file")
        if "owned_unit_ids" not in context:
            return claimed
    digest = semantic_context_sha256(context)
    if claimed is not None and claimed != digest:
        raise ValueError("semantic_context_sha256 differs from the archived physical context")
    return digest


def load_excluded_contexts(paths, catalog, profiles):
    hashes = set()
    for path in paths:
        with Path(path).open(encoding="utf-8-sig") as stream:
            if Path(path).suffix.lower() == ".jsonl":
                hashes.update(_context_digest(json.loads(line)) for line in stream if line.strip())
                continue
            archive = json.load(stream)
        records = archive["records"]
        if isinstance(records, dict):
            for suite in ("suite1", "suite2"):
                hashes.update(_context_digest(row) for row in records[suite])
        elif records and not {"semantic_context_sha256", "context", "owned_unit_ids"}.intersection(records[0]):
            hashes.update(semantic_context_sha256(s) for s in replay_diagnostic_contexts(archive, catalog, profiles))
        else:
            hashes.update(_context_digest(row) for row in records)
    return hashes


def parse_quotas(text):
    quotas = {}
    for entry in text.split(","):
        bucket, sep, number = entry.strip().partition("=")
        if not sep or bucket not in BUCKET_QUOTAS or bucket in quotas or not number.isdecimal():
            raise argparse.ArgumentTypeError(f"invalid or duplicate bucket=count: {entry}")
        quotas[bucket] = int(number)
    if not any(quotas.values()):
        raise argparse.ArgumentTypeError("at least one quota must be positive")
    return quotas


def load_policy(bundle, catalog, checkpoint=None, device=None):
    if checkpoint is None:
        return OnnxCriticScorer(bundle, catalog)
    from local_ab_benchmark import TorchScorer

    return TorchScorer(checkpoint, catalog, device=device or "cuda")


def resume_values(path, contexts, seeds, policy_sha256=None):
    """Rebuild the sidecar from complete JSONL groups, repairing an interrupted final append."""
    expected = {s.context_id: semantic_context_sha256(s) for s in contexts}
    values = {}
    group = []
    with path.open("rb+") as stream:
        committed = 0
        for line in stream:
            try:
                row = json.loads(line)
            except (UnicodeDecodeError, json.JSONDecodeError):
                if line.endswith(b"\n") or stream.read(1):
                    raise
                break
            cid = row["context_id"]
            if (cid in values or expected.get(cid) != semantic_context_sha256(row)
                    or (group and group[0]["context_id"] != cid)
                    or row.get("policy_checkpoint_sha256") != policy_sha256
                    or tuple(r["seed"] for r in row["runs"]) not in (seeds[:2], seeds)):
                raise ValueError(f"resume context, policy or simulator seeds differ for {cid}")
            group.append(row)
            if len(group) == 8:
                rates = [r["outcome_counts"][0] / sum(r["outcome_counts"]) for r in group]
                if len({tuple(sorted(r["team_unit_ids"])) for r in group}) != 8:
                    raise ValueError(f"duplicate teams in {cid}")
                values[cid] = dict(bucket=row["bucket"], max_win_rate=max(rates), top1_old_win_rate=rates[0], num_teams=8)
                group.clear()
                committed = stream.tell()
        if stream.seek(0, 2) != committed:
            stream.truncate(committed)
        if committed:
            stream.seek(committed - 1)
            if stream.read(1) != b"\n":
                stream.write(b"\n")
    return values


def select_eight_competitive_teams(
    sample: BattleSample,
    catalog: FeatureCatalog,
    profiles: dict[int, RoleProfile],
    old_ranked: list[dict[str, Any]],
    rng: random.Random,
    *,
    include_weak_tail: bool,
) -> tuple[list[tuple[int, ...]], dict[str, float]]:
    owned = list(sample.owned_unit_ids)
    pred_map = {r["team_sig"]: float(r["p_win"]) for r in old_ranked}
    chosen: list[tuple[int, ...]] = []
    seen: set[str] = set()

    def try_add(team: list[int] | tuple[int, ...]) -> bool:
        clean = tuple(sorted(set(team)))
        if len(clean) != 5:
            return False
        sig = _team_sig(clean)
        if sig in seen:
            return False
        seen.add(sig)
        chosen.append(clean)
        return True

    # 1. old_top1, old_top2, old_top5 (if available)
    for idx in (0, 1, 4):
        if idx < len(old_ranked):
            try_add(old_ranked[idx]["team_unit_ids"])

    # 2. Top 2 mono-element teams (preferring top two talents in roster)
    all_by_score = sorted(owned, key=lambda u: profiles[u].user_score, reverse=True)
    talent_groups = []
    for t in range(1, 6):
        pool = [u for u in all_by_score if catalog.units[u].talent_id == t]
        if len(pool) >= 5:
            talent_groups.append((sum(profiles[u].user_score for u in pool[:5]), pool))
    talent_groups.sort(key=lambda x: x[0], reverse=True)
    mono_added = 0
    for _, pool in talent_groups:
        vanguards = [u for u in pool if profiles[u].is_vanguard]
        healers = [u for u in pool if profiles[u].is_healer]
        comp: list[int] = []
        if vanguards:
            comp.append(vanguards[0])
        if healers and healers[0] not in comp:
            comp.append(healers[0])
        for u in pool:
            if u not in comp:
                comp.append(u)
            if len(comp) == 5:
                break
        if try_add(comp):
            mono_added += 1
        if mono_added >= 2:
            break

    # 3. Top Desktop-score mixed team (alternating PHYS/MAGIC + vanguard + sustain)
    vanguards_all = [u for u in all_by_score if profiles[u].is_vanguard]
    healers_all = [u for u in all_by_score if profiles[u].is_healer]
    for dmg_type in ("PHYSICAL", "MAGIC"):
        comp = []
        if vanguards_all:
            comp.append(vanguards_all[0])
        if healers_all and healers_all[0] not in comp:
            comp.append(healers_all[0])
        typed = [u for u in all_by_score if profiles[u].damage_type == dmg_type and u not in comp]
        for u in typed + [u for u in all_by_score if u not in comp]:
            if u not in comp:
                comp.append(u)
            if len(comp) == 5:
                break
        if try_add(comp):
            break

    # 4. Diverse 2-swap / 3-swap core mutations (overlap <= 3/5 from old_top1)
    old_top1 = set(old_ranked[0]["team_unit_ids"])
    old_list = list(old_top1)
    others = [u for u in all_by_score if u not in old_top1]
    mutations_added = 0
    tries = 0
    while mutations_added < 2 and len(chosen) < 8 and tries < 100 and len(others) >= 2:
        tries += 1
        swaps = 2 if tries % 2 == 0 or len(others) < 3 else 3
        out_pick = rng.sample(old_list, swaps)
        top_pool = others[: max(swaps + 4, len(others) // 2)]
        in_pick = rng.sample(top_pool, swaps)
        if try_add((old_top1 - set(out_pick)) | set(in_pick)):
            mutations_added += 1

    # 5. Optional weak/random 8th tail on ~10% of contexts for calibration coverage
    if include_weak_tail and len(chosen) < 8:
        try_add(rng.sample(owned, 5))

    # 6. Fill up to 8 distinct teams from old_ranked or random draws
    for r in old_ranked:
        if len(chosen) >= 8:
            break
        try_add(r["team_unit_ids"])
    fill_tries = 0
    while len(chosen) < 8 and fill_tries < 100:
        fill_tries += 1
        try_add(rng.sample(owned, 5))

    return chosen[:8], pred_map


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, default=Path("models/s4_m2b_r1_seed43"))
    parser.add_argument(
        "--role-decision",
        type=Path,
        default=Path(r"E:\Projects\LimingjieDesktop\desktop\core\src\main\resources\assets\resource-packs\cn-bilibili\labyrinth-role-decision.json"),
    )
    parser.add_argument("--profile", type=Path, default=Path("configs/sim_profile_round1_cn.json"))
    parser.add_argument("--url", default="http://127.0.0.1:18080")
    parser.add_argument("--seed", type=int, default=20261201)
    parser.add_argument("--seed-offset", type=int, default=0)
    parser.add_argument("--policy-checkpoint", type=Path)
    parser.add_argument("--device", help="PyTorch policy device (default: cuda with a checkpoint, otherwise CPU ONNX)")
    parser.add_argument("--quotas", type=parse_quotas, default=BUCKET_QUOTAS, help="comma-separated bucket=count")
    parser.add_argument("--context-prefix", default="r2")
    parser.add_argument("--tight-ex-frac", type=float, default=.5, help="tight fraction for EX contexts")
    parser.add_argument("--tight-robot-frac", type=float, help="robot override (default: .7 for r2b, otherwise --tight-ex-frac)")
    parser.add_argument("--tight-dual-frac", type=float, help="dual override (default: --tight-ex-frac)")
    parser.add_argument("--exclude-context-files", default="", help="comma-separated JSONL datasets or JSON diagnostics")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--state-values-out", type=Path)
    parser.add_argument("--scale", type=float, default=1.0, help="Scale quotas proportionally for testing")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if not args.context_prefix or Path(args.context_prefix).name != args.context_prefix:
        parser.error("--context-prefix must be a nonempty filename component")
    if not math.isfinite(args.scale):
        parser.error("--scale must be finite")
    for fraction in (args.tight_ex_frac, args.tight_robot_frac, args.tight_dual_frac):
        if fraction is not None and not 0 <= fraction <= 1:
            parser.error("tight fractions must be in [0, 1]")
    data_dir = Path(r"D:\Project\LimingjieNN-local\data_r2")
    args.out = args.out or data_dir / f"contrast_{args.context_prefix}.jsonl"
    args.state_values_out = args.state_values_out or data_dir / f"contrast_{args.context_prefix}_state_values.json"
    exclude_files = [Path(p.strip()) for p in args.exclude_context_files.split(",") if p.strip()]
    outputs = {args.out.resolve(), args.state_values_out.resolve()}
    if len(outputs) != 2 or any(p.resolve() in outputs for p in exclude_files):
        parser.error("collector outputs must differ from one another and from exclusion inputs")

    t0 = time.perf_counter()
    catalog = FeatureCatalog.load(args.bundle / "feature_pack.json")
    profile = json.loads(args.profile.read_text(encoding="utf-8"))
    client = SimClient(args.url, catalog, profile)
    profiles = load_role_profiles(args.role_decision, catalog)
    policy_sha256 = sha256_file(args.policy_checkpoint) if args.policy_checkpoint else None
    scorer = load_policy(args.bundle, catalog, args.policy_checkpoint, args.device)

    excluded = set(UNSUPPORTED_SIM_TEAM_UNITS)
    supported_units = [u for u in catalog.sorted_unit_ids() if u not in excluded]
    quotas = {k: max(1, round(v * args.scale)) for k, v in args.quotas.items() if v}
    excluded_hashes = load_excluded_contexts(exclude_files, catalog, profiles)
    robot_frac = args.tight_robot_frac
    if robot_frac is None:
        robot_frac = .7 if args.context_prefix == "r2b" else args.tight_ex_frac
    contexts = build_r2_contexts(catalog, profiles, supported_units, quotas, args.seed,
                                 context_prefix=args.context_prefix, excluded_hashes=excluded_hashes,
                                 tight_robot_frac=robot_frac, tight_dual_frac=args.tight_ex_frac
                                 if args.tight_dual_frac is None else args.tight_dual_frac)

    seeds = tuple(i + args.seed_offset for i in range(41001, 41007))
    state_values: dict[str, dict[str, Any]] = {}
    if args.resume and args.out.exists():
        state_values = resume_values(args.out, contexts, seeds, policy_sha256)
        print(f"[r2_collect] resuming: {len(state_values)} complete contexts already saved")
    else:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text("", encoding="utf-8")

    done_ctx_ids = set(state_values)
    context_indices = {c.context_id: i for i, c in enumerate(contexts)}
    pending_contexts = [c for c in contexts if c.context_id not in done_ctx_ids]
    print(f"[r2_collect] total={len(contexts)} pending={len(pending_contexts)} quotas={quotas}")
    if pending_contexts:
        wstats = warmup_assets(client, catalog, pending_contexts, supported_units)
        print(f"[r2_collect] warmup={wstats}")

    rng = random.Random(args.seed + 7)
    s1_seeds, s2_seeds = seeds[:2], seeds[2:]
    total_sims = 0
    total_retries = 0
    bucket_win_sums: dict[str, list[float]] = defaultdict(list)

    chunk_size = 16
    buffer_rows: list[BattleSample] = []

    def flush() -> None:
        if buffer_rows:
            with args.out.open("a", encoding="utf-8") as f:
                for row in buffer_rows:
                    record = row.to_dict()
                    if policy_sha256 is not None:
                        record["policy_checkpoint_sha256"] = policy_sha256
                    f.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
            buffer_rows.clear()
        write_json_atomic(args.state_values_out, state_values)

    for start in range(0, len(pending_contexts), chunk_size):
        chunk_ctxs = pending_contexts[start : start + chunk_size]
        # 1. Search with the selected policy and build eight competitive teams per context.
        ctx_items: list[dict[str, Any]] = []
        s1_cfgs: list[SimulationConfig] = []
        for sample in chunk_ctxs:
            ctx_cache = scorer.encode_context(sample)
            old_384 = run_onnx_search(scorer, ctx_cache, max_candidates=384, beam_size=8, search_rounds=2)
            teams, pred_map = select_eight_competitive_teams(
                sample, catalog, profiles, old_384["ranked"],
                rng if args.context_prefix == "r2" else random.Random(f"{args.seed}|{sample.context_id}"),
                include_weak_tail=context_indices[sample.context_id] % 10 == 0,
            )
            missing_for_pred = [t for t in teams if _team_sig(t) not in pred_map]
            if missing_for_pred:
                for r in scorer.score_teams(ctx_cache, missing_for_pred, batch_size=16):
                    pred_map[r["team_sig"]] = r["p_win"]
            old_top1_sig = old_384["top1"]["team_sig"]
            ctx_items.append({"sample": sample, "teams": teams, "pred_map": pred_map, "old_top1_sig": old_top1_sig})
            for t in teams:
                s1_cfgs.append(
                    SimulationConfig(
                        quest=catalog.quests[sample.quest_id],
                        team_unit_ids=list(t),
                        owned_unit_ids=sample.owned_unit_ids,
                        relic_ids=sample.relic_ids,
                        alpha_rupee=sample.alpha_rupee,
                        difficulty=5,
                        runs=len(s1_seeds),
                        use_fixed_random_seed=True,
                        run_seeds=s1_seeds,
                    )
                )

        # 2. Stage 1 batch simulation (2 seeds per team)
        s1_runs, r1 = simulate_with_retry(client, catalog, s1_cfgs, batch_size=64)
        total_sims += sum(len(g) for g in s1_runs)
        total_retries += r1

        # 3. Identify Stage 2 (+4 seeds) items per context
        s2_cfgs: list[SimulationConfig] = []
        s2_targets: list[tuple[int, int]] = []
        runs_by_item: list[list[list[SingleRunResult]]] = []
        pos = 0
        for item_idx, item in enumerate(ctx_items):
            sample = item["sample"]
            teams = item["teams"]
            pred_map = item["pred_map"]
            team_runs = [s1_runs[pos + j] for j in range(len(teams))]
            pos += len(teams)
            runs_by_item.append(team_runs)

            # Rank stage 1 teams to find top-2 in context
            scored_s1 = []
            for j, g in enumerate(team_runs):
                wins = sum(1 for r in g if r.outcome_class == 0)
                dmg = sum(r.damage_ratio for r in g) / len(g)
                scored_s1.append((wins / len(g), dmg, j))
            scored_s1.sort(reverse=True)
            top2_idx = {x[2] for x in scored_s1[:2]}

            for j, t in enumerate(teams):
                g = team_runs[j]
                wins = sum(1 for r in g if r.outcome_class == 0)
                win_rate = wins / len(g)
                pred_p = pred_map.get(_team_sig(t), 0.5)
                need_more = (0 < wins < len(g)) or (abs(pred_p - win_rate) >= 0.25) or (j in top2_idx)
                if need_more:
                    s2_targets.append((item_idx, j))
                    s2_cfgs.append(
                        SimulationConfig(
                            quest=catalog.quests[sample.quest_id],
                            team_unit_ids=list(t),
                            owned_unit_ids=sample.owned_unit_ids,
                            relic_ids=sample.relic_ids,
                            alpha_rupee=sample.alpha_rupee,
                            difficulty=5,
                            runs=len(s2_seeds),
                            use_fixed_random_seed=True,
                            run_seeds=s2_seeds,
                        )
                    )

        if s2_cfgs:
            s2_runs, r2 = simulate_with_retry(client, catalog, s2_cfgs, batch_size=64)
            total_sims += sum(len(g) for g in s2_runs)
            total_retries += r2
            for (item_idx, j), extra in zip(s2_targets, s2_runs, strict=True):
                runs_by_item[item_idx][j].extend(extra)

        # 4. Assemble BattleSamples + state_values
        for item_idx, item in enumerate(ctx_items):
            sample = item["sample"]
            teams = item["teams"]
            old_top1_sig = item["old_top1_sig"]
            win_rates: list[float] = []
            old_top1_wr = 0.0
            for j, t in enumerate(teams):
                all_runs = runs_by_item[item_idx][j]
                counts, mean_dmg, mean_time = aggregate_runs(all_runs)
                wr = counts[0] / sum(counts)
                win_rates.append(wr)
                bucket_win_sums[sample.bucket].append(wr)
                sig = _team_sig(t)
                if sig == old_top1_sig:
                    old_top1_wr = wr
                sorted_team = sorted(t, key=lambda u: (catalog.units[u].search_area_width, u))
                sid = _sample_id(
                    sample.round_id, sample.db_version, sample.quest_id, sample.guild_id,
                    sorted_team, sample.owned_unit_ids, sample.relic_ids, sample.alpha_rupee,
                )
                buffer_rows.append(
                    BattleSample(
                        sample_id=sid,
                        round_id=sample.round_id,
                        source="sim",
                        db_version=sample.db_version,
                        quest_id=sample.quest_id,
                        canonical_wave_sig=sample.canonical_wave_sig,
                        bucket=sample.bucket,
                        area=sample.area,
                        difficulty=5,
                        guild_id=sample.guild_id,
                        team_unit_ids=sorted_team,
                        owned_unit_ids=list(sample.owned_unit_ids),
                        owned_unit_count=sample.owned_unit_count,
                        owned_role_counts=list(sample.owned_role_counts),
                        owned_talent_counts=list(sample.owned_talent_counts),
                        relic_ids=list(sample.relic_ids),
                        mark_stacks=list(sample.mark_stacks),
                        alpha_rupee=sample.alpha_rupee,
                        revive_available=sample.revive_available,
                        runs=all_runs,
                        outcome_counts=counts,
                        mean_damage_ratio=mean_dmg,
                        mean_win_rem_time=mean_time,
                        context_id=sample.context_id,
                    )
                )
            state_values[sample.context_id] = {
                "bucket": sample.bucket,
                "max_win_rate": max(win_rates),
                "top1_old_win_rate": old_top1_wr,
                "num_teams": len(teams),
            }

        done_now = start + len(chunk_ctxs)
        if done_now % 96 < chunk_size or done_now == len(pending_contexts):
            flush()
            elapsed = time.perf_counter() - t0
            print(f"[r2_collect] {len(done_ctx_ids) + done_now}/{len(contexts)} | sims={total_sims} ({total_sims / max(1e-6, elapsed):.1f} sims/s) retries={total_retries} elapsed={elapsed:.1f}s")

    flush()
    print("\n=== R2 CONTRAST COLLECTION SUMMARY ===")
    for b in BUCKET_QUOTAS:
        vals = bucket_win_sums[b]
        if vals:
            pos_rate = sum(1 for v in vals if v >= 0.5) / len(vals)
            print(f"  {b}: rows={len(vals)} mean_win={sum(vals)/len(vals):.3f} ge50={pos_rate:.1%}")
    print(f"Total elapsed: {time.perf_counter() - t0:.1f}s, saved {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
