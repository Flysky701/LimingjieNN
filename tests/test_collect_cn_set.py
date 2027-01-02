"""Unit tests for scripts/collect_cn_set.py and SET-mode support in scripts/local_ab_benchmark.py."""
from __future__ import annotations

import gzip
import hashlib
import json
import random
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import collect_cn_set as collector
from labyrinth_nn.active_mining.identity import build_s2_holdout_registry, sha256_file
from labyrinth_nn.catalog.schema import (
    ENEMY_STATIC_FEAT_NAMES_V2,
    RELIC_STATIC_FEAT_NAMES_V2,
    UNIT_MECH_FLAG_NAMES,
    UNIT_MECH_V2_FLAG_NAMES,
    UNIT_STATIC_FEAT_NAMES_V2,
    EnemyEntry,
    FeatureCatalog,
    QuestEntry,
    RelicEntry,
    ScoreSettings,
    UnitEntry,
)
from labyrinth_nn.data.sample_schema import BattleSample, OUTCOME_TIMEOUT, OUTCOME_WIN, OUTCOME_WIPE, SingleRunResult


def _make_cn_set_test_catalog() -> FeatureCatalog:
    unit_ids = sorted(set(
        [100101 + i * 100 for i in range(30)] + list(collector.NEW_AND_UPDATED_FOCUS_UNITS)
    ))
    units = {}
    all_flag_names = UNIT_MECH_FLAG_NAMES + UNIT_MECH_V2_FLAG_NAMES
    for i, uid in enumerate(unit_ids, start=1):
        flags = {name: ((i + j) % 4 == 0) for j, name in enumerate(all_flag_names)}
        units[uid] = UnitEntry(
            unit_id=uid, name=f"u_{uid}", search_area_width=150 + (i % 10) * 35,
            atk_type=1 if i % 2 else 2, talent_id=(i % 5) + 1, role_id=(i % 8) + 1,
            npc_enhance_id=1, has_6star=(i % 3 == 0), has_ue1=True, has_ue2=(i % 2 == 0),
            has_labyrinth_replace=False, panel_hp=50000.0, panel_atk=12000.0,
            panel_magic_str=11000.0, panel_def=500.0, panel_magic_def=450.0,
            mech_flags=flags,
            static_feats=[0.1] * len(UNIT_STATIC_FEAT_NAMES_V2),
        )
    enemies = {
        770110101: EnemyEntry(
            enemy_id=770110101, unit_id=200101, name="e1", level=300, hp=500000, virtual_hp=500000,
            atk=10000, magic_str=1000, physical_def=400, magic_def=100, dodge=10, accuracy=50,
            resist_status_id=0, static_feats=[0.2] * len(ENEMY_STATIC_FEAT_NAMES_V2),
        )
    }
    quests = {}
    # Create 36 normal waves for area 1 (26 regular, 3 phys_wall, 6 blue_golem, 1 miyako)
    for k in range(1, 37):
        suffix = 10000 + k * 100 + 1
        qid = 770100000 + suffix
        quests[qid] = QuestEntry(
            quest_id=qid, wave_group_id=k, quest_type=1, area=1, limit_time=90, reward_id=1,
            enemy_ids=[770110101], wave_total_hp=500000, canonical_wave_sig=f"norm_{k}", bucket="normal",
        )
    for idx, bucket in enumerate(("other_ex", "robot_ex", "special_dual_ex", "boss_3f_d5", "boss_5f_d5"), start=2):
        qid = 770000000 + idx * 100000 + 20101
        quests[qid] = QuestEntry(
            quest_id=qid, wave_group_id=100 + idx, quest_type=2 if "ex" in bucket else 3,
            area=min(5, idx), limit_time=90, reward_id=2, enemy_ids=[770110101],
            wave_total_hp=500000, canonical_wave_sig=f"sig_{bucket}", bucket=bucket,
            is_difficulty5_boss=("boss" in bucket),
        )
    relics = {
        11001 + i: RelicEntry(
            relic_id=11001 + i, name=f"r{i}", rarity=1, relic_mark_id=(i % 5) + 1, relic_mark_count=1,
            price=1800, static_feats=[0.15] * len(RELIC_STATIC_FEAT_NAMES_V2),
        )
        for i in range(15)
    }
    cat = FeatureCatalog(
        schema_version=2, db_version="202612111840", db_sha256="deadbeef", catalog_sha256="",
        max_area=5, max_difficulty=5, units=units, enemies=enemies, quests=quests, relics=relics,
        guilds={}, score_settings=ScoreSettings(), enhance_node_ids=[], environment_enemy_ids=[],
        ex_disambiguation_index={},
        unit_feat_names=list(UNIT_STATIC_FEAT_NAMES_V2),
        enemy_feat_names=list(ENEMY_STATIC_FEAT_NAMES_V2),
        relic_feat_names=list(RELIC_STATIC_FEAT_NAMES_V2),
    )
    cat.finalize_hash()
    return cat


class CollectCnSetUnitTests(unittest.TestCase):
    def setUp(self):
        self.catalog = _make_cn_set_test_catalog()

    def test_validate_pure_set_profile_accepts_only_strict_set_flags(self):
        profile = json.loads((ROOT / "configs/sim_profile_cn_set.json").read_text(encoding="utf-8"))
        validated = collector.validate_pure_set_profile(profile)
        self.assertFalse(validated["is_auto_mode"])
        self.assertTrue(validated["is_set_mode"])
        self.assertFalse(validated["is_seman_mode"])

        for bad in (
            {**profile, "is_auto_mode": True},
            {**profile, "is_set_mode": False},
            {**profile, "is_seman_mode": True},
            {"is_set_mode": True, "is_seman_mode": False},
            {"is_auto_mode": 0, "is_set_mode": 1, "is_seman_mode": 0},
        ):
            with self.subTest(bad=bad):
                with self.assertRaisesRegex(ValueError, "Pure SET collection requires"):
                    collector.validate_pure_set_profile(bad)

    def test_explore_set_excludes_sealed_parents_and_old_auto_teams(self):
        uids = self.catalog.sorted_unit_ids()
        q_norm = next(q.quest_id for q in self.catalog.quests.values() if q.bucket == "normal")
        q_boss = next(q.quest_id for q in self.catalog.quests.values() if q.bucket == "boss_5f_d5")

        # Build 6 synthetic Stage 3A contexts: 2 sealed (blocked) + 4 eligible.
        ctxs = []
        blocked_pids = set()
        for i in range(6):
            owned = uids[i : i + 12]
            pid = collector.parent_state_id(1 if i < 3 else 5, 5, owned, [11001], 1000 + i * 50, False)
            old_teams = [tuple(sorted(owned[j : j + 5])) for j in range(6)]
            old_sigs = {collector.team_sig(t) for t in old_teams}
            ctxs.append({
                "context_id": f"r3a_ctx_{i}",
                "parent_state_id": pid,
                "quest_id": q_norm if i < 3 else q_boss,
                "bucket": "normal" if i < 3 else "boss_5f_d5",
                "area": 1 if i < 3 else 5,
                "difficulty": 5,
                "owned_unit_ids": owned,
                "relic_ids": [11001],
                "alpha_rupee": 1000 + i * 50,
                "revive_available": False,
                "teams": old_teams,
                "old_team_sigs": old_sigs,
                "policy_pick_sig": collector.team_sig(old_teams[0]),
            })
            if i in (0, 3):
                blocked_pids.add(pid)

        selected = collector.plan_explore_set_contexts(
            ctxs, quotas={"normal": 2, "boss_5f_d5": 2},
            blocked_pids=blocked_pids, excluded_hashes=set(), seed=20261211,
        )
        self.assertEqual(len(selected), 4)
        self.assertTrue(all(c["parent_state_id"] not in blocked_pids for c in selected))

        for ctx in selected:
            rng1 = collector.derived_rng(20261211, "r4_explore_teams", ctx["context_id"])
            rng2 = collector.derived_rng(20261211, "r4_explore_teams", ctx["context_id"])
            teams1 = collector.generate_set_explore_teams(
                ctx["owned_unit_ids"], self.catalog, ctx["old_team_sigs"], rng1, k=16
            )
            teams2 = collector.generate_set_explore_teams(
                ctx["owned_unit_ids"], self.catalog, ctx["old_team_sigs"], rng2, k=16
            )
            self.assertEqual(teams1, teams2)
            self.assertEqual(len(teams1), 16)
            sigs = {collector.team_sig(t) for t in teams1}
            self.assertEqual(len(sigs), 16)
            self.assertTrue(sigs.isdisjoint(ctx["old_team_sigs"]))
            self.assertTrue(all(set(t).issubset(ctx["owned_unit_ids"]) and len(t) == 5 for t in teams1))

    def test_new_units_counterfactual_teams_and_quarantine(self):
        ctxs = collector.plan_new_units_contexts(
            self.catalog,
            focus_units=collector.NEW_AND_UPDATED_FOCUS_UNITS,
            total_contexts=20,
            blocked_pids=set(),
            excluded_hashes=set(),
            seed=20261212,
        )
        self.assertEqual(len(ctxs), 20)
        self.assertEqual({c["focus_unit_id"] for c in ctxs}, set(collector.NEW_AND_UPDATED_FOCUS_UNITS))
        for ctx in ctxs:
            focus = ctx["focus_unit_id"]
            self.assertIn(focus, ctx["owned_unit_ids"])
            teams = collector.generate_new_unit_teams(
                focus, ctx["owned_unit_ids"], self.catalog, random.Random(7), k=8, with_focus=5
            )
            self.assertEqual(len(teams), 8)
            self.assertEqual(len({collector.team_sig(t) for t in teams}), 8)
            with_f = [t for t in teams if focus in t]
            without_f = [t for t in teams if focus not in t]
            self.assertEqual((len(with_f), len(without_f)), (5, 3))

    def test_relabel_3a_recomputes_confirm_state_value_and_variance(self):
        uids = self.catalog.sorted_unit_ids()[:10]
        q_id = next(q.quest_id for q in self.catalog.quests.values() if q.bucket == "normal")
        teams = [tuple(uids[i : i + 5]) for i in range(6)]
        pid = collector.parent_state_id(1, 5, uids, [11001], 3000, False)
        pol_sig = collector.team_sig(teams[5])

        win_fast = SingleRunResult(41001, 0, OUTCOME_WIN, 1200, 90, 20.0, 0.78, 1000, 1.0)
        win_slow = SingleRunResult(41002, 0, OUTCOME_WIN, 3600, 90, 60.0, 0.33, 1000, 1.0)
        loss = SingleRunResult(41001, 2, OUTCOME_WIPE, 2400, 90, 40.0, 0.0, 500, 0.5)
        anchor_runs = [
            [win_fast, win_fast],   # 0: fastest winner
            [win_slow, win_slow],   # 1: slow winner
            [win_fast, loss],       # 2: borderline 50%
            [loss, loss],           # 3: loss
            [loss, loss],           # 4: loss
            [loss, loss],           # 5: policy pick (loses in SET!)
        ]
        chosen = collector.select_set_confirm_indices(
            anchor_runs, teams, pol_sig, "normal", random.Random(1), max_confirm=4
        )
        # Must include best (0), second winner (1 or 2), policy pick (5), and borderline (2).
        self.assertEqual(set(chosen), {0, 1, 2, 5})
        confirm_runs = [[] for _ in teams]
        confirm_runs[0] = [win_fast, win_slow, win_fast, win_slow]
        confirm_runs[5] = [loss, loss, loss, loss]  # policy pick has 0 wins in SET confirm!

        rows = collector.compute_stage3a_set_rows(
            self.catalog, context_id="r3a_test", pid=pid, quest_id=q_id, bucket="normal", area=1, difficulty=5,
            owned_unit_ids=uids, relic_ids=[11001], alpha_rupee=3000, revive_available=False,
            teams=teams, policy_pick_sig=pol_sig, anchor_runs_by_team=anchor_runs, confirm_runs_by_team=confirm_runs,
        )
        self.assertEqual(len(rows), 6)
        self.assertTrue(all(r["sim_mode"] == "pure_set" and r["round_id"] == "r4_set_3a" for r in rows))
        self.assertEqual(rows[0]["anchor_n_runs"], 2)
        self.assertEqual(rows[0]["confirmed_n_runs"], 6)
        self.assertGreater(rows[0]["win_rem_time_std"], 0.1)
        # Policy pick lost all 4 confirm seeds -> state_value_win=0.0, state_value_rem_time=None (never fake 0.0!)
        self.assertTrue(rows[5]["is_policy_pick"])
        self.assertEqual(rows[5]["policy_state_value_win"], 0.0)
        self.assertIsNone(rows[5]["policy_state_value_rem_time"])

    def test_relabel_3an_horvitz_thompson_weights_and_cluster_probs(self):
        by_area, clusters, cluster_of = collector._build_normal_wave_clusters(self.catalog)
        self.assertEqual(len(by_area[1]), 36)
        strat12 = (
            clusters[1]["miyako"]
            + clusters[1]["phys_wall"]
            + clusters[1]["blue_golem"][:3]
            + clusters[1]["regular"][:5]
        )
        self.assertEqual(len(strat12), 12)
        specs = collector.compute_stage3an_wave_weights(strat12, 1, clusters, cluster_of, 36, False)
        self.assertAlmostEqual(sum(w for _, w, _ in specs), 1.0, places=9)

        uids = self.catalog.sorted_unit_ids()[:8]
        pid = collector.parent_state_id(1, 5, uids, [], 0, False)
        team_a = tuple(uids[:5])
        win = SingleRunResult(42001, 0, OUTCOME_WIN, 1800, 90, 30.0, 0.66, 1000, 1.0)
        to = SingleRunResult(42001, 1, OUTCOME_TIMEOUT, 5400, 90, 90.0, 0.0, 800, 0.8)
        # Team wins all regular/phys_wall/golem waves, loses Miyako (cluster 3).
        per_team = [[(qid, w_q, cl, [to, to] if cl == 3 else [win, win]) for qid, w_q, cl in specs]]
        rows = collector.compute_stage3an_set_rows(
            self.catalog, pid=pid, area=1, difficulty=5, owned_unit_ids=uids, relic_ids=[],
            alpha_rupee=0, revive_available=False, split="train", is_full_36_wave=False,
            sampled_wave_ids=strat12, sampled_seeds=[42001, 42002], teams=[team_a],
            policy_pick_sig=collector.team_sig(team_a), per_team_wave_results=per_team,
        )
        row = rows[0]
        self.assertEqual(row["cluster_win_probs"], [1.0, 1.0, 1.0, 0.0])
        self.assertAlmostEqual(row["outcome_probs_estimated"][0], 35.0 / 36.0, places=6)
        self.assertEqual(row["sim_mode"], "pure_set")

    def test_s4_lock_verification_and_parent_state_isolation(self):
        uids = self.catalog.sorted_unit_ids()
        q_id = next(q.quest_id for q in self.catalog.quests.values() if q.bucket == "normal")
        samples = [
            BattleSample(
                sample_id=f"s2_{i}", round_id="r1", source="sim", db_version=self.catalog.db_version,
                quest_id=q_id, canonical_wave_sig="norm_1", bucket="normal", area=1, difficulty=5, guild_id=0,
                team_unit_ids=uids[:5], owned_unit_ids=uids[:10], owned_unit_count=10,
                owned_role_counts=[0] * 8, owned_talent_counts=[0] * 5, relic_ids=[], mark_stacks=[0] * 5,
                alpha_rupee=1000 + i * 10, outcome_counts=[2, 0, 0], mean_damage_ratio=1.0,
                mean_win_rem_time=0.5, context_id=f"ctx_{i}",
            )
            for i in range(40)
        ]
        registry, folds = build_s2_holdout_registry(samples, catalog_sha256=self.catalog.catalog_sha256)
        with tempfile.TemporaryDirectory() as tmp:
            s4_dir = Path(tmp) / "s4"
            s4_dir.mkdir()
            shard = s4_dir / "000-s2.jsonl"
            shard.write_text("".join(json.dumps(s.to_dict()) + "\n" for s in samples), encoding="utf-8")
            lock = {
                "catalog_sha256": self.catalog.catalog_sha256,
                "s2_split_sha256": registry.split_sha256,
                "s2_rows": len(samples),
                "total_rows": len(samples),
                "folds": {k: len(v) for k, v in folds.items()},
                "ordered_shards": [{
                    "archive_name": shard.name,
                    "rows": len(samples),
                    "sha256": sha256_file(shard),
                    "source": "s2",
                }],
            }
            lock_path = s4_dir / "s4_input_lock.json"
            lock_path.write_text(json.dumps(lock), encoding="utf-8")
            before_lock = lock_path.read_bytes()

            folds_rows, fold_pids, _ = collector.load_s4_locked_folds(s4_dir)
            self.assertEqual(len(folds_rows["sealed"]), len(folds["test"]))
            self.assertTrue(fold_pids["sealed"].isdisjoint(fold_pids["train"]))
            self.assertTrue(fold_pids["sealed"].isdisjoint(fold_pids["val_calib"]))
            self.assertTrue(fold_pids["sealed"].isdisjoint(fold_pids["val_select"]))
            # Never modifies s4_dir.
            self.assertEqual(lock_path.read_bytes(), before_lock)

            # Tampered shard is rejected.
            shard.write_text(shard.read_text(encoding="utf-8") + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                collector.load_s4_locked_folds(s4_dir)

    def test_verify_existing_manifest_detects_recipe_tamper_and_orphans(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "stage"
            out_dir.mkdir()
            mp = out_dir / "explore_set.manifest.json"
            shard = out_dir / "explore_set_shard_0000.jsonl.gz"
            sha = collector._write_gzip_shard(shard, [{"context_id": "c1"}, {"context_id": "c2"}])
            mp.write_text(json.dumps({
                "recipe_sha256": "abc123",
                "shards": {shard.name: {"sha256": sha, "rows": 2}},
                "failed_ids": ["c_bad"],
            }), encoding="utf-8")

            shards_meta, done, failed, next_idx = collector.verify_existing_manifest(out_dir, mp, "abc123", "context_id")
            self.assertEqual((len(shards_meta), done, failed, next_idx), (1, {"c1", "c2"}, {"c_bad"}, 1))

            with self.assertRaisesRegex(ValueError, "Resume recipe mismatch"):
                collector.verify_existing_manifest(out_dir, mp, "different_recipe", "context_id")

            # Uncommitted orphan shard must be rejected.
            orphan = out_dir / "explore_set_shard_0001.jsonl.gz"
            collector._write_gzip_shard(orphan, [{"context_id": "c3"}])
            with self.assertRaisesRegex(RuntimeError, "orphan shards"):
                collector.verify_existing_manifest(out_dir, mp, "abc123", "context_id")
            orphan.unlink()

            # Corrupted shard hash must be rejected.
            collector._write_gzip_shard(shard, [{"context_id": "c1"}, {"context_id": "tampered"}])
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                collector.verify_existing_manifest(out_dir, mp, "abc123", "context_id")

    def test_fast_sim_pool_isolates_failing_team_and_sends_pure_set_payload(self):
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        import threading

        seen_payloads = []
        q = next(iter(self.catalog.quests.values()))
        uids = self.catalog.sorted_unit_ids()[:6]
        bad_team = uids[1:6]

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                seen_payloads.extend(payload)
                resp = []
                for req in payload:
                    team = [p["unitId"] for p in req["PlayerList"]]
                    if team == bad_team:
                        resp.append({"Success": False, "Message": "simulated bad team"})
                    else:
                        resp.append({
                            "Success": True, "Result": 0, "BattleFrames": 1800,
                            "CurrentSeed": req["Settings"]["RandomSeed"],
                            "EnemyList": [], "Stats": {"TotalDamage": 500000},
                        })
                raw = json.dumps(resp).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        profile = json.loads((ROOT / "configs/sim_profile_cn_set.json").read_text(encoding="utf-8"))
        with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as srv:
            th = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
            th.start()
            try:
                pool = collector.FastSimPool(
                    f"http://127.0.0.1:{srv.server_port}", self.catalog, profile, batch_size=4, workers=2
                )
                cfgs = [
                    collector.SimulationConfig(quest=q, team_unit_ids=uids[:5], owned_unit_ids=uids,
                                               runs=2, use_fixed_random_seed=True, run_seeds=[43001, 43002]),
                    collector.SimulationConfig(quest=q, team_unit_ids=bad_team, owned_unit_ids=uids,
                                               runs=2, use_fixed_random_seed=True, run_seeds=[43001, 43002]),
                ]
                with tempfile.TemporaryDirectory() as tmp:
                    flog = Path(tmp) / "failed.jsonl"
                    res = pool.run_all_isolated(cfgs, strict_fail=False, failure_log=flog)
                    self.assertIsNotNone(res[0])
                    self.assertEqual([r.seed for r in res[0]], [43001, 43002])
                    self.assertIsNone(res[1])
                    self.assertEqual(pool.total_isolated_failures, 1)
                    logged = json.loads(flog.read_text(encoding="utf-8").splitlines()[0])
                    self.assertEqual(logged["team_unit_ids"], bad_team)
            finally:
                srv.shutdown()
                th.join()

        self.assertTrue(seen_payloads)
        for req in seen_payloads:
            self.assertFalse(req["IsAutoMode"])
            self.assertTrue(req["IsSetMode"])
            self.assertFalse(req["IsSemanMode"])

    def test_local_ab_benchmark_set_profile_guards_and_catalog_overrides(self):
        from importlib.util import find_spec
        if not (find_spec("torch") and find_spec("onnxruntime")):
            self.skipTest("requires torch and onnxruntime")
        import local_ab_benchmark as bench

        set_profile = json.loads((ROOT / "configs/sim_profile_cn_set.json").read_text(encoding="utf-8"))
        auto_profile = json.loads((ROOT / "configs/sim_profile_round1_cn.json").read_text(encoding="utf-8"))

        # Mixing archived AUTO win rates with SET profile is rejected unless explicit mode is chosen.
        with self.assertRaisesRegex(ValueError, "non-AUTO"):
            bench.validate_archive_sim_mode(set_profile, resimulate_archived=False, only_new_policies=False)
        bench.validate_archive_sim_mode(set_profile, resimulate_archived=True, only_new_policies=False)
        bench.validate_archive_sim_mode(set_profile, resimulate_archived=False, only_new_policies=True)
        bench.validate_archive_sim_mode(auto_profile, resimulate_archived=False, only_new_policies=False)

        cats = bench.parse_checkpoint_catalogs("r3_auto=old.json,r4_set=new.json", {"r3_auto", "r4_set"})
        self.assertEqual(cats, {"r3_auto": Path("old.json"), "r4_set": Path("new.json")})
        with self.assertRaisesRegex(ValueError, "unknown model label"):
            bench.parse_checkpoint_catalogs("missing=old.json", {"r4_set"})


if __name__ == "__main__":
    unittest.main()
