"""Unit tests for Round 3 catalog_v2, ONNX v3 decoupled architecture, utility losses, and leak-free splits."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

if find_spec("torch") is None:
    raise unittest.SkipTest("Round 3 pipeline tests require PyTorch")

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from labyrinth_nn.active_mining.identity import sha256_file
from labyrinth_nn.catalog.schema import (
    ENEMY_STATIC_FEAT_NAMES_V2,
    RELIC_STATIC_FEAT_NAMES_V2,
    UNIT_STATIC_FEAT_NAMES_V2,
    EnemyEntry,
    FeatureCatalog,
    QuestEntry,
    RelicEntry,
    ScoreSettings,
    UnitEntry,
)
from labyrinth_nn.data.dataset import BattleDataset, collate_battle_batch
from labyrinth_nn.data.sample_schema import BattleSample
from labyrinth_nn.models.critic import (
    CriticConfig,
    TowerAOnnxWrapper,
    TowerBOnnxWrapper,
    TwoTowerBattleCritic,
    TwoTowerEnsemble,
)
from labyrinth_nn.train.losses import compute_critic_loss, compute_speed_pairwise_ranking_loss
from train_round3_colab import compute_parent_state_id, load_round3_records, split_by_parent_state
from train_round3_colab import main as round3_main


def _make_synthetic_v2_catalog() -> FeatureCatalog:
    units = {}
    for i in range(1, 13):
        uid = 100001 + i * 100
        units[uid] = UnitEntry(
            unit_id=uid, name=f"u{i}", search_area_width=150 + i * 40,
            atk_type=1 if i % 2 else 2, talent_id=(i % 5) + 1, role_id=(i % 8) + 1,
            npc_enhance_id=1, has_6star=True, has_ue1=True, has_ue2=False, has_labyrinth_replace=False,
            panel_hp=50000.0, panel_atk=12000.0, panel_magic_str=10000.0, panel_def=500.0, panel_magic_def=450.0,
            static_feats=[0.1 * (j % 3) for j in range(len(UNIT_STATIC_FEAT_NAMES_V2))],
        )
    enemies = {
        770110101: EnemyEntry(
            enemy_id=770110101, unit_id=200101, name="e1", level=300, hp=500000, virtual_hp=500000,
            atk=10000, magic_str=1000, physical_def=400, magic_def=100, dodge=10, accuracy=50,
            resist_status_id=0, static_feats=[0.2] * len(ENEMY_STATIC_FEAT_NAMES_V2),
        )
    }
    quests = {
        770110101: QuestEntry(
            quest_id=770110101, wave_group_id=1, quest_type=1, area=1, limit_time=90, reward_id=1,
            enemy_ids=[770110101], wave_total_hp=500000, canonical_wave_sig="sig1", bucket="normal",
        )
    }
    relics = {
        11001 + i: RelicEntry(
            relic_id=11001 + i, name=f"r{i}", rarity=1, relic_mark_id=(i % 5) + 1, relic_mark_count=1,
            price=1800, static_feats=[0.15] * len(RELIC_STATIC_FEAT_NAMES_V2),
        )
        for i in range(6)
    }
    cat = FeatureCatalog(
        schema_version=2, db_version="202611131613", db_sha256="deadbeef", catalog_sha256="",
        max_area=5, max_difficulty=5, units=units, enemies=enemies, quests=quests, relics=relics,
        guilds={}, score_settings=ScoreSettings(), enhance_node_ids=[], environment_enemy_ids=[],
        ex_disambiguation_index={},
        unit_feat_names=list(UNIT_STATIC_FEAT_NAMES_V2),
        enemy_feat_names=list(ENEMY_STATIC_FEAT_NAMES_V2),
        relic_feat_names=list(RELIC_STATIC_FEAT_NAMES_V2),
    )
    cat.finalize_hash()
    return cat


class Round3V3Tests(unittest.TestCase):
    def test_v2_catalog_roundtrip_and_v1_omits_relic_feats(self):
        cat = _make_synthetic_v2_catalog()
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "cat_v2.json"
            cat.save(p)
            reloaded = FeatureCatalog.load(p)
            self.assertEqual(reloaded.catalog_sha256, cat.catalog_sha256)
            self.assertEqual(len(reloaded.unit_feat_names), len(UNIT_STATIC_FEAT_NAMES_V2))
            self.assertEqual(len(reloaded.enemy_feat_names), len(ENEMY_STATIC_FEAT_NAMES_V2))
            self.assertEqual(len(reloaded.relic_feat_names), len(RELIC_STATIC_FEAT_NAMES_V2))
        # Ensure schema_version=1 omits relic_feat_names and relic static_feats
        cat_v1 = _make_synthetic_v2_catalog()
        cat_v1.schema_version = 1
        cat_v1.relic_feat_names = []
        d = cat_v1.to_dict(include_hash=False)
        self.assertNotIn("relic_feat_names", d)
        for rel_d in d["relics"].values():
            self.assertNotIn("static_feats", rel_d)

    def test_v3_decoupled_architecture_unknown_normal_and_losses(self):
        cat = _make_synthetic_v2_catalog()
        cfg = CriticConfig.from_dict({
            "ablation_mode": "r3_test",
            "d_model": 64, "n_heads": 4, "n_context_layers": 2,
            "d_team": 32, "n_team_heads": 4, "n_team_layers": 2,
            "n_relic_queries": 4, "use_cross_rerank": True, "use_state_value_head": True,
            "use_relic_static_feats": True, "use_v3_heads": True,
            "damage_loss_mode": "masked_nll",
            "ranking_loss_weight": 0.5, "speed_ranking_loss_weight": 0.8,
            "expected_income_loss_weight": 0.5, "time_nll_weight": 0.1,
            "speed_affinity_loss_weight": 0.1, "cluster_win_loss_weight": 0.4,
            "state_value_loss_weight": 0.25, "state_value_rem_time_loss_weight": 0.25,
            "distill_kl_weight": 0.3, "distill_time_weight": 0.2,
            "distill_epistemic_weight": 0.1, "distill_cluster_weight": 0.2,
            "roster_max_len": 16, "relic_max_len": 8,
        }, cat)
        self.assertTrue(cfg.is_v3())
        self.assertEqual(cfg.effective_team_dim(), 32)
        self.assertEqual(cfg.relic_feat_dim, len(RELIC_STATIC_FEAT_NAMES_V2))

        model = TwoTowerBattleCritic(cfg)
        uids = cat.sorted_unit_ids()
        rids = cat.sorted_relic_ids()
        samples = [
            BattleSample(
                sample_id=f"s{i}", round_id="r3", source="sim", db_version=cat.db_version,
                quest_id=0 if i >= 2 else 770110101,
                canonical_wave_sig="unknown_normal" if i >= 2 else "sig1",
                bucket="unknown_normal" if i >= 2 else "normal",
                area=4, difficulty=5, guild_id=0,
                team_unit_ids=uids[i : i + 5], owned_unit_ids=uids, owned_unit_count=len(uids),
                owned_role_counts=[1] * 8, owned_talent_counts=[2] * 5,
                relic_ids=rids if i != 3 else [], mark_stacks=cat.mark_stacks_for_relics(rids),
                alpha_rupee=5000, outcome_counts=[6, 0, 0] if i % 2 == 0 else [5, 1, 0],
                mean_damage_ratio=1.0 if i % 2 == 0 else 0.9,
                mean_win_rem_time=0.75 if i % 2 == 0 else 0.45,
                context_id="ctx_known" if i < 2 else "ctx_unk",
            )
            for i in range(4)
        ]
        ds = BattleDataset(cat, samples, training=False, roster_max_len=16, relic_max_len=8)
        rows = [ds[i] for i in range(4)]
        for i in (2, 3):
            rows[i]["cluster_win_target"] = [0.95, 0.90, 0.85, 0.70]
            rows[i]["has_cluster_win_target"] = True
            rows[i]["win_rem_time_std_target"] = 0.08
            rows[i]["has_time_std_target"] = True
        rows[0]["state_value_target"] = 0.9
        rows[0]["has_state_value_target"] = True
        rows[0]["state_value_rem_time_target"] = 0.68
        rows[0]["has_state_value_rem_time_target"] = True
        rows[0]["teacher_outcome_probs"] = [0.9, 0.05, 0.05]
        rows[0]["teacher_win_rem_time"] = 0.70
        rows[0]["teacher_p_win_std"] = 0.03
        rows[0]["has_teacher_target"] = True
        batch = collate_battle_batch(rows)
        out = model(batch)
        loss, metrics = compute_critic_loss(out, batch, cfg)
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(float(metrics["speed_ranking_loss"]), 0.0)
        self.assertGreater(float(metrics["cluster_loss"]), 0.0)
        loss.backward()

        # Verify TowerA / TowerB ONNX wrapper chaining + heterogeneous ensemble
        a, b = TowerAOnnxWrapper(model).eval(), TowerBOnnxWrapper(model).eval()
        self.assertIn("relic_feats", a.input_names)
        self.assertEqual(a.output_names, (
            "roster_ctx", "unit_affinity", "context_summary", "env_tokens", "env_mask",
            "state_value", "unit_affinity_speed", "state_value_rem_time",
        ))
        self.assertEqual(b.output_names, (
            "outcome_probs", "damage_mean", "damage_std", "win_rem_time",
            "win_rem_time_std", "cluster_win_probs", "p_win_epistemic_std",
        ))
        with torch.no_grad():
            eval_out = model.eval()(batch)
            a_out = dict(zip(a.output_names, a(*(batch[n] for n in a.input_names)), strict=True))
            self.assertEqual(a_out["roster_ctx"].shape, (4, 16, 32))
            self.assertEqual(a_out["env_tokens"].shape, (4, 13, 32))
            b_out = dict(zip(b.output_names, b(*((a_out[n] if n in a_out else batch[n]) for n in b.input_names)), strict=True))
            self.assertEqual(b_out["cluster_win_probs"].shape, (4, 4))
            self.assertTrue(torch.allclose(b_out["outcome_probs"], eval_out["outcome_probs"], atol=1e-5))

            # Heterogeneous ensemble (d_model=64/d_team=32 + d_model=48/d_team=48)
            cfg2 = CriticConfig.from_dict({**cfg.to_dict(), "d_model": 48, "n_heads": 4, "d_team": 48, "n_team_heads": 4}, cat)
            m2 = TwoTowerBattleCritic(cfg2).eval()
            ens = TwoTowerEnsemble([model.eval(), m2])
            eout = ens(batch)
            self.assertEqual(eout["p_win_std"].shape, (4,))
            self.assertEqual(eout["cluster_win_probs"].shape, (4, 4))

    def test_speed_pairwise_loss_ignores_losing_teams(self):
        t_pred = torch.tensor([[0.3], [0.8], [0.2], [0.9]], requires_grad=True)
        t_tgt = torch.tensor([0.8, 0.3, 0.9, 0.2])
        # First pair has one losing team (0.1), should be ignored; second pair both >= 0.5, should produce positive loss
        probs = torch.tensor([[0.1, 0.0, 0.9], [0.9, 0.1, 0.0], [0.9, 0.1, 0.0], [0.8, 0.2, 0.0]])
        has_t = torch.tensor([True, True, True, True])
        loss_only_losing = compute_speed_pairwise_ranking_loss(
            t_pred[:2], t_tgt[:2], probs[:2], has_t[:2], ["c1", "c1"], min_diff=0.04
        )
        self.assertEqual(loss_only_losing.detach().item(), 0.0)
        loss_winners = compute_speed_pairwise_ranking_loss(
            t_pred[2:], t_tgt[2:], probs[2:], has_t[2:], ["c2", "c2"], min_diff=0.04
        )
        self.assertGreater(loss_winners.detach().item(), 0.0)

    @unittest.skipUnless(find_spec("onnx") and find_spec("onnxruntime"),
                         "ONNX v3 export requires ONNX and ONNX Runtime")
    def test_onnx_v3_export_and_runtime_parity(self):
        from labyrinth_nn.export.export_onnx import export_onnx

        catalog = _make_synthetic_v2_catalog()
        config = CriticConfig.from_dict({
            "d_model": 32, "n_heads": 4, "d_team": 16, "n_team_heads": 4,
            "n_context_layers": 1, "n_team_layers": 1, "n_relic_queries": 4,
            "roster_max_len": 12, "relic_max_len": 8,
            "use_cross_rerank": True, "use_state_value_head": True,
            "use_relic_static_feats": True, "use_v3_heads": True,
        }, catalog)
        with tempfile.TemporaryDirectory() as tmp:
            manifest = export_onnx(TwoTowerBattleCritic(config), catalog, tmp)
            golden = json.loads((Path(tmp) / "golden_io.json").read_text(encoding="utf-8"))

        self.assertEqual(manifest["format"], "limingjie_twotower_onnx_v3")
        dims = manifest["dimensions"]
        self.assertEqual((dims["catalog_schema_version"], dims["unit_feat_dim"],
                          dims["enemy_feat_dim"], dims["relic_feat_dim"]), (2, 49, 14, 24))
        self.assertIn("relic_feats", manifest["tower_a"]["input_names"])
        self.assertIn("p_win_epistemic_std", manifest["tower_b"]["output_names"])
        self.assertEqual(golden["cases"][-1]["name"], "unknown_normal")
        validation = golden["validation"]
        self.assertEqual(validation, manifest["validation"])
        self.assertEqual(validation["batch_sizes"], [1, 7])
        self.assertIn("batch_7", validation["max_abs_diff_by_output"])
        self.assertLess(validation["max_abs_diff"], 1e-4)

    def test_parent_state_split_quarantines_sealed_across_waves(self):
        base = {"area": 4, "difficulty": 5, "owned_unit_ids": [1, 2, 3, 4, 5], "relic_ids": [11001], "alpha_rupee": 1000, "revive_available": False}
        pid = compute_parent_state_id(base)
        with self.assertRaises(ValueError):
            compute_parent_state_id({**base, "parent_state_id": "ps_forged_mismatch"})
        recs = []
        recs.append({"parent_state_id": pid, "explicit_split": None, "sample": None})
        recs.append({"parent_state_id": pid, "explicit_split": "test", "sample": None})
        for k in range(20):
            recs.append({"parent_state_id": f"ps_other_{k}", "explicit_split": None, "sample": None})
        splits, digest = split_by_parent_state(recs, val_select_ratio=0.1, val_calib_ratio=0.1, seed=42)
        self.assertEqual(len(digest), 64)
        self.assertEqual(len(splits["sealed"]), 2)
        self.assertTrue(all(r["parent_state_id"] != pid for r in splits["train"] + splits["val_select"] + splits["val_calib"]))

    def test_standalone_s4_shard_requires_locked_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shard = root / "samples.jsonl"
            shard.write_text("", encoding="utf-8")
            (root / "s4_input_lock.json").write_text("{}", encoding="utf-8")

            with self.assertRaisesRegex(ValueError, r"Pass its directory .* containing s4_input_lock\.json"):
                load_round3_records([shard])

    def test_zero_relic_max_len_rejected_with_structured_relic_feats(self):
        cat = _make_synthetic_v2_catalog()
        with self.assertRaises(ValueError):
            CriticConfig.from_dict({
                "ablation_mode": "r3_test", "d_model": 32, "n_heads": 4,
                "use_relic_static_feats": True, "relic_max_len": 0,
            }, cat)


class Round3DistillationTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.catalog = _make_synthetic_v2_catalog()
        catalog_path = self.root / "catalog.json"
        self.catalog.save(catalog_path)
        self.samples = self.root / "samples.jsonl"
        self.checkpoint = self.root / "teacher.pt"
        self.rows = [
            {
                "sample_id": split, "split": split, "alpha_rupee": gold,
                "area": 1, "quest_id": 770110101, "bucket": "normal", "outcome_counts": [3, 0, 1],
                "team_unit_ids": list(self.catalog.units)[:5], "owned_unit_ids": list(self.catalog.units),
            }
            for gold, split in enumerate(("train", "val_select", "val_calib"), start=1000)
        ]
        self._write_samples()
        records, data_fp = load_round3_records([self.samples])
        _, split_digest = split_by_parent_state(records)
        self.provenance = {
            "catalog_sha256": self.catalog.catalog_sha256,
            "split_digest": split_digest,
            "data_fingerprint": data_fp,
        }
        input_args = ["--catalog", str(catalog_path), "--samples", str(self.samples),
                      "--device", "cpu", "--num-workers", "0"]
        self.teacher_args = ["make-teacher-targets", *input_args, "--checkpoints", str(self.checkpoint)]
        self.student_args = ["train", *input_args, "--preset", "student_a192_b128",
                             "--out-dir", str(self.root / "student")]

    def _write_samples(self):
        self.samples.write_text("".join(json.dumps(row) + "\n" for row in self.rows), encoding="utf-8")

    def _change_labels(self):
        self.rows[0]["outcome_counts"] = [1, 0, 3]
        self._write_samples()
        records, data_fp = load_round3_records([self.samples])
        _, split_digest = split_by_parent_state(records)
        self.assertEqual(split_digest, self.provenance["split_digest"])
        self.assertNotEqual(data_fp, self.provenance["data_fingerprint"])

    def test_teacher_rejects_checkpoint_after_label_change(self):
        torch.save(self.provenance, self.checkpoint)
        self._change_labels()
        targets = self.root / "targets.jsonl"

        with self.assertRaisesRegex(ValueError, r"Teacher checkpoint .* data_fingerprint"):
            round3_main([*self.teacher_args, "--out", str(targets)])
        self.assertFalse(targets.exists())

    def test_student_rejects_stale_or_missing_data_fingerprint(self):
        targets = self.root / "targets.jsonl"
        targets.write_text('{"sample_id":"train"}\n', encoding="utf-8")
        manifest_path = targets.with_suffix(".manifest.json")
        stale_manifest = {**self.provenance, "sha256": sha256_file(targets)}
        missing_fingerprint = dict(stale_manifest)
        del missing_fingerprint["data_fingerprint"]
        self._change_labels()

        for manifest in (stale_manifest, missing_fingerprint):
            with self.subTest(data_fingerprint=manifest.get("data_fingerprint")):
                manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
                with (
                    patch("train_round3_colab.Round3Dataset", side_effect=AssertionError("Training started")),
                    self.assertRaisesRegex(ValueError, r"Teacher soft-target manifest .* data_fingerprint"),
                ):
                    round3_main([*self.student_args, "--distill-targets", str(targets)])

    def test_teacher_targets_roundtrip_plain_and_gzip(self):
        config = CriticConfig.from_dict({
            "d_model": 32, "n_heads": 4, "d_team": 16, "n_team_heads": 4,
            "n_context_layers": 1, "n_team_layers": 1, "n_relic_queries": 4,
            "roster_max_len": 12, "relic_max_len": 8,
            "use_cross_rerank": True, "use_state_value_head": True,
            "use_relic_static_feats": True, "use_v3_heads": True,
        }, self.catalog)
        torch.save({**self.provenance, "config": config.to_dict(),
                    "model": TwoTowerBattleCritic(config).state_dict()}, self.checkpoint)

        loaded_targets = []
        for name in ("targets.jsonl", "targets.jsonl.gz"):
            targets = self.root / name
            round3_main([*self.teacher_args, "--out", str(targets)])
            with (
                patch("train_round3_colab.Round3Dataset", side_effect=RuntimeError("Stop before training")) as dataset,
                self.assertRaisesRegex(RuntimeError, "Stop before training"),
            ):
                round3_main([*self.student_args, "--distill-targets", str(targets)])
            teacher_map = dataset.call_args.kwargs["teacher_map"]
            self.assertEqual(set(teacher_map), {"train"}, name)
            loaded_targets.append(teacher_map)
        self.assertEqual(loaded_targets[0], loaded_targets[1])


if __name__ == "__main__":
    unittest.main()
