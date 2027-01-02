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
from train_round3_colab import (
    compute_parent_state_id,
    load_round3_records,
    split_by_parent_state,
    warm_start_model_from_checkpoint,
)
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


class Round3WarmStartTests(unittest.TestCase):
    def _make_catalog_with_units(self, unit_ids: list[int], db_version: str) -> FeatureCatalog:
        base = _make_synthetic_v2_catalog()
        units = {}
        for i, uid in enumerate(sorted(unit_ids), start=1):
            units[uid] = UnitEntry(
                unit_id=uid, name=f"u_{uid}", search_area_width=150 + (i % 7) * 40,
                atk_type=1 if i % 2 else 2, talent_id=(i % 5) + 1, role_id=(i % 8) + 1,
                npc_enhance_id=1, has_6star=True, has_ue1=True, has_ue2=False, has_labyrinth_replace=False,
                panel_hp=50000.0, panel_atk=12000.0, panel_magic_str=10000.0, panel_def=500.0, panel_magic_def=450.0,
                static_feats=[0.1 * (j % 3) for j in range(len(UNIT_STATIC_FEAT_NAMES_V2))],
            )
        cat = FeatureCatalog(
            schema_version=2, db_version=db_version, db_sha256=f"sha_{db_version}", catalog_sha256="",
            max_area=5, max_difficulty=5, units=units, enemies=dict(base.enemies), quests=dict(base.quests),
            relics=dict(base.relics), guilds={}, score_settings=ScoreSettings(), enhance_node_ids=[],
            environment_enemy_ids=[], ex_disambiguation_index={},
            unit_feat_names=list(UNIT_STATIC_FEAT_NAMES_V2),
            enemy_feat_names=list(ENEMY_STATIC_FEAT_NAMES_V2),
            relic_feat_names=list(RELIC_STATIC_FEAT_NAMES_V2),
        )
        cat.finalize_hash()
        return cat

    def test_warm_start_remaps_14_shifted_units_zeroes_new_units_and_loads_non_embeddings(self):
        # Mirror CN 202611131613 (308 units) -> 202612111840 (310 units): insert 136301, 136401 before 14 trailing units.
        prefix_ids = [100001 + i * 100 for i in range(294)]
        shifted_ids = [137101, 137401, *(180101 + i * 100 for i in range(12))]  # 14 shifted legacy units
        old_unit_ids = prefix_ids + shifted_ids
        new_unit_ids = prefix_ids + [136301, 136401] + shifted_ids
        self.assertEqual((len(old_unit_ids), len(new_unit_ids), len(shifted_ids)), (308, 310, 14))

        old_cat = self._make_catalog_with_units(old_unit_ids, "202611131613")
        new_cat = self._make_catalog_with_units(new_unit_ids, "202612111840")
        old_u_map = old_cat.unit_to_idx()
        new_u_map = new_cat.unit_to_idx()
        self.assertEqual([old_u_map[u] for u in shifted_ids], list(range(295, 309)))
        self.assertEqual([new_u_map[u] for u in shifted_ids], list(range(297, 311)))

        cfg_kwargs = {
            "d_model": 32, "n_heads": 4, "d_team": 32, "n_team_heads": 4,
            "n_context_layers": 1, "n_team_layers": 1, "n_relic_queries": 4,
            "roster_max_len": 16, "relic_max_len": 8,
            "use_cross_rerank": True, "use_state_value_head": True,
            "use_relic_static_feats": True, "use_v3_heads": True,
        }
        old_model = TwoTowerBattleCritic(CriticConfig.from_dict(cfg_kwargs, old_cat))
        with torch.no_grad():
            # Put unique deterministic values in every row of unit_emb and non-zero log_temperature.
            for idx in range(1, len(old_unit_ids) + 1):
                old_model.tower_a.unit_emb.weight[idx].fill_(float(idx) + 0.25)
            old_model.tower_a.unit_emb.weight[0].zero_()
            old_model.log_temperature.fill_(0.75)

        new_model = TwoTowerBattleCritic(CriticConfig.from_dict(cfg_kwargs, new_cat))
        with torch.no_grad():
            # Fill new_model unit_emb with sentinel non-zero values to verify new IDs are explicitly zeroed.
            new_model.tower_a.unit_emb.weight.fill_(999.0)

        with tempfile.TemporaryDirectory() as tmp:
            ckpt_path = Path(tmp) / "old_best.pt"
            torch.save({
                "catalog_sha256": old_cat.catalog_sha256,
                "config": old_model.config.to_dict(),
                "model": old_model.state_dict(),
            }, ckpt_path)
            summary = warm_start_model_from_checkpoint(new_model, ckpt_path, old_cat, new_cat)

        self.assertEqual(summary["entities"]["unit"], {"copied": 308, "reindexed": 14, "new_zeroed": 2, "dropped": 0})
        self.assertEqual(summary["entities"]["enemy"]["new_zeroed"], 0)
        self.assertEqual(summary["entities"]["quest"]["new_zeroed"], 0)
        self.assertEqual(summary["entities"]["relic"]["new_zeroed"], 0)

        old_w = old_model.tower_a.unit_emb.weight
        new_w = new_model.tower_a.unit_emb.weight
        # Padding row 0 preserved as zero.
        self.assertTrue(torch.equal(new_w[0], torch.zeros_like(new_w[0])))
        # All 14 shifted legacy units land at 297..310 matching old rows 295..308 bit-for-bit.
        for uid in shifted_ids:
            self.assertEqual(new_u_map[uid], old_u_map[uid] + 2)
            self.assertTrue(torch.equal(new_w[new_u_map[uid]], old_w[old_u_map[uid]]), f"mismatch for shifted {uid}")
        # All 294 unshifted legacy units also match bit-for-bit.
        for uid in prefix_ids:
            self.assertTrue(torch.equal(new_w[new_u_map[uid]], old_w[old_u_map[uid]]))
        # Both newly added units are explicitly zeroed.
        for new_uid in (136301, 136401):
            self.assertTrue(torch.equal(new_w[new_u_map[new_uid]], torch.zeros_like(new_w[0])), f"{new_uid} not zeroed")
        # Non-embedding weights copied identically, while log_temperature resets to 0.0.
        self.assertEqual(float(new_model.log_temperature.item()), 0.0)
        old_sd, new_sd = old_model.state_dict(), new_model.state_dict()
        for key in new_sd:
            if key in {"tower_a.unit_emb.weight", "tower_a.enemy_emb.weight", "tower_a.quest_emb.weight",
                       "tower_a.relic_emb.weight", "log_temperature"}:
                continue
            self.assertTrue(torch.equal(new_sd[key], old_sd[key]), f"non-embedding tensor mismatch: {key}")

    def test_cli_warm_start_resume_exclusivity_and_no_implicit_distill(self):
        old_cat = self._make_catalog_with_units([100101 + i * 100 for i in range(10)], "202611131613")
        new_cat = self._make_catalog_with_units([100101 + i * 100 for i in range(10)] + [136301, 136401], "202612111840")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            old_cat_path = old_cat.save(root / "old_cat.json")
            new_cat_path = new_cat.save(root / "new_cat.json")
            samples = root / "samples.jsonl"
            uids = new_cat.sorted_unit_ids()
            rows = [
                {
                    "sample_id": f"s_{split}_{k}", "split": split, "alpha_rupee": 1000 + k + idx * 100,
                    "area": 1, "quest_id": 770110101, "bucket": "normal", "outcome_counts": [3, 0, 1],
                    "mean_damage_ratio": 1.0, "mean_win_rem_time": 0.6,
                    "team_unit_ids": uids[:5], "owned_unit_ids": uids, "context_id": f"ctx_{split}_{k}",
                }
                for idx, split in enumerate(("train", "val_select", "val_calib"))
                for k in range(2)
            ]
            samples.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")

            from train_round3_colab import PRESETS
            old_cfg = CriticConfig.from_dict(dict(PRESETS["diag_v3_loss"]), old_cat)
            old_model = TwoTowerBattleCritic(old_cfg)
            ckpt_path = root / "r3_best.pt"
            torch.save({
                "catalog_sha256": old_cat.catalog_sha256,
                "config": old_cfg.to_dict(),
                "model": old_model.state_dict(),
            }, ckpt_path)

            out_dir = root / "run_set"
            base_args = [
                "train", "--preset", "diag_v3_loss", "--catalog", str(new_cat_path),
                "--samples", str(samples), "--out-dir", str(out_dir),
                "--device", "cpu", "--amp-dtype", "none", "--num-workers", "0",
                "--epochs", "1", "--batch-size", "4", "--max-steps", "1",
            ]
            # First run with --init-from-checkpoint + --auto-resume (no last.pt yet) is allowed,
            # and must NOT load any teacher soft targets when --distill-targets is omitted.
            with patch("train_round3_colab.Round3Dataset", wraps=__import__("train_round3_colab").Round3Dataset) as ds_cls:
                round3_main([
                    *base_args, "--auto-resume",
                    "--init-from-checkpoint", str(ckpt_path),
                    "--init-from-catalog", str(old_cat_path),
                ])
                # Train dataset is the first Round3Dataset call; teacher_map must be empty.
                self.assertEqual(ds_cls.call_args_list[0].kwargs.get("teacher_map"), {})

            self.assertTrue((out_dir / "last.pt").is_file())
            summary = json.loads((out_dir / "train_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["warm_start"]["entities"]["unit"]["new_zeroed"], 2)

            # Mutually exclusive once last.pt exists when --auto-resume is requested.
            with self.assertRaisesRegex(ValueError, "Cannot combine --init-from-checkpoint with --auto-resume"):
                round3_main([
                    *base_args, "--auto-resume",
                    "--init-from-checkpoint", str(ckpt_path),
                    "--init-from-catalog", str(old_cat_path),
                ])

            # Resuming without --init-from-checkpoint succeeds cleanly using saved provenance.
            round3_main([*base_args, "--auto-resume"])

            # Providing only one of the two warm-start flags is rejected.
            with self.assertRaisesRegex(ValueError, "provided together"):
                round3_main([*base_args, "--init-from-checkpoint", str(ckpt_path)])

    def test_load_round3_records_verifies_round4_manifests_and_quarantines_sealed(self):
        import gzip

        cat = _make_synthetic_v2_catalog()
        uids = cat.sorted_unit_ids()
        with tempfile.TemporaryDirectory() as tmp:
            stage_dir = Path(tmp) / "s4_eval"
            stage_dir.mkdir()
            shard = stage_dir / "s4_eval_shard_0000.jsonl.gz"
            row = {
                "sample_id": "r4_sealed_1", "round_id": "r4_set_s4_eval", "source": "sim",
                "db_version": cat.db_version, "quest_id": 770110101, "canonical_wave_sig": "sig1",
                "bucket": "normal", "area": 1, "difficulty": 5, "guild_id": 0,
                "team_unit_ids": uids[:5], "owned_unit_ids": uids, "owned_unit_count": len(uids),
                "owned_role_counts": [0] * 8, "owned_talent_counts": [0] * 5,
                "relic_ids": [], "mark_stacks": [0] * 5, "alpha_rupee": 5000,
                "outcome_counts": [2, 1, 0], "mean_damage_ratio": 0.9, "mean_win_rem_time": 0.6,
                "split": "sealed",
            }
            with gzip.open(shard, "wt", encoding="utf-8") as fh:
                fh.write(json.dumps(row) + "\n")
            (stage_dir / "s4_eval.manifest.json").write_text(json.dumps({
                "stage": "s4_eval",
                "shards": {shard.name: {"sha256": sha256_file(shard), "rows": 1}},
            }), encoding="utf-8")

            records, _ = load_round3_records([stage_dir])
            splits, _ = split_by_parent_state(records)
            self.assertEqual(len(splits["sealed"]), 1)
            self.assertEqual(len(splits["train"]), 0)

            # Corrupting shard breaks manifest verification.
            with gzip.open(shard, "wt", encoding="utf-8") as fh:
                fh.write(json.dumps({**row, "alpha_rupee": 9999}) + "\n")
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                load_round3_records([stage_dir])

    @unittest.skipUnless(find_spec("onnx") and find_spec("onnxruntime"),
                         "5-stage end-to-end smoke test requires ONNX and ONNX Runtime")
    def test_five_stage_pure_set_warm_start_train_eval_export_end_to_end(self):
        import gzip
        from train_round3_colab import PRESETS

        old_unit_ids = [100101 + i * 100 for i in range(10)] + [137101, 137401]
        new_unit_ids = [100101 + i * 100 for i in range(10)] + [136301, 136401, 137101, 137401]
        old_cat = self._make_catalog_with_units(old_unit_ids, "202611131613")
        new_cat = self._make_catalog_with_units(new_unit_ids, "202612111840")
        uids = new_cat.sorted_unit_ids()

        def write_stage(stage_root: Path, stage_name: str, rows: list[dict]) -> Path:
            sd = stage_root / stage_name
            sd.mkdir(parents=True, exist_ok=True)
            shard = sd / f"{stage_name}_shard_0000.jsonl.gz"
            with gzip.open(shard, "wt", encoding="utf-8") as fh:
                for r in rows:
                    fh.write(json.dumps(r) + "\n")
            (sd / f"{stage_name}.manifest.json").write_text(json.dumps({
                "stage": stage_name,
                "sim_mode": "pure_set",
                "complete": True,
                "shards": {shard.name: {"sha256": sha256_file(shard), "rows": len(rows)}},
            }), encoding="utf-8")
            return sd

        def make_row(sid: str, round_id: str, gold: int, *, bucket: str = "normal", quest_id: int = 770110101,
                     split: str | None = None, team_offset: int = 0, wins: int = 2, cid: str = ""):
            row = {
                "sample_id": sid, "round_id": round_id, "source": "sim", "sim_mode": "pure_set",
                "db_version": new_cat.db_version, "quest_id": quest_id,
                "canonical_wave_sig": "unknown_normal" if bucket == "unknown_normal" else "sig1",
                "bucket": bucket, "area": 1, "difficulty": 5, "guild_id": 0,
                "team_unit_ids": uids[team_offset : team_offset + 5], "owned_unit_ids": uids,
                "owned_unit_count": len(uids), "owned_role_counts": [1] * 8, "owned_talent_counts": [2] * 5,
                "relic_ids": [11001], "mark_stacks": [1, 0, 0, 0, 0], "alpha_rupee": gold,
                "outcome_counts": [wins, 0, max(0, 3 - wins)], "mean_damage_ratio": 1.0 if wins else 0.4,
                "mean_win_rem_time": 0.65 if wins else None, "context_id": cid, "n_runs": 3,
            }
            if bucket == "unknown_normal":
                row["cluster_win_probs"] = [0.9, 0.8, 0.7, 0.5]
            if split is not None:
                row["split"] = split
            return row

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            old_cat_path = old_cat.save(root / "old_cat.json")
            new_cat_path = new_cat.save(root / "new_cat.json")
            coll = root / "collection"

            # 5 pure SET stage directories (NO old AUTO s4_round1 / data_r2)
            # Ensure s4_eval carries explicit sealed/val_calib/val_select and relabel_3a has one overlapping sealed parent.
            d_3a = write_stage(coll, "relabel_3a", [
                make_row("r4a_tr_0", "r4_set_3a", 1000, team_offset=0, wins=3, cid="c_tr_0"),
                make_row("r4a_tr_1", "r4_set_3a", 1000, team_offset=1, wins=0, cid="c_tr_0"),
                make_row("r4a_tr_2", "r4_set_3a", 1100, team_offset=0, wins=2, cid="c_tr_1"),
                make_row("r4a_tr_3", "r4_set_3a", 1100, team_offset=2, wins=1, cid="c_tr_1"),
                # Same physical parent (gold=9000) as s4_eval sealed -> MUST be quarantined into sealed!
                make_row("r4a_overlap_sealed", "r4_set_3a", 9000, team_offset=3, wins=2, cid="c_seal_ov"),
            ])
            d_3an = write_stage(coll, "relabel_3an", [
                make_row("r4an_tr", "r4_set_3an", 2000, bucket="unknown_normal", quest_id=0, split="train", cid="c_an_tr"),
                make_row("r4an_v0", "r4_set_3an", 2100, bucket="unknown_normal", quest_id=0, split="val", cid="c_an_v0"),
                make_row("r4an_v1", "r4_set_3an", 2200, bucket="unknown_normal", quest_id=0, split="val", cid="c_an_v1"),
                make_row("r4an_se", "r4_set_3an", 2300, bucket="unknown_normal", quest_id=0, split="sealed", cid="c_an_se"),
            ])
            d_exp = write_stage(coll, "explore_set", [
                make_row("r4exp_0", "r4_set_explore", 3000, team_offset=0, wins=3, cid="c_exp_0"),
                make_row("r4exp_1", "r4_set_explore", 3000, team_offset=2, wins=0, cid="c_exp_0"),
            ])
            d_nu = write_stage(coll, "new_units", [
                make_row("r4nu_0", "r4_set_new_units", 4000, team_offset=4, wins=3, cid="c_nu_0"),
                make_row("r4nu_1", "r4_set_new_units", 4000, team_offset=0, wins=1, cid="c_nu_0"),
            ])
            d_s4 = write_stage(coll, "s4_eval", [
                make_row("r4s4_sel_0", "r4_set_s4_eval", 7000, split="val_select", team_offset=0, wins=3, cid="c_s4_sel"),
                make_row("r4s4_sel_1", "r4_set_s4_eval", 7000, split="val_select", team_offset=1, wins=0, cid="c_s4_sel"),
                make_row("r4s4_cal_0", "r4_set_s4_eval", 8000, split="val_calib", team_offset=0, wins=3, cid="c_s4_cal"),
                make_row("r4s4_cal_1", "r4_set_s4_eval", 8000, split="val_calib", team_offset=1, wins=0, cid="c_s4_cal"),
                make_row("r4s4_se_0", "r4_set_s4_eval", 9000, split="sealed", team_offset=0, wins=3, cid="c_s4_se"),
                make_row("r4s4_se_1", "r4_set_s4_eval", 9000, split="sealed", team_offset=1, wins=0, cid="c_s4_se"),
                make_row("r4s4_se_2", "r4_set_s4_eval", 9100, split="sealed", team_offset=2, wins=0, cid="c_s4_se2"),
                make_row("r4s4_se_3", "r4_set_s4_eval", 9100, split="sealed", team_offset=0, wins=3, cid="c_s4_se2"),
            ])
            stage_dirs = [d_3a, d_3an, d_exp, d_nu, d_s4]

            # Verify cross-source parent isolation (r4a_overlap_sealed quarantined into sealed!)
            recs, _ = load_round3_records(stage_dirs)
            splits, _ = split_by_parent_state(recs, seed=42)
            sealed_ids = {r["sample"].sample_id for r in splits["sealed"]}
            self.assertIn("r4a_overlap_sealed", sealed_ids)
            self.assertIn("r4an_se", sealed_ids)
            self.assertIn("r4s4_se_0", sealed_ids)
            self.assertNotIn("r4a_overlap_sealed", {r["sample"].sample_id for r in splits["train"]})

            # Create warm-start source checkpoint with known non-zero epistemic_log_std weights.
            old_cfg = CriticConfig.from_dict(dict(PRESETS["diag_v3_loss"]), old_cat)
            old_model = TwoTowerBattleCritic(old_cfg)
            with torch.no_grad():
                old_model.tower_b.epistemic_log_std.weight.fill_(0.05)
                old_model.tower_b.epistemic_log_std.bias.fill_(-3.5)
            old_epi_w = old_model.tower_b.epistemic_log_std.weight.detach().clone()
            old_epi_b = old_model.tower_b.epistemic_log_std.bias.detach().clone()
            r3_ckpt = root / "r3_best.pt"
            torch.save({
                "catalog_sha256": old_cat.catalog_sha256,
                "config": old_cfg.to_dict(),
                "model": old_model.state_dict(),
            }, r3_ckpt)

            # 1) Train (warm-start, no --distill-targets)
            run_dir = root / "run_r4"
            round3_main([
                "train", "--preset", "diag_v3_loss", "--catalog", str(new_cat_path),
                "--samples", *[str(d) for d in stage_dirs],
                "--out-dir", str(run_dir), "--epochs", "1", "--batch-size", "4",
                "--device", "cpu", "--amp-dtype", "none", "--num-workers", "0",
                "--init-from-checkpoint", str(r3_ckpt), "--init-from-catalog", str(old_cat_path),
                "--auto-resume",
            ])
            trained_ckpt = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=True)
            # Epistemic head must remain frozen (exact warm-start weights, zero AdamW decay drift).
            self.assertTrue(torch.equal(trained_ckpt["model"]["tower_b.epistemic_log_std.weight"], old_epi_w))
            self.assertTrue(torch.equal(trained_ckpt["model"]["tower_b.epistemic_log_std.bias"], old_epi_b))
            summary = json.loads((run_dir / "train_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["epistemic_head_mode"], "frozen_warm_start")

            # 2) Export ONNX v3 with < 10M byte gate and SHA256SUMS.txt
            export_dir = root / "export_r4"
            round3_main([
                "export", "--catalog", str(new_cat_path), "--checkpoint", str(run_dir / "best.pt"),
                "--out-dir", str(export_dir), "--max-onnx-bytes", "10000000",
            ])
            sums_lines = (export_dir / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(sums_lines), 6)
            for line in sums_lines:
                expected_h, fname = line.split()
                self.assertEqual(sha256_file(export_dir / fname), expected_h)

            # 3) Sealed Eval (raw/temp/bcal, gold-masked, epistemic_std, CPU ORT latency)
            eval_out = root / "eval_sealed.json"
            round3_main([
                "eval", "--catalog", str(new_cat_path), "--checkpoint", str(run_dir / "best.pt"),
                "--samples", *[str(d) for d in stage_dirs],
                "--out", str(eval_out), "--onnx-dir", str(export_dir),
                "--device", "cpu", "--amp-dtype", "none", "--num-workers", "0", "--batch-size", "4",
            ])
            report = json.loads(eval_out.read_text(encoding="utf-8"))
            self.assertEqual(report["sealed_total"], len(splits["sealed"]))
            self.assertEqual(report["s4_sealed_count"], 4)
            for key in ("nll_raw", "nll_temp", "nll_bcal", "s4_eval_raw", "s4_eval_temp", "s4_eval_bcal",
                        "s4_gold_masked_bcal_global", "epistemic_std", "onnx_latency"):
                self.assertIn(key, report)
            self.assertTrue(report["onnx_latency"]["under_10m_bytes"])
            self.assertGreater(report["onnx_latency"]["est_512_p95_ms"], 0.0)
            self.assertLess(report["epistemic_std"]["p50"], 0.25)

            # 4) Verify best.pt loads cleanly in local_ab_benchmark.TorchScorer (weights_only=True path!)
            from local_ab_benchmark import TorchScorer
            scorer = TorchScorer(run_dir / "best.pt", new_cat, device="cpu")
            self.assertIsNotNone(scorer.calibration)


class TwD7D10PipelineTests(unittest.TestCase):
    def _make_tw_d7_d10_catalog(self) -> FeatureCatalog:
        units = {}
        for i in range(1, 13):
            uid = 100001 + i * 100
            units[uid] = UnitEntry(
                unit_id=uid, name=f"tw_u{i}", search_area_width=140 + i * 45,
                atk_type=1 if i % 2 else 2, talent_id=(i % 5) + 1, role_id=(i % 8) + 1,
                npc_enhance_id=1, has_6star=True, has_ue1=True, has_ue2=(i % 3 == 0),
                has_labyrinth_replace=False,
                panel_hp=60000.0, panel_atk=14000.0, panel_magic_str=12000.0,
                panel_def=600.0, panel_magic_def=550.0,
                mech_flags={
                    "tp_battery_ally": i in (1, 4, 7),
                    "action_speed_buff": i in (2, 5, 8),
                    "opening_accel": i in (1, 2, 3),
                    "heal_or_regen": i in (3, 6, 9),
                    "pdef_down": i in (1, 5),
                    "mdef_down": i in (2, 6),
                },
                static_feats=[0.1 * (j % 4) for j in range(len(UNIT_STATIC_FEAT_NAMES_V2))],
            )
        enemies = {
            770113701: EnemyEntry(
                enemy_id=770113701, unit_id=200101, name="e_norm", level=410, hp=900000, virtual_hp=900000,
                atk=15000, magic_str=3000, physical_def=500, magic_def=200, dodge=10, accuracy=60,
                resist_status_id=0, static_feats=[0.25] * len(ENEMY_STATIC_FEAT_NAMES_V2),
            ),
            770534101: EnemyEntry(
                enemy_id=770534101, unit_id=200501, name="e_boss5f", level=650, hp=5000000, virtual_hp=5000000,
                atk=35000, magic_str=15000, physical_def=900, magic_def=900, dodge=10, accuracy=80,
                resist_status_id=0, is_boss_unit=True, static_feats=[0.4] * len(ENEMY_STATIC_FEAT_NAMES_V2),
            ),
        }
        quests = {
            770113702: QuestEntry(
                quest_id=770113702, wave_group_id=770113701, quest_type=1, area=1, limit_time=90, reward_id=711,
                enemy_ids=[770113701], wave_total_hp=900000, canonical_wave_sig="tw_sig_d7", bucket="normal",
            ),
            770113703: QuestEntry(
                quest_id=770113703, wave_group_id=770113701, quest_type=1, area=1, limit_time=90, reward_id=811,
                enemy_ids=[770113701], wave_total_hp=900000, canonical_wave_sig="tw_sig_d8", bucket="normal",
            ),
            770113704: QuestEntry(
                quest_id=770113704, wave_group_id=770113701, quest_type=1, area=1, limit_time=90, reward_id=911,
                enemy_ids=[770113701], wave_total_hp=900000, canonical_wave_sig="tw_sig_d9", bucket="normal",
            ),
            770534101: QuestEntry(
                quest_id=770534101, wave_group_id=770534101, quest_type=3, area=5, limit_time=85, reward_id=553,
                enemy_ids=[770534101], wave_total_hp=5000000, canonical_wave_sig="tw_sig_d10_boss", bucket="boss_5f_d5",
                is_difficulty5_boss=True,
            ),
        }
        relics = {
            11001 + i: RelicEntry(
                relic_id=11001 + i, name=f"tw_r{i}", rarity=1, relic_mark_id=(i % 5) + 1, relic_mark_count=1,
                price=1800, static_feats=[0.12] * len(RELIC_STATIC_FEAT_NAMES_V2),
            )
            for i in range(6)
        }
        cat = FeatureCatalog(
            schema_version=2, db_version="tw_620030", db_sha256="twdeadbeef", catalog_sha256="",
            max_area=5, max_difficulty=10, units=units, enemies=enemies, quests=quests, relics=relics,
            guilds={}, score_settings=ScoreSettings(), enhance_node_ids=list(range(1, 82)),
            environment_enemy_ids=[770900701, 770900801, 770900901, 770901001],
            ex_disambiguation_index={},
            unit_feat_names=list(UNIT_STATIC_FEAT_NAMES_V2),
            enemy_feat_names=list(ENEMY_STATIC_FEAT_NAMES_V2),
            relic_feat_names=list(RELIC_STATIC_FEAT_NAMES_V2),
        )
        cat.finalize_hash()
        return cat

    def test_tw_presets_and_stage_manifest_registration(self):
        from train_round3_colab import CONTRAST_GROUP_ROUNDS, KNOWN_STAGE_MANIFESTS, PRESETS

        tw_cat = self._make_tw_d7_d10_catalog()
        expected_dims = {
            "tw_a128_b128": (128, 128),
            "tw_a96_b128": (96, 128),
            "tw_a112_b112": (112, 112),
        }
        for name, (dm, dt) in expected_dims.items():
            self.assertIn(name, PRESETS)
            raw = PRESETS[name]
            self.assertEqual(raw["max_difficulties"], 16)
            self.assertTrue(raw["use_v3_heads"])
            self.assertTrue(raw["use_relic_static_feats"])
            self.assertEqual(raw["n_relic_queries"], 8)
            self.assertTrue(raw["use_cross_rerank"])
            self.assertTrue(raw["use_state_value_head"])
            cfg = CriticConfig.from_dict(dict(raw), tw_cat)
            self.assertEqual((cfg.d_model, cfg.effective_team_dim(), cfg.max_difficulties), (dm, dt, 16))
            model = TwoTowerBattleCritic(cfg)
            self.assertEqual(tuple(model.tower_a.diff_emb.weight.shape), (16, dm))

        for st in ("tw_base_t1", "tw_base_t2", "tw_new_units_t1", "tw_new_units_t2", "tw_hard_t2", "tw_sealed"):
            self.assertIn(f"{st}.manifest.json", KNOWN_STAGE_MANIFESTS)
        for st in ("tw_base_t1", "tw_base_t2", "tw_new_units_t1", "tw_new_units_t2", "tw_hard_t2"):
            self.assertIn(st, CONTRAST_GROUP_ROUNDS)
        self.assertNotIn("tw_sealed", CONTRAST_GROUP_ROUNDS)

    def test_warm_start_expands_diff_emb_from_d5_anchor_and_skips_untrained_rows(self):
        old_cat = _make_synthetic_v2_catalog()
        new_cat = self._make_tw_d7_d10_catalog()
        base_cfg = {
            "d_model": 32, "n_heads": 4, "d_team": 32, "n_team_heads": 4,
            "n_context_layers": 1, "n_team_layers": 1, "n_relic_queries": 4,
            "roster_max_len": 16, "relic_max_len": 8,
            "use_cross_rerank": True, "use_state_value_head": True,
            "use_relic_static_feats": True, "use_v3_heads": True,
        }
        old_model = TwoTowerBattleCritic(CriticConfig.from_dict({**base_cfg, "max_difficulties": 10}, old_cat))
        with torch.no_grad():
            for row_i in range(6):
                old_model.tower_a.diff_emb.weight[row_i].fill_(float(row_i) + 0.5)
            # Mark untrained CN rows 6..9 with unmistakable sentinel values.
            old_model.tower_a.diff_emb.weight[6:].fill_(999.0)

        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "cn_r4_best.pt"
            torch.save({
                "catalog_sha256": old_cat.catalog_sha256,
                "config": old_model.config.to_dict(),
                "model": old_model.state_dict(),
            }, ckpt)
            new_m1 = TwoTowerBattleCritic(CriticConfig.from_dict({**base_cfg, "max_difficulties": 16}, new_cat))
            new_m2 = TwoTowerBattleCritic(CriticConfig.from_dict({**base_cfg, "max_difficulties": 16}, new_cat))
            info1 = warm_start_model_from_checkpoint(new_m1, ckpt, old_cat, new_cat)
            info2 = warm_start_model_from_checkpoint(new_m2, ckpt, old_cat, new_cat)

        self.assertEqual(info1["diff_emb"]["mode"], "expanded_from_anchor")
        self.assertEqual(info1["diff_emb"]["copied_rows"], [0, 5])
        self.assertEqual(info1["diff_emb"]["anchored_rows"], [6, 15])
        self.assertEqual(info1["diff_emb"]["anchor_row"], 5)

        w_old = old_model.tower_a.diff_emb.weight
        w_new = new_m1.tower_a.diff_emb.weight
        # Deterministic across calls.
        self.assertTrue(torch.equal(w_new, new_m2.tower_a.diff_emb.weight))
        # Rows 0..5 exact copy.
        self.assertTrue(torch.equal(w_new[:6], w_old[:6]))
        # Rows 6..15 anchored near row 5 (value 5.5), NOT near sentinel 999.0, and distinct from each other.
        anchor = w_old[5]
        for r in range(6, 16):
            delta = (w_new[r] - anchor).abs().max().item()
            self.assertLess(delta, 0.1)
            self.assertGreater(delta, 1e-4)
        self.assertFalse(torch.equal(w_new[9], w_new[10]))

    def test_undistilled_epistemic_neutralization_and_phase2_distill_unfreeze(self):
        tw_cat = self._make_tw_d7_d10_catalog()
        uids = tw_cat.sorted_unit_ids()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cat_path = tw_cat.save(root / "tw_cat.json")
            samples = root / "samples.jsonl"
            rows = []
            for s_idx, split in enumerate(("train", "val_select", "val_calib")):
                for k, (diff, qid, bucket) in enumerate((
                    (7, 770113702, "normal"),
                    (10, 770534101, "boss_5f_d5"),
                )):
                    rows.append({
                        "sample_id": f"tw_{split}_{k}", "round_id": "tw_base_t1", "split": split,
                        "db_version": tw_cat.db_version, "quest_id": qid, "bucket": bucket,
                        "area": tw_cat.quests[qid].area, "difficulty": diff,
                        "alpha_rupee": 1000 + s_idx * 100 + k, "outcome_counts": [3 - k, 0, k + 1],
                        "mean_damage_ratio": 0.9, "mean_win_rem_time": 0.6,
                        "team_unit_ids": uids[k : k + 5], "owned_unit_ids": uids,
                        "context_id": f"ctx_{split}_{k}",
                    })
            samples.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")

            # Phase 1 Plan B (scratch, no distillation): epistemic_log_std must be neutralized & frozen.
            out_b = root / "plan_b_p1"
            round3_main([
                "train", "--preset", "tw_a96_b128", "--catalog", str(cat_path),
                "--samples", str(samples), "--out-dir", str(out_b),
                "--device", "cpu", "--amp-dtype", "none", "--num-workers", "0",
                "--epochs", "1", "--batch-size", "4", "--max-steps", "1",
            ])
            ckpt_b = torch.load(out_b / "best.pt", map_location="cpu", weights_only=True)
            self.assertEqual(ckpt_b["epistemic_head_status"], "neutralized_frozen")
            self.assertTrue(torch.equal(
                ckpt_b["model"]["tower_b.epistemic_log_std.weight"],
                torch.zeros_like(ckpt_b["model"]["tower_b.epistemic_log_std.weight"]),
            ))
            self.assertAlmostEqual(float(ckpt_b["model"]["tower_b.epistemic_log_std.bias"].item()), -6.0, places=5)
            summary_b = json.loads((out_b / "train_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary_b["epistemic_head_status"], "neutralized_frozen")

            # Verify actual forward output p_win_epistemic_std < 0.01 everywhere.
            m_b = TwoTowerBattleCritic(CriticConfig.from_dict(ckpt_b["config"], tw_cat)).eval()
            m_b.load_state_dict(ckpt_b["model"], strict=True)
            ds = BattleDataset(tw_cat, [BattleSample.from_dict({
                **rows[0], "source": "sim", "canonical_wave_sig": "tw_sig_d7", "guild_id": 0,
                "owned_unit_count": len(uids), "owned_role_counts": [1] * 8, "owned_talent_counts": [2] * 5,
                "relic_ids": [], "mark_stacks": [0] * 5,
            })], training=False)
            with torch.no_grad():
                epi_val = float(m_b(collate_battle_batch([ds[0]]))["p_win_epistemic_std"].item())
            self.assertLess(epi_val, 0.01)

            # Warm-starting from a neutralized checkpoint without distillation must stay neutralized.
            out_b_ws = root / "plan_b_ws_nodistill"
            round3_main([
                "train", "--preset", "tw_a96_b128", "--catalog", str(cat_path),
                "--samples", str(samples), "--out-dir", str(out_b_ws),
                "--device", "cpu", "--amp-dtype", "none", "--num-workers", "0",
                "--epochs", "1", "--batch-size", "4", "--max-steps", "1",
                "--init-from-checkpoint", str(out_b / "best.pt"), "--init-from-catalog", str(cat_path),
            ])
            self.assertEqual(
                json.loads((out_b_ws / "train_summary.json").read_text(encoding="utf-8"))["epistemic_head_status"],
                "neutralized_frozen",
            )

            # Phase 2 distillation unfreezes and trains epistemic_log_std.
            targets_path = root / "teacher_targets.jsonl.gz"
            round3_main([
                "make-teacher-targets", "--catalog", str(cat_path),
                "--checkpoints", str(out_b / "best.pt"),
                "--samples", str(samples), "--out", str(targets_path),
                "--device", "cpu", "--num-workers", "0", "--batch-size", "4",
            ])
            out_b_p2 = root / "plan_b_p2_distill"
            round3_main([
                "train", "--preset", "tw_a96_b128", "--catalog", str(cat_path),
                "--samples", str(samples), "--out-dir", str(out_b_p2),
                "--distill-targets", str(targets_path), "--distill-epistemic-weight", "0.15",
                "--device", "cpu", "--amp-dtype", "none", "--num-workers", "0",
                "--epochs", "1", "--batch-size", "4", "--max-steps", "1",
                "--init-from-checkpoint", str(out_b / "best.pt"), "--init-from-catalog", str(cat_path),
            ])
            ckpt_p2 = torch.load(out_b_p2 / "best.pt", map_location="cpu", weights_only=True)
            self.assertEqual(ckpt_p2["epistemic_head_status"], "distilled")
            self.assertGreater(float(ckpt_p2["model"]["tower_b.epistemic_log_std.weight"].abs().max().item()), 0.0)

    def test_plan_a_warm_start_auto_resume_preserves_frozen_epistemic_status_and_weights(self):
        from train_round3_colab import PRESETS

        old_cat = _make_synthetic_v2_catalog()
        tw_cat = self._make_tw_d7_d10_catalog()
        uids = tw_cat.sorted_unit_ids()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            old_cat_path = old_cat.save(root / "cn_cat.json")
            tw_cat_path = tw_cat.save(root / "tw_cat.json")
            samples = root / "tw_samples.jsonl"
            rows = []
            for s_idx, split in enumerate(("train", "val_select", "val_calib")):
                for k, (diff, qid, bucket) in enumerate((
                    (7, 770113702, "normal"),
                    (10, 770534101, "boss_5f_d5"),
                )):
                    rows.append({
                        "sample_id": f"twa_{split}_{k}", "round_id": "tw_base_t1", "split": split,
                        "db_version": tw_cat.db_version, "quest_id": qid, "bucket": bucket,
                        "area": tw_cat.quests[qid].area, "difficulty": diff,
                        "alpha_rupee": 1500 + s_idx * 100 + k, "outcome_counts": [3 - k, 0, k + 1],
                        "mean_damage_ratio": 0.9, "mean_win_rem_time": 0.6,
                        "team_unit_ids": uids[k : k + 5], "owned_unit_ids": uids,
                        "context_id": f"ctx_a_{split}_{k}",
                    })
            samples.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")

            # Build CN R4-like source checkpoint (max_difficulties=10) with trained non-zero epistemic head.
            old_cfg = CriticConfig.from_dict({**PRESETS["diag_v3_loss"], "max_difficulties": 10}, old_cat)
            old_model = TwoTowerBattleCritic(old_cfg)
            with torch.no_grad():
                old_model.tower_b.epistemic_log_std.weight.fill_(0.07)
                old_model.tower_b.epistemic_log_std.bias.fill_(-3.2)
            expected_epi_w = old_model.tower_b.epistemic_log_std.weight.detach().clone()
            expected_epi_b = old_model.tower_b.epistemic_log_std.bias.detach().clone()
            cn_ckpt = root / "cn_r4_best.pt"
            torch.save({
                "catalog_sha256": old_cat.catalog_sha256,
                "config": old_cfg.to_dict(),
                "model": old_model.state_dict(),
                "epistemic_head_mode": "frozen_warm_start",
                "epistemic_head_status": "frozen_warm_start",
            }, cn_ckpt)

            run_dir = root / "plan_a_run"
            common_args = [
                "train", "--preset", "tw_a128_b128", "--catalog", str(tw_cat_path),
                "--samples", str(samples), "--out-dir", str(run_dir),
                "--device", "cpu", "--amp-dtype", "none", "--num-workers", "0",
                "--epochs", "2", "--batch-size", "4", "--max-steps", "1", "--auto-resume",
            ]
            # First leg: warm-start and run epoch 0, then simulate interruption before epoch 1 by truncating last.pt.
            round3_main([
                *common_args,
                "--init-from-checkpoint", str(cn_ckpt), "--init-from-catalog", str(old_cat_path),
            ])
            last_st = torch.load(run_dir / "last.pt", map_location="cpu", weights_only=False)
            self.assertEqual(last_st["epistemic_head_status"], "frozen_warm_start")
            self.assertEqual(last_st["epistemic_head_mode"], "frozen_warm_start")
            # Rewind epoch to 0 so the resumed run actually executes epoch 1.
            last_st["epoch"] = 0
            last_st["history"] = last_st["history"][:1]
            torch.save(last_st, run_dir / "last.pt")

            # Second leg: resume WITHOUT --init-from-checkpoint; must preserve frozen_warm_start & exact weights.
            round3_main(common_args)
            resumed_best = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=True)
            resumed_last = torch.load(run_dir / "last.pt", map_location="cpu", weights_only=True)
            resumed_summary = json.loads((run_dir / "train_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(resumed_best["epistemic_head_status"], "frozen_warm_start")
            self.assertEqual(resumed_best["epistemic_head_mode"], "frozen_warm_start")
            self.assertEqual(resumed_last["epistemic_head_status"], "frozen_warm_start")
            self.assertEqual(resumed_summary["epistemic_head_status"], "frozen_warm_start")
            self.assertEqual(resumed_summary["epistemic_head_mode"], "frozen_warm_start")
            self.assertTrue(torch.equal(resumed_best["model"]["tower_b.epistemic_log_std.weight"], expected_epi_w))
            self.assertTrue(torch.equal(resumed_best["model"]["tower_b.epistemic_log_std.bias"], expected_epi_b))
            self.assertIsNotNone(resumed_summary.get("warm_start"))

    def test_evaluate_utility_metrics_uses_true_d10_85s_limit_time(self):
        from torch.utils.data import DataLoader
        from train_round3_colab import Round3Dataset, evaluate_utility_metrics

        tw_cat = self._make_tw_d7_d10_catalog()
        uids = tw_cat.sorted_unit_ids()
        cfg = CriticConfig.from_dict({
            "d_model": 32, "n_heads": 4, "d_team": 32, "n_team_heads": 4,
            "n_context_layers": 1, "n_team_layers": 1, "n_relic_queries": 4,
            "max_difficulties": 16, "roster_max_len": 16, "relic_max_len": 8,
            "use_cross_rerank": True, "use_state_value_head": True,
            "use_relic_static_feats": True, "use_v3_heads": True,
        }, tw_cat)

        class ConstantModel(torch.nn.Module):
            def forward(self, batch):
                n = batch["quest_idx"].shape[0]
                return {
                    "outcome_logits": torch.tensor([[3.0, -2.0, -2.0]] * n),
                    "win_rem_time": torch.full((n, 1), 0.70),
                }

        def make_rec(sid: str, qid: int, diff: int, bucket: str):
            q = tw_cat.quests[qid]
            return {
                "sample": BattleSample(
                    sample_id=sid, round_id="tw_base_t1", source="sim", db_version=tw_cat.db_version,
                    quest_id=qid, canonical_wave_sig=q.canonical_wave_sig, bucket=bucket,
                    area=q.area, difficulty=diff, guild_id=0, team_unit_ids=uids[:5],
                    owned_unit_ids=uids, owned_unit_count=len(uids),
                    owned_role_counts=[1] * 8, owned_talent_counts=[2] * 5,
                    relic_ids=[], mark_stacks=[0] * 5, alpha_rupee=1000,
                    outcome_counts=[3, 0, 0], mean_damage_ratio=1.0, mean_win_rem_time=0.60,
                    context_id=f"c_{sid}",
                ),
                "n_runs": 3,
            }

        # Error in ratio = |0.70 - 0.60| = 0.10 -> 8.50s on D10 (85s), 9.00s on D9 (90s), 8.75s on mixed!
        d10_loader = DataLoader(
            Round3Dataset(tw_cat, [make_rec("d10", 770534101, 10, "boss_5f_d5")], cfg, training=False),
            batch_size=2, collate_fn=collate_battle_batch,
        )
        m_d10 = evaluate_utility_metrics(ConstantModel(), d10_loader, torch.device("cpu"), catalog=tw_cat)
        self.assertAlmostEqual(m_d10["win_time_mae_sec"], 8.5, places=4)

        mixed_loader = DataLoader(
            Round3Dataset(tw_cat, [
                make_rec("d10", 770534101, 10, "boss_5f_d5"),
                make_rec("d9", 770113704, 9, "normal"),
            ], cfg, training=False),
            batch_size=2, collate_fn=collate_battle_batch,
        )
        m_mix = evaluate_utility_metrics(ConstantModel(), mixed_loader, torch.device("cpu"), catalog=tw_cat)
        self.assertAlmostEqual(m_mix["win_time_mae_sec"], 8.75, places=4)

    def test_deterministic_tw_load_order_manifest_validation_and_missing_difficulty(self):
        import gzip

        tw_cat = self._make_tw_d7_d10_catalog()
        uids = tw_cat.sorted_unit_ids()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            d1 = root / "stage_a"
            d2 = root / "stage_b"
            d1.mkdir()
            d2.mkdir()

            def write_tw_stage(stage_dir: Path, stage_name: str, rows: list[dict], *, sim_mode: str = "set", db_ver: str = "tw_620030"):
                shard = stage_dir / f"{stage_name}_shard_0000.jsonl.gz"
                with gzip.open(shard, "wt", encoding="utf-8") as fh:
                    for r in rows:
                        fh.write(json.dumps(r) + "\n")
                (stage_dir / f"{stage_name}.manifest.json").write_text(json.dumps({
                    "stage": stage_name,
                    "db_version": db_ver,
                    "catalog_sha256": tw_cat.catalog_sha256,
                    "sim_mode": sim_mode,
                    "shards": {shard.name: {"sha256": sha256_file(shard), "rows": len(rows)}},
                }), encoding="utf-8")

            row_base = {
                "sample_id": "tw_b_0", "round_id": "tw_base_t1", "stage": "tw_base_t1", "source": "sim",
                "db_version": "tw_620030", "quest_id": 770113702, "canonical_wave_sig": "tw_sig_d7",
                "bucket": "normal", "area": 1, "difficulty": 7, "guild_id": 0,
                "team_unit_ids": uids[:5], "owned_unit_ids": uids, "owned_unit_count": len(uids),
                "owned_role_counts": [1] * 8, "owned_talent_counts": [2] * 5,
                "relic_ids": [], "mark_stacks": [0] * 5, "alpha_rupee": 1200,
                "outcome_counts": [3, 0, 0], "mean_damage_ratio": 1.0, "mean_win_rem_time": 0.7,
                "split": "", "plan_index": 2, "team_index": 0,
            }
            row_sealed = {
                **row_base, "sample_id": "tw_s_0", "round_id": "tw_sealed", "stage": "tw_sealed",
                "quest_id": 770534101, "bucket": "boss_5f_d5", "area": 5, "difficulty": 10,
                "alpha_rupee": 9000, "split": "sealed", "plan_index": 0, "team_index": 0,
            }
            write_tw_stage(d1, "tw_base_t1", [row_base])
            write_tw_stage(d2, "tw_sealed", [row_sealed])

            r_ab, fp_ab = load_round3_records([d1, d2])
            r_ba, fp_ba = load_round3_records([d2, d1])
            self.assertEqual(fp_ab, fp_ba)
            self.assertEqual([r["sample"].sample_id for r in r_ab], [r["sample"].sample_id for r in r_ba])
            splits_ab, sd_ab = split_by_parent_state(r_ab)
            _, sd_ba = split_by_parent_state(r_ba)
            self.assertEqual(sd_ab, sd_ba)
            self.assertEqual(len(splits_ab["sealed"]), 1)
            self.assertEqual(len(splits_ab["train"]), 1)

            # Reject mismatched sim_mode across stage manifests.
            d_bad = root / "stage_bad"
            d_bad.mkdir()
            write_tw_stage(d_bad, "tw_new_units_t1", [{**row_base, "sample_id": "tw_nu_0"}], sim_mode="auto")
            with self.assertRaisesRegex(ValueError, "Manifest sim_mode mismatch"):
                load_round3_records([d1, d_bad])

            # Reject TW row missing explicit difficulty (must NOT silently default to 5).
            bad_jsonl = root / "missing_diff.jsonl"
            row_no_diff = {k: v for k, v in row_base.items() if k != "difficulty"}
            bad_jsonl.write_text(json.dumps(row_no_diff) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "missing a valid positive 'difficulty'"):
                load_round3_records([bad_jsonl])

    @unittest.skipUnless(find_spec("onnx") and find_spec("onnxruntime"),
                         "TW eval/export gate test requires ONNX and ONNX Runtime")
    def test_tw_4x6_eval_bcal_gate_and_atomic_export_with_bundle_id(self):
        import gzip
        from train_round3_colab import evaluate_bcal_gate, make_identity_bucket_calibration

        # Direct unit check of evaluate_bcal_gate (global + >= 3/4 active difficulties).
        pass_gate = evaluate_bcal_gate(
            0.20, 0.18,
            {"7": 0.10, "8": 0.15, "9": 0.25, "10": 0.30},
            {"7": 0.09, "8": 0.14, "9": 0.24, "10": 0.31},  # 3/4 improved
        )
        self.assertTrue(pass_gate["passed"])
        self.assertEqual(pass_gate["action"], "keep_bcal")

        fail_diff_gate = evaluate_bcal_gate(
            0.20, 0.19,
            {"7": 0.10, "8": 0.15, "9": 0.25, "10": 0.30},
            {"7": 0.09, "8": 0.14, "9": 0.26, "10": 0.31},  # only 2/4 improved
        )
        self.assertFalse(fail_diff_gate["passed"])
        self.assertEqual(fail_diff_gate["action"], "identity_bcal")

        fail_global_gate = evaluate_bcal_gate(
            0.20, 0.21,
            {"7": 0.10, "8": 0.15, "9": 0.25, "10": 0.30},
            {"7": 0.09, "8": 0.14, "9": 0.24, "10": 0.39},  # 3/4 improved but global regressed
        )
        self.assertFalse(fail_global_gate["passed"])

        ident = make_identity_bucket_calibration({"global": {"temperature": 1.2, "bias": -0.3}, "buckets": {"normal": {"temperature": 1.1, "bias": -0.2, "count": 42}}})
        self.assertEqual(ident["global"], {"temperature": 1.0, "bias": 0.0})
        self.assertEqual(ident["buckets"]["normal"], {"temperature": 1.0, "bias": 0.0, "count": 42})

        tw_cat = self._make_tw_d7_d10_catalog()
        uids = tw_cat.sorted_unit_ids()
        diff_specs = (
            (7, 770113702, "normal"),
            (8, 770113703, "normal"),
            (9, 770113704, "normal"),
            (10, 770534101, "boss_5f_d5"),
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cat_path = tw_cat.save(root / "tw_cat.json")
            stage_tr = root / "tw_base_t1"
            stage_se = root / "tw_sealed"
            stage_tr.mkdir()
            stage_se.mkdir()

            def mk_rows(stage_name: str, split: str, gold_base: int) -> list[dict]:
                out = []
                for idx, (d, qid, b) in enumerate(diff_specs):
                    q = tw_cat.quests[qid]
                    for t_i in range(2):
                        out.append({
                            "sample_id": f"{stage_name}_{split}_{d}_{t_i}",
                            "round_id": stage_name, "stage": stage_name, "source": "sim",
                            "db_version": tw_cat.db_version, "quest_id": qid,
                            "canonical_wave_sig": q.canonical_wave_sig, "bucket": b,
                            "area": q.area, "difficulty": d, "guild_id": 0,
                            "team_unit_ids": uids[t_i : t_i + 5], "owned_unit_ids": uids,
                            "owned_unit_count": len(uids), "owned_role_counts": [1] * 8,
                            "owned_talent_counts": [2] * 5, "relic_ids": [11001],
                            "mark_stacks": [1, 0, 0, 0, 0], "alpha_rupee": gold_base + idx * 10,
                            "outcome_counts": [3, 0, 0] if t_i == 0 else [0, 1, 2],
                            "mean_damage_ratio": 1.0 if t_i == 0 else 0.4,
                            "mean_win_rem_time": 0.65 if t_i == 0 else None,
                            "context_id": f"ctx_{stage_name}_{split}_{d}",
                            "split": split, "plan_index": idx, "team_index": t_i,
                        })
                return out

            tr_rows = mk_rows("tw_base_t1", "train", 1000) + mk_rows("tw_base_t1", "val_select", 2000) + mk_rows("tw_base_t1", "val_calib", 3000)
            se_rows = mk_rows("tw_sealed", "sealed", 9000)
            for sdir, sname, rlist in ((stage_tr, "tw_base_t1", tr_rows), (stage_se, "tw_sealed", se_rows)):
                sh = sdir / f"{sname}_shard_0000.jsonl.gz"
                with gzip.open(sh, "wt", encoding="utf-8") as fh:
                    for r in rlist:
                        fh.write(json.dumps(r) + "\n")
                (sdir / f"{sname}.manifest.json").write_text(json.dumps({
                    "stage": sname, "db_version": tw_cat.db_version, "catalog_sha256": tw_cat.catalog_sha256,
                    "sim_mode": "set", "shards": {sh.name: {"sha256": sha256_file(sh), "rows": len(rlist)}},
                }), encoding="utf-8")

            run_dir = root / "run_tw"
            round3_main([
                "train", "--preset", "tw_a96_b128", "--catalog", str(cat_path),
                "--samples", str(stage_tr), str(stage_se), "--out-dir", str(run_dir),
                "--device", "cpu", "--amp-dtype", "none", "--num-workers", "0",
                "--epochs", "1", "--batch-size", "4", "--max-steps", "1", "--bcal-gate",
            ])
            eval_path = root / "tw_sealed_eval.json"
            round3_main([
                "eval", "--catalog", str(cat_path), "--checkpoint", str(run_dir / "best.pt"),
                "--samples", str(stage_tr), str(stage_se), "--out", str(eval_path),
                "--device", "cpu", "--amp-dtype", "none", "--num-workers", "0", "--batch-size", "4",
                "--bcal-gate",
            ])
            report = json.loads(eval_path.read_text(encoding="utf-8"))
            self.assertEqual(set(report["by_difficulty"]["raw"]), {"7", "8", "9", "10"})
            self.assertEqual(set(report["by_difficulty"]["temp"]), {"7", "8", "9", "10"})
            self.assertEqual(set(report["by_difficulty"]["bcal"]), {"7", "8", "9", "10"})
            for d_key in ("7", "8", "9", "10"):
                entry = report["by_difficulty"]["temp"][d_key]
                for field in ("nll", "auroc", "brier_win", "ece_15", "accuracy_3class", "context_top1_win_regret", "gold_masked_delta_nll"):
                    self.assertIn(field, entry)
                self.assertIn("boss_5f_d5", report["by_difficulty_bucket"]["temp"][d_key])
            self.assertIn("bcal_gate", report)
            self.assertIn("recommended_bucket_calibration", report)

            # Reject TW bundle_id containing standalone 'cn' token.
            with self.assertRaisesRegex(ValueError, "standalone 'cn'"):
                round3_main([
                    "export", "--catalog", str(cat_path), "--checkpoint", str(run_dir / "best.pt"),
                    "--out-dir", str(root / "bad_cn_bundle"), "--bundle-id", "tw_from_cn_a96",
                ])

            # Atomic --max-onnx-bytes gate: failing leaves NO partial directory behind.
            tiny_out = root / "blocked_export"
            with self.assertRaisesRegex(ValueError, "exceed gate"):
                round3_main([
                    "export", "--catalog", str(cat_path), "--checkpoint", str(run_dir / "best.pt"),
                    "--out-dir", str(tiny_out), "--bundle-id", "tw_set_v3_a96_b128_s43",
                    "--max-onnx-bytes", "100",
                ])
            self.assertFalse(tiny_out.exists())

            # Successful export with --bundle-id and --bcal-gate.
            good_out = root / "good_export"
            round3_main([
                "export", "--catalog", str(cat_path), "--checkpoint", str(run_dir / "best.pt"),
                "--out-dir", str(good_out), "--bundle-id", "tw_set_v3_a96_b128_s43",
                "--max-onnx-bytes", "20000000", "--eval-report", str(eval_path), "--bcal-gate",
            ])
            manifest = json.loads((good_out / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["bundle_id"], "tw_set_v3_a96_b128_s43")
            self.assertEqual(manifest["db_version"], "tw_620030")
            sums = (good_out / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(sums), 6)
            for line in sums:
                h, fname = line.split()
                self.assertEqual(sha256_file(good_out / fname), h)

    @unittest.skipUnless(find_spec("onnx") and find_spec("onnxruntime") and find_spec("numpy"),
                         "TW A/B benchmark test requires ONNX, ONNX Runtime and NumPy")
    def test_tw_ab_benchmark_plan_parsing_v3_onnx_and_heuristic(self):
        import local_ab_benchmark as bench
        from labyrinth_nn.data.sample_schema import SingleRunResult
        from labyrinth_nn.export.export_onnx import export_onnx

        tw_cat = self._make_tw_d7_d10_catalog()
        uids = tw_cat.sorted_unit_ids()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cat_path = tw_cat.save(root / "tw_cat.json")
            profile_path = root / "sim_profile_tw_set.json"
            profile_path.write_text(json.dumps({
                "is_auto_mode": False, "is_set_mode": True, "is_seman_mode": False,
                "difficulty": 10, "use_all_enhance_nodes": True,
            }), encoding="utf-8")

            # Export two small ONNX v3 bundles (Plan A-like d=32/32 and Plan B-like d=24/32).
            bundle_a = root / "bundle_a"
            bundle_b = root / "bundle_b"
            for bdir, dm, dt in ((bundle_a, 32, 32), (bundle_b, 24, 32)):
                cfg = CriticConfig.from_dict({
                    "d_model": dm, "n_heads": 4, "d_team": dt, "n_team_heads": 4,
                    "n_context_layers": 1, "n_team_layers": 1, "n_relic_queries": 4,
                    "max_difficulties": 16, "roster_max_len": 16, "relic_max_len": 8,
                    "use_cross_rerank": True, "use_state_value_head": True,
                    "use_relic_static_feats": True, "use_v3_heads": True,
                }, tw_cat)
                export_onnx(TwoTowerBattleCritic(cfg).eval(), tw_cat, bdir)

            confirm_seeds = [60001, 60002, 60003, 60004, 60005]
            plan_path = root / "tw_eval_plan.json"
            plan_payload = {
                "db_version": tw_cat.db_version,
                "catalog_sha256": tw_cat.catalog_sha256,
                "ab_bench": {
                    "confirm_seeds": confirm_seeds,
                    "scenarios": [
                        {
                            "scenario_index": idx,
                            "context_id": f"tw_ab_d{d}", "quest_id": qid,
                            "wave_group_id": tw_cat.quests[qid].wave_group_id,
                            "canonical_wave_sig": tw_cat.quests[qid].canonical_wave_sig,
                            "difficulty": d,
                            "limit_time": tw_cat.quests[qid].limit_time,
                            "area": tw_cat.quests[qid].area, "bucket": tw_cat.quests[qid].bucket,
                            "guild_id": 0, "pool_regime": "normal" if idx % 2 == 0 else "tight",
                            "owned_unit_ids": uids[:10], "relic_ids": [11001, 11002],
                            "alpha_rupee": 2500 + d * 100, "revive_available": False,
                            "confirm_seeds": confirm_seeds,
                        }
                        for idx, (d, qid) in enumerate((
                            (7, 770113702), (8, 770113703), (9, 770113704), (10, 770534101)
                        ))
                    ],
                },
            }
            plan_path.write_text(json.dumps(plan_payload), encoding="utf-8")

            # Reject plan scenario missing difficulty or mismatched limit_time.
            bad_plan = root / "bad_plan.json"
            bad_ctx = {k: v for k, v in plan_payload["ab_bench"]["scenarios"][0].items() if k != "difficulty"}
            bad_plan.write_text(json.dumps({**plan_payload, "ab_bench": {"confirm_seeds": confirm_seeds, "scenarios": [bad_ctx]}}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "missing explicit 'difficulty'"):
                bench.load_tw_eval_plan(bad_plan, tw_cat)

            bad_lim_ctx = {**plan_payload["ab_bench"]["scenarios"][-1], "limit_time": 90}  # D10 is 85s!
            bad_plan.write_text(json.dumps({**plan_payload, "ab_bench": {"confirm_seeds": confirm_seeds, "scenarios": [bad_lim_ctx]}}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "limit_time mismatch"):
                bench.load_tw_eval_plan(bad_plan, tw_cat)

            seen_cfgs = []

            class MockSimClient:
                def __init__(self, url, catalog, profile):
                    self.url = url

                def simulate_batch_single_runs(self, configs, catalog=None):
                    seen_cfgs.extend(configs)
                    out = []
                    for cfg in configs:
                        lim = int(cfg.quest.limit_time)
                        out.append([
                            SingleRunResult(
                                seed=int(s), result=0, outcome_class=0, battle_frames=int(0.5 * lim * 60),
                                limit_time=lim, elapsed_sec=0.5 * lim, rem_time_ratio=0.5,
                                total_damage=cfg.quest.wave_total_hp, damage_ratio=1.0,
                            )
                            for s in cfg.run_seeds
                        ])
                    return out

            out_json = root / "tw_ab_out.json"
            with (
                patch.object(bench, "SimClient", MockSimClient),
                patch.object(bench.torch, "set_num_interop_threads"),
                patch("builtins.print"),
            ):
                bench.main([
                    "--tw-eval-plan", str(plan_path),
                    "--catalog", str(cat_path),
                    "--sim-profile", str(profile_path),
                    "--bundle", f"plan_a={bundle_a}",
                    "--bundle", f"plan_b={bundle_b}",
                    "--include-heuristic",
                    "--sim-url", "http://127.0.0.1:18080",
                    "--latency-warmup", "1",
                    "--latency-runs", "2",
                    "--out", str(out_json),
                ])

            report = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(report["confirmation_seeds"], confirm_seeds)
            self.assertEqual(set(report["summary"]["overall"]["policies"]), {"plan_a", "plan_b", "heuristic"})
            self.assertEqual(set(report["summary"]["by_difficulty"]), {"7", "8", "9", "10"})
            self.assertEqual(set(report["summary"]["by_bucket"]), {"normal", "boss_5f_d5"})
            self.assertEqual(set(report["onnx_latency"]), {"plan_a", "plan_b"})
            self.assertGreater(report["onnx_latency"]["plan_a"]["est_512_p95_ms"], 0.0)
            self.assertIn("plan_a", report["summary"]["overall"]["valuation"])
            self.assertIn("plan_b", report["summary"]["overall"]["valuation"])
            # True limit_time seconds: rem_time_ratio=0.5 -> 42.5s on D10 (85s) vs 45.0s on D7 (90s)!
            self.assertAlmostEqual(
                report["summary"]["by_difficulty"]["10"]["policies"]["plan_a"]["mean_win_rem_time_sec"], 42.5, places=4
            )
            self.assertAlmostEqual(
                report["summary"]["by_difficulty"]["7"]["policies"]["plan_a"]["mean_win_rem_time_sec"], 45.0, places=4
            )
            # Verify true difficulties (7..10) were sent to simulator.
            self.assertEqual({int(c.difficulty) for c in seen_cfgs}, {7, 8, 9, 10})
            self.assertEqual({int(c.quest.limit_time) for c in seen_cfgs if int(c.difficulty) == 10}, {85})


if __name__ == "__main__":
    unittest.main()
