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


if __name__ == "__main__":
    unittest.main()
