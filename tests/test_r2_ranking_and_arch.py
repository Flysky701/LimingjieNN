from __future__ import annotations

from collections import Counter
from dataclasses import replace
from importlib.util import find_spec
import json
import math
from pathlib import Path
import pickle
import random
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

if find_spec("torch") is None:
    raise unittest.SkipTest("Round 2 architecture and loss tests require PyTorch")

import torch
from torch.nn import functional as F

from labyrinth_nn.data.dataset import BattleDataset, collate_battle_batch
from labyrinth_nn.data.sample_schema import SingleRunResult, read_samples_jsonl, write_samples_jsonl
from labyrinth_nn.models.critic import CriticConfig, SingleTeamPriorityRanker, TwoTowerBattleCritic, TwoTowerEnsemble
from labyrinth_nn.train.losses import (
    apply_bucket_calibration, compute_critic_loss, compute_pairwise_ranking_loss, fit_bucket_calibration,
)
from labyrinth_nn.train.metrics import EVAL_BUCKETS
from tests.test_critic_and_onnx import battle, tiny_catalog


class RoundTwoTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        scripts = str(Path(__file__).resolve().parents[1] / "scripts")
        cls.enterClassContext(patch.object(sys, "path", [scripts, *sys.path]))

    def setUp(self):
        torch.manual_seed(29)
        self.catalog = tiny_catalog()
        self.base = CriticConfig.from_dict({"d_model": 16, "dropout": 0.0}, self.catalog)
        self.config = replace(self.base, use_cross_rerank=True, use_state_value_head=True, n_relic_queries=4,
                              ranking_loss_weight=.35, state_value_loss_weight=.25)
        dataset = BattleDataset(self.catalog, [
            battle(context_id="one", quest_id=-1, relic_ids=[], team_unit_ids=[101, 102]),
            battle(context_id="one", outcome_counts=[0, 2, 1]),
            battle(context_id="two", outcome_counts=[1, 1, 1]),
        ])
        self.rows = [dataset[i] for i in range(len(dataset))]

    def test_weighted_pairs_direction_ties_and_empty_groups(self):
        logits = torch.zeros(6, 3, dtype=torch.float64, requires_grad=True)
        win = torch.tensor([.8, .2, .2, .95, .1, .1], dtype=logits.dtype)
        target = torch.stack([win, (1 - win) / 2, (1 - win) / 2], 1)
        loss = compute_pairwise_ranking_loss(logits, target, ["a", "a", "a", "", "", "solo"])
        self.assertAlmostEqual(loss.item(), .6 * math.log(2))
        loss.backward()
        self.assertLess(logits.grad[0, 0].item(), 0)
        self.assertGreater(logits.grad[1, 0].item(), 0)
        torch.testing.assert_close(logits.grad[1], logits.grad[2])
        self.assertEqual(logits.grad[3:].count_nonzero(), 0)
        logits.grad = None
        zero = compute_pairwise_ranking_loss(logits, target, ["", "tie", "tie", "solo", "", ""])
        zero.backward()
        self.assertEqual(zero.item(), 0)
        self.assertEqual(logits.grad.count_nonzero(), 0)
        uneven = torch.tensor([[0., 3., -1.], [.5, -1., 3.], [4., 0., 1.]])
        y = torch.tensor([[.8, .2, 0], [.6, .1, .3], [.55, .4, .05]])
        margin = uneven[:, 0] - uneven[:, 1:].logsumexp(-1)
        expected = (.2 * F.softplus((margin[1] - margin[0]) / .7)
                    + .25 * F.softplus((margin[2] - margin[0]) / .7)) / 2
        torch.testing.assert_close(compute_pairwise_ranking_loss(uneven, y, ["x"] * 3, temperature=.7), expected)

    def test_cached_cross_attention_state_value_and_gradients(self):
        batch = collate_battle_batch(self.rows)
        model = TwoTowerBattleCritic(self.config)
        pred = model(batch)
        roster, _, summary, extras = model.encode_context(batch)
        self.assertEqual(extras["env_tokens"].shape, (3, 37, 16))
        self.assertEqual(extras["env_mask"].shape, (3, 37))
        self.assertEqual(extras["env_mask"][0].sum().item(), 1)
        self.assertTrue(all(t.isfinite().all() for t in pred.values()))
        *direct, values = model.score_team(roster, summary, batch, **extras)
        for t, name in zip(direct, ("outcome_logits", "damage_mean_logit", "damage_log_std", "win_rem_time"), strict=True):
            torch.testing.assert_close(t, pred[name])
        torch.testing.assert_close(values["state_value"], pred["state_value"])
        torch.testing.assert_close(extras["state_value_logit"].sigmoid(), pred["state_value"])
        (pred["state_value"].sum() + pred["outcome_logits"].sum()).backward()
        for p in (model.tower_a.relic_queries, model.tower_b.team_reads_env.attention.key.weight,
                  model.state_value_head[0].weight):
            self.assertTrue(p.grad.isfinite().all())
            self.assertGreater(p.grad.abs().sum().item(), 0)
        # A genuinely zero-length relic axis must also work.
        blank = {**batch, "relic_ids": batch["relic_ids"][:, :0], "relic_mask": batch["relic_mask"][:, :0]}
        self.assertEqual(model(blank)["env_tokens"].shape, (3, 5, 16))
        self.assertTrue(model(blank)["outcome_probs"].isfinite().all())

        old = TwoTowerBattleCritic(self.base)
        self.assertEqual(len(old.encode_context(batch)), 3)
        indices = torch.tensor([2, 0, 2])
        selected = {k: v[indices] if isinstance(v, torch.Tensor) else [v[i] for i in indices] for k, v in batch.items()}
        for models in ([model], [old, model], [model, TwoTowerBattleCritic(self.config)]):
            ensemble = TwoTowerEnsemble(models)
            cache = ensemble.encode_context(batch)
            result = ensemble.score_teams(cache, selected, indices)
            torch.testing.assert_close(result["state_value"], cache["state_value"][indices])
            torch.testing.assert_close(result["outcome_probs"], ensemble(selected)["outcome_probs"])
            one = ensemble.encode_context(collate_battle_batch(self.rows[:1]))
            broadcast = ensemble.score_teams(one, selected)
            torch.testing.assert_close(broadcast["state_value"], one["state_value"].expand(3, 1))
        ranked = SingleTeamPriorityRanker(TwoTowerEnsemble([model]), self.catalog).recommend(
            battle(), top_k=1, max_candidates=8)
        self.assertTrue(0 <= ranked["state_value"] <= 1)
        self.assertEqual(len(ranked["ranked_teams"]), 1)

    def test_mixed_optional_fields_and_masked_losses(self):
        a, b, c = self.rows
        batch = collate_battle_batch([a, {**b, "state_value_target": .8, "has_damage_target": False},
                                      {**c, "has_outcome_target": False, "has_state_value_target": False}])
        self.assertEqual(batch["state_value_target"].dtype, torch.float32)
        self.assertEqual(batch["has_state_value_target"].tolist(), [False, True, False])
        self.assertEqual(batch["has_damage_target"].tolist(), [True, False, True])
        self.assertNotIn("has_damage_target", collate_battle_batch([a]))
        changed = {k: v.clone() if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
        changed["outcome_probs_target"][2] = float("nan")
        changed["mean_damage_ratio"][1] = float("nan")
        changed["state_value_target"][[0, 2]] = float("nan")
        for mode in ("legacy", "masked_nll", "huber_only"):
            cfg = replace(self.config, damage_loss_mode=mode)
            model = TwoTowerBattleCritic(cfg)
            pred = model(batch)
            loss, parts = compute_critic_loss(pred, batch, cfg)
            other, other_parts = compute_critic_loss(pred, changed, cfg)
            torch.testing.assert_close(loss, other)
            for k in parts:
                torch.testing.assert_close(parts[k], other_parts[k])
            # Unlabeled outcomes cannot create ranking pairs, including in a labeled context.
            no_labels = {**changed, "context_id": ["one"] * 3, **{k: torch.zeros(3, dtype=torch.bool) for k in
                         ("has_outcome_target", "has_damage_target", "has_win_target", "has_state_value_target")}}
            empty, components = compute_critic_loss(pred, no_labels, cfg)
            self.assertTrue(all(v.item() == 0 for v in components.values()))
            empty.backward()
            self.assertTrue(all(p.grad is None or p.grad.count_nonzero() == 0 for p in model.parameters()))
            self.assertGreater(parts["state_value_loss"].item(), 0)
            self.assertGreater(parts["ranking_loss"].item(), 0)

    def test_bucket_calibration_generalizes_and_preserves_conditional_loss_odds(self):
        def biased(n):
            x = torch.linspace(-2, 2, n, dtype=torch.float64).repeat(2)
            logits = torch.stack((x, torch.full_like(x, math.log(.7)), torch.full_like(x, math.log(.3))), 1)
            bias = torch.tensor([1.5, -1.2]).repeat_interleave(n)
            y = (x / 1.4 + bias).sigmoid()
            return logits, torch.stack((y, .7 * (1 - y), .3 * (1 - y)), 1), ["normal"] * n + ["robot_ex"] * n

        fit = fit_bucket_calibration(*biased(31))
        self.assertEqual(set(fit["buckets"]), set(EVAL_BUCKETS))
        self.assertEqual(fit["buckets"]["other_ex"]["count"], 0)
        logits, y, buckets = biased(28)
        p = logits.softmax(1)
        adjusted = apply_bucket_calibration(p, buckets, fit)
        before = F.binary_cross_entropy(p[:, 0], y[:, 0])
        after = F.binary_cross_entropy(adjusted[:, 0], y[:, 0])
        self.assertLess(after.item(), before.item() - .08)
        torch.testing.assert_close(adjusted.sum(1), torch.ones_like(y[:, 0]))
        torch.testing.assert_close(adjusted[:, 1] / adjusted[:, 2], p[:, 1] / p[:, 2])
        fallback = apply_bucket_calibration(p[:2], ["other_ex", "unknown"], fit)
        self.assertTrue(fallback.isfinite().all())

    def test_group_sampler_full_coverage_and_three_indivisible_visits(self):
        from local_train_r2_ab import ContextGroupedBatchSampler

        rows = [battle(context_id=str(i)) for i in range(11) for _ in range(8)]
        sampler = ContextGroupedBatchSampler(149, rows, 32)
        batches = list(sampler)
        self.assertEqual(len(batches), len(sampler))
        self.assertTrue(all(len(b) <= 32 and len(set(b)) == len(b) for b in batches))
        counts = Counter(i for b in batches for i in b)
        self.assertEqual([counts[i] for i in range(149)], [1] * 149)
        for start in range(149, 149 + len(rows), 8):
            group = set(range(start, start + 8))
            self.assertEqual(sum(group.issubset(b) for b in batches), 3)
            self.assertTrue(all(counts[i] == 3 for i in group))
        sampler.epoch += 1
        self.assertNotEqual(batches, list(sampler))

    def test_loader_cache_is_warm_and_r1_noise_survives_serialization(self):
        import local_train_r2_ab as train
        from labyrinth_nn.data import dataset

        frozen, contrast, targets = train.smoke_data(self.catalog)
        expected = sum(map(len, contrast.values())) + sum(len(v) for k, v in frozen.items() if k != "train")
        config = replace(self.base, batch_size=16, unit_id_dropout=.5)
        for workers in (0, 2):
            with self.subTest(workers=workers), patch.object(dataset, "featurize_sample",
                                                            wraps=dataset.featurize_sample) as features:
                loaders = train.make_loaders(config, self.catalog, frozen, contrast, targets, torch.device("cpu"), workers)
                self.assertEqual(features.call_count, expected)
                train_loader = loaders["train"]
                sampler = pickle.loads(pickle.dumps(train_loader.batch_sampler))
                self.assertEqual(list(sampler), list(train_loader.batch_sampler))
                self.assertIs(pickle.loads(pickle.dumps(train_loader.collate_fn)), collate_battle_batch)
                r1, r2 = pickle.loads(pickle.dumps(train_loader.dataset)).datasets
                for loader in loaders.values():
                    self.assertEqual(loader.num_workers, workers)
                    self.assertFalse(loader.persistent_workers or loader.pin_memory)
                    self.assertEqual(loader.prefetch_factor, 4 if workers else None)
                self.assertEqual(r2[0]["state_value_target"], 1.)
                for key in ("val_select", "val_calib", "test", "r2_val_calib"):
                    restored = pickle.loads(pickle.dumps(loaders[key].dataset))
                    self.assertEqual(restored[0], loaders[key].dataset[0])
                self.assertEqual(features.call_count, expected)
                r1.set_epoch(1)
                first = r1[0]
                r1.set_epoch(2)
                self.assertNotEqual(first["roster_unit_ids"], r1[0]["roster_unit_ids"])
                self.assertEqual(features.call_count, expected + 2)

    def test_best_weights_are_saved_on_improvement_and_reloaded_before_calibration(self):
        import local_train_r2_ab as train

        config = replace(self.base, batch_size=16, epochs=3)
        device = torch.device("cpu")
        loaders = train.make_loaders(config, self.catalog, *train.smoke_data(self.catalog), device, 0)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            best = out / "best.pt"

            def scores():
                yield .7
                self.assertEqual(torch.load(best, weights_only=True)["best_epoch"], 1)
                yield .5
                self.assertEqual(torch.load(best, weights_only=True)["best_epoch"], 2)
                yield .6

            def interrupt_calibration(model, loader, device):
                checkpoint = torch.load(best, weights_only=True)
                self.assertEqual(checkpoint["best_epoch"], 2)
                torch.testing.assert_close(model.state_dict(), checkpoint["model"])
                raise InterruptedError

            with (patch.object(train, "_selection_nll", side_effect=scores()),
                  patch.object(train, "fit_temperature", side_effect=interrupt_calibration),
                  self.assertRaises(InterruptedError)):
                train.train_version(train.VERSIONS[0], config, self.catalog, loaders, out, device, False, {})
            self.assertTrue(best.is_file())
            self.assertIsNone(train.try_resume_version(out, train.VERSIONS[0], config, self.catalog, {}))

    def test_epoch_resume_matches_uninterrupted_training_with_dropout(self):
        import local_train_r2_ab as train

        config = replace(self.config, batch_size=16, epochs=4, dropout=.2)
        device = torch.device("cpu")
        version = train.VERSIONS[1]
        score = train._selection_nll

        def run(out, scores, *, resume=False):
            sequence = iter(scores)
            loaders = train.make_loaders(config, self.catalog, *train.smoke_data(self.catalog), device, 0)

            def scheduled_score(*args):
                score(*args)
                result = next(sequence)
                if isinstance(result, InterruptedError):
                    raise result
                return result

            with patch.object(train, "_selection_nll", side_effect=scheduled_score):
                train.train_version(version, config, self.catalog, loaders, out, device, False, {}, resume=resume)

        with tempfile.TemporaryDirectory() as tmp:
            uninterrupted, resumed = Path(tmp) / "uninterrupted", Path(tmp) / "resumed"
            run(uninterrupted, [.5, .6, .55, .65])
            with self.assertRaises(InterruptedError):
                run(resumed, [.5, .6, InterruptedError()])

            checkpoint = torch.load(resumed / "last.pt", weights_only=True)
            self.assertEqual(checkpoint["epoch"], 2)
            self.assertEqual(checkpoint["best_epoch"], 1)
            self.assertTrue(any(not torch.equal(value, checkpoint["best_model"][key])
                                for key, value in checkpoint["model"].items()))
            self.assertEqual([row["epoch"] for row in checkpoint["history"]], [1, 2])
            self.assertIn("cuda_rng", checkpoint)

            run(resumed, [.55, .65], resume=True)
            expected = torch.load(uninterrupted / "last.pt", weights_only=True)
            actual = torch.load(resumed / "last.pt", weights_only=True)
            for key in ("model", "optimizer", "cpu_rng", "best_model"):
                torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0)
            for key in ("epoch", "best_epoch", "scheduler", "scaler", "history"):
                self.assertEqual(actual[key], expected[key])
            expected_best = torch.load(uninterrupted / "best.pt", weights_only=True)
            actual_best = torch.load(resumed / "best.pt", weights_only=True)
            torch.testing.assert_close(actual_best["model"], expected_best["model"], rtol=0, atol=0)
            self.assertEqual(actual_best["history"], expected_best["history"])

    def test_resume_after_early_stop_runs_calibration_only(self):
        import local_train_r2_ab as train

        config = replace(self.config, batch_size=16, epochs=4)
        device = torch.device("cpu")
        version = train.VERSIONS[1]
        provenance = {"training_options": {"patience": 1}}
        loaders = train.make_loaders(config, self.catalog, *train.smoke_data(self.catalog), device, 0)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            with (patch.object(train, "_selection_nll", side_effect=[.5, .6]),
                  patch.object(train, "fit_temperature", side_effect=InterruptedError),
                  self.assertRaises(InterruptedError)):
                train.train_version(version, config, self.catalog, loaders, out, device, False, provenance, patience=1)

            checkpoint = torch.load(out / "last.pt", weights_only=True)
            self.assertEqual((checkpoint["epoch"], checkpoint["best_epoch"]), (2, 1))
            self.assertFalse((out / "calibration.json").exists())
            with (patch.object(train, "compute_critic_loss", side_effect=AssertionError("reran training")),
                  patch.object(train, "_selection_nll", side_effect=AssertionError("reran selection"))):
                train.train_version(version, config, self.catalog, loaders, out, device, False, provenance,
                                    patience=1, resume=True)

            self.assertIsNotNone(train.try_resume_version(out, version, config, self.catalog, provenance))
            best = torch.load(out / "best.pt", weights_only=True)
            self.assertEqual(best["best_epoch"], 1)
            self.assertEqual(best["history"], checkpoint["history"])

    def test_resume_reuses_complete_versions_and_retrains_only_invalid_one(self):
        import local_train_r2_ab as train

        baseline = SimpleNamespace(predict=TwoTowerBattleCritic(self.base).eval())
        with (tempfile.TemporaryDirectory() as tmp,
              patch.object(train.FeatureCatalog, "load", return_value=self.catalog),
              patch.object(train.CriticConfig, "from_json", return_value=self.base),
              patch.object(train, "BaselineOnnx", return_value=baseline)):
            out = Path(tmp)
            device = torch.device("cpu")
            train.run(out, device, False, smoke=True)
            summary = out / "offline_eval_summary.json"
            original = json.loads(summary.read_text(encoding="utf-8"))
            summary.unlink()
            with patch.object(train, "train_version", side_effect=AssertionError("retrained a complete version")):
                train.run(out, device, False, smoke=True, resume=True)
            self.assertEqual(json.loads(summary.read_text(encoding="utf-8")), original)

            a, b = train.VERSIONS
            (out / b / "calibration.json").write_text("{}", encoding="utf-8")
            with patch.object(train, "train_version", wraps=train.train_version) as retrain:
                train.run(out, device, False, smoke=True, resume=True)
            self.assertEqual([call.args[0] for call in retrain.call_args_list], [b])
            self.assertEqual(json.loads(summary.read_text(encoding="utf-8"))[a], original[a])

    @unittest.skipUnless(find_spec("onnxruntime") and find_spec("numpy"), "benchmark requires ONNX Runtime and NumPy")
    def test_benchmark_calibrated_search_confirmation_and_archived_teacher(self):
        import local_ab_benchmark as bench
        from local_diag_recall_vs_scoring import RoleProfile

        class FixtureClient:
            def __init__(self):
                self.requests = []

            def simulate_batch_single_runs(self, configs, **kwargs):
                self.requests.extend(configs)
                return [[SimpleNamespace(seed=seed, outcome_class=(sum(c.team_unit_ids) + seed) % 3,
                                         damage_ratio=.7, rem_time_ratio=.4) for seed in c.run_seeds] for c in configs]

        sample = battle(context_id="bench", owned_unit_ids=list(range(101, 109)), owned_unit_count=8)
        profiles = {u: RoleProfile(u, 40., "", "PHYSICAL", "", unit.search_area_width, False, False)
                    for u, unit in self.catalog.units.items()}
        adjustment = {"global": {"temperature": .85, "bias": .5}, "buckets": {}}
        with patch.object(bench, "load_version", side_effect=[
            (TwoTowerBattleCritic(cfg), adjustment) for cfg in (self.base, self.base, self.config)
        ]):
            scorers = [bench.TorchScorer(None, self.catalog) for _ in range(3)]
        cache = scorers[2].encode_context(sample)
        raw = scorers[2].ensemble(collate_battle_batch([BattleDataset(self.catalog, [sample])[0]]))
        expected = apply_bucket_calibration(raw["outcome_probs"], [sample.bucket], adjustment)
        team, = scorers[2].score_teams(cache, [sample.team_unit_ids])
        self.assertAlmostEqual(team["p_win"], expected[0, 0].item(), places=6)
        client = FixtureClient()
        record = bench.compare_context(sample, None, scorers, self.catalog, profiles, client, random.Random(7))
        self.assertEqual({c.run_seeds for c in client.requests},
                         {(10001, 10002), tuple(range(20001, 20007)), bench.CONFIRM})
        choices = record["policies"]
        archived = {"old_top1": choices["baseline"], "teacher_top1": choices["teacher"],
                    "part_b_48": choices[bench.PART_B]}
        client.requests.clear()
        replay = bench.compare_context(sample, archived, scorers, self.catalog, profiles, client, random.Random(7))
        self.assertEqual(replay["policies"]["teacher"]["source"], "archived_21")
        self.assertTrue(all(c.run_seeds == bench.CONFIRM for c in client.requests))
        expected_sigs = {choices[v]["sig"] for v in bench.VERSIONS}
        self.assertEqual({bench._team_sig(c.team_unit_ids) for c in client.requests}, expected_sigs)
        self.assertEqual(bench.summarize([record, replay])["contexts"], 2)

    @unittest.skipUnless(find_spec("onnxruntime"), "collector diagnostic helpers require ONNX Runtime")
    def test_collector_checkpoint_exclusions_seed_offset_and_resume(self):
        import local_collect_contrast_data as collect
        from labyrinth_nn.catalog.schema import GuildEntry
        from local_diag_recall_vs_scoring import RoleProfile

        self.catalog.guilds[1] = GuildEntry(1, "guild", 101, 501)
        profiles = {u: RoleProfile(u, 40., "", "PHYSICAL", "", v.search_area_width, False, False)
                    for u, v in self.catalog.units.items()}
        bucket = "boss_5f_d5"
        draw = collect.build_r2_contexts(self.catalog, profiles, self.catalog.sorted_unit_ids(), {bucket: 3}, 29)
        hashes = [collect.semantic_context_sha256(s) for s in draw]

        def simulate(client, catalog, configs, **kwargs):
            return [[SingleRunResult(seed, 0, 0, 60, 90, 1., .9, 100, 1.) for seed in cfg.run_seeds]
                    for cfg in configs], 0

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            old, recall, ab = root / "old.jsonl", root / "recall.json", root / "ab.json"
            write_samples_jsonl(old, [replace(draw[0], context_id="other-id")])
            recall.write_text(json.dumps({"records": [{"semantic_context_sha256": hashes[1]}]}))
            ab.write_text(json.dumps({"records": {"suite1": [{"context": draw[2].to_dict()}], "suite2": []}}))
            self.assertEqual(collect.load_excluded_contexts([old, recall, ab], self.catalog, profiles), set(hashes))
            model = TwoTowerBattleCritic(self.config)
            checkpoint = root / "policy.pt"
            torch.save(dict(model=model.state_dict(), config=self.config.to_dict(),
                            catalog_sha256=self.catalog.catalog_sha256), checkpoint)
            out, values = root / "new.jsonl", root / "values.json"
            argv = ["collect", "--policy-checkpoint", str(checkpoint), "--device", "cpu", "--seed", "29",
                    "--context-prefix", "r2b", "--quotas", f"{bucket}=3", "--seed-offset", "100",
                    "--exclude-context-files", ",".join(map(str, (old, recall, ab))),
                    "--out", str(out), "--state-values-out", str(values)]
            with (patch.object(collect.FeatureCatalog, "load", return_value=self.catalog),
                  patch.object(collect, "load_role_profiles", return_value=profiles),
                  patch.object(collect, "OnnxCriticScorer", side_effect=AssertionError("unexpected ONNX policy")),
                  patch.object(collect, "warmup_assets", return_value={}),
                  patch.object(collect, "simulate_with_retry", side_effect=simulate),
                  patch.object(collect, "run_onnx_search", wraps=collect.run_onnx_search) as search,
                  patch.object(sys, "argv", argv)):
                collect.main()
                initial = out.read_bytes()
                rows = read_samples_jsonl(out)
                self.assertEqual(search.call_count, 3)
                self.assertTrue(all(c.kwargs == dict(max_candidates=384, beam_size=8, search_rounds=2)
                                    for c in search.call_args_list))
                self.assertEqual({r.round_id for r in rows}, {"r2b_local_contrast"})
                self.assertEqual(Counter(r.context_id for r in rows), {f"r2b_{bucket}_{i:04d}": 8 for i in range(3)})
                generated = {collect.semantic_context_sha256(r) for r in rows}
                self.assertEqual(len(generated), 3)
                self.assertTrue(generated.isdisjoint(hashes))
                self.assertEqual({run.seed for r in rows for run in r.runs}, set(range(41101, 41107)))
                labels = json.loads(values.read_bytes())
                # Interrupt the final context mid-append and lose the sidecar; resume exactly that group.
                out.write_bytes(b"".join(initial.splitlines(keepends=True)[:19]) + b'{"sample')
                values.unlink()
                argv.append("--resume")
                collect.main()
                self.assertEqual(search.call_count, 4)
                self.assertEqual(out.read_bytes(), initial)
                self.assertEqual(json.loads(values.read_bytes()), labels)
                with self.assertRaisesRegex(ValueError, "resume context, policy or simulator seeds"):
                    collect.resume_values(out, [rows[i] for i in (0, 8, 16)], tuple(range(41101, 41107)), "changed")

    def test_extra_split_balanced_selection_and_explicit_seed_layout(self):
        import local_train_r2_ab as train
        from labyrinth_nn.data.dataset import split_samples

        frozen, contrast, _ = train.smoke_data(self.catalog)
        extra = [replace(s, context_id=f"extra-{i}", sample_id=f"extra-{i}-{j}", alpha_rupee=900 + i)
                 for i in range(20) for j, s in enumerate(contrast["train"])]
        baseline = SimpleNamespace(predict=TwoTowerBattleCritic(self.base).eval())
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            jsonl, values = root / "extra.jsonl", root / "values.json"
            write_samples_jsonl(jsonl, extra)
            values.write_text(json.dumps({s.context_id: {"max_win_rate": 1.} for s in extra}))
            for original in (frozen["test"][0], contrast["val_select"][0]):
                with self.assertRaisesRegex(ValueError, "overlapping"):
                    train.read_contrast(jsonl, values, self.catalog,
                                        [{"existing": [replace(original, alpha_rupee=900)]}], ratio=.05, seed=143)

            parts = split_samples(extra, val_ratio=.05, test_ratio=.05, seed=train.SEED + 100, group_by="context")
            def check_loaders(config, catalog, frozen_rows, merged, targets, *args, **kwargs):
                for (name, old), new in zip(contrast.items(), parts, strict=True):
                    self.assertEqual(merged[name], old + new)
                self.assertEqual(set(targets), {r.context_id for rows in merged.values() for r in rows})
                loaders = make_loaders(config, catalog, frozen_rows, merged, targets, *args, **kwargs)
                self.assertEqual(loaders["train"].batch_sampler.upsample, 2)
                return loaders

            make_loaders = train.make_loaders
            version = train.VERSIONS[1]
            out = root / "runs"
            argv = ["train", "--device", "cpu", "--no-amp", "--models", version, "--seeds", "43,44", "--epochs", "1",
                    "--patience", "2", "--upsample", "2", "--balanced-select", "--ranking-weight", ".4",
                    "--state-value-weight", ".3", "--num-workers", "0", "--out-dir", str(out),
                    "--extra-contrast-jsonl", str(jsonl), "--extra-state-values", str(values)]
            with (patch.object(train.FeatureCatalog, "load", return_value=self.catalog),
                  patch.object(train.CriticConfig, "from_json", return_value=replace(self.base, batch_size=256)),
                  patch.object(train, "load_frozen", return_value=(frozen, {})),
                  patch.object(train, "load_contrast", side_effect=lambda *a: train.smoke_data(self.catalog)[1:]),
                  patch.object(train, "make_loaders", side_effect=check_loaders),
                  patch.object(train, "BaselineOnnx", return_value=baseline),
                  patch.object(sys, "argv", argv)):
                train.main()
            summary = json.loads((out / "offline_eval_summary.json").read_bytes())
            self.assertEqual(summary["split"]["extra_contrast"]["contexts"], dict(train=18, val_select=1, val_calib=1))
            self.assertFalse((out / version).exists())
            for seed in (43, 44):
                key = f"{version}_s{seed}"
                self.assertIn(key, summary)
                state = torch.load(out / key / "best.pt", weights_only=True)
                self.assertEqual(state["seed"], seed)
                self.assertEqual(state["config"]["ranking_loss_weight"], .4)
                self.assertEqual(state["config"]["state_value_loss_weight"], .3)
                epoch, = state["history"]
                self.assertAlmostEqual(epoch["val_select_nll"], .5 * (epoch["s4_val_select_nll"] + epoch["r2_val_select_nll"]))
                self.assertNotEqual(epoch["s4_val_select_nll"], epoch["r2_val_select_nll"])

    @unittest.skipUnless(find_spec("onnxruntime"), "benchmark diagnostic helpers require ONNX Runtime")
    def test_archive_reuse_and_ensemble_confirm_only_new_models(self):
        import local_ab_benchmark as bench

        sample = battle(context_id="archived")
        sig = bench._team_sig(sample.team_unit_ids)
        template = {"context": sample.to_dict(), "state_value": .6, "achievable_win_rate": 1.,
                    "latency_ms": {bench.PART_B: 4., "state_value": 2.},
                    "policies": {k: {"sig": sig, "actual_21": 1., "pred_p_win": .8}
                                 for k in (*bench.POLICIES, bench.PART_B)}}
        records = {name: [{**template, "context": replace(sample, alpha_rupee=128 * suite + i,
                                                          context_id=f"{name}-{i}").to_dict()} for i in range(128)]
                   for suite, name in enumerate(("suite1", "suite2"))}
        archive = {"records": records, "confirmation_seeds": bench.CONFIRM, "cpu_threads": 1}
        with self.assertRaisesRegex(ValueError, "confirmation seeds"):
            bench.archived_suites({**archive, "confirmation_seeds": [1]}, self.catalog)
        suites = bench.archived_suites(archive, self.catalog)
        first, record = suites["suite2"][0]
        self.assertEqual(first.to_dict(), records["suite2"][0]["context"])
        self.assertEqual(record["policies"]["r2a_b"], {**template["policies"][bench.VERSIONS[1]], "source": "archived_21"})
        paths, groups = bench.parse_models("r2a_b=old,s43=first,s44=second", "ens=s43,s44")
        self.assertEqual(groups, {"ens": ["s43", "s44"]})
        members = [TwoTowerBattleCritic(self.config).eval() for _ in groups["ens"]]
        with torch.no_grad():
            members[1].log_temperature.fill_(math.log(2.))
        with patch.object(bench, "load_version", side_effect=[(m, None) for m in members] * 2):
            scorers = {n: bench.TorchScorer(paths[n], self.catalog) for n in groups["ens"]}
            ensemble = bench.TorchScorer([paths[n] for n in groups["ens"]], self.catalog)
        values, probs = [], []
        for scorer in scorers.values():
            cache = scorer.encode_context(first)
            values.append(cache["encoded"]["state_value"].item())
            probs.append(scorer.score_teams(cache, [first.team_unit_ids])[0]["p_win"])
        cache = ensemble.encode_context(first)
        self.assertAlmostEqual(cache["encoded"]["state_value"].item(), sum(values) / 2, places=6)
        self.assertAlmostEqual(ensemble.score_teams(cache, [first.team_unit_ids])[0]["p_win"], sum(probs) / 2, places=6)
        scorers["ens"] = ensemble

        def confirm(client, catalog, sample, teams, seeds):
            self.assertEqual(seeds, tuple(range(30001, 30022)))
            self.assertEqual(len(teams), 3)
            return {bench._team_sig(t): {"runs": 21, "win_rate": 1.} for t in teams}

        with (patch.object(bench, "simulate", side_effect=confirm) as simulate,
              patch.object(bench, "run_onnx_search", wraps=bench.run_onnx_search) as search):
            bench.evaluate_new_policies(first, record, scorers, self.catalog, None)
        simulate.assert_called_once()
        self.assertEqual([c.args[0] for c in search.call_args_list], list(scorers.values()))
        self.assertTrue(all(c.kwargs["max_candidates"] == 384 for c in search.call_args_list))
        report = bench.summarize([record], (*bench.ARCHIVE_POLICIES, *scorers))
        self.assertEqual(set(report["valuation"]), {bench.PART_B, "r2a_b", *scorers})
        self.assertEqual(report["valuation"]["r2a_b"]["cpu_ms_per_context"], 2.)
        self.assertAlmostEqual(report["valuation"][bench.PART_B]["mae"], .2)

        # Exercise the archive CLI boundary with an explicitly supplied legacy alias.
        # Replaying existing policies needs neither ONNX sessions nor a simulator request.
        with tempfile.TemporaryDirectory() as tmp:
            path, out = Path(tmp) / "archive.json", Path(tmp) / "out.json"
            path.write_text(json.dumps({**archive, "suite1_seed": 10, "suite2_seed": 20}))
            argv = ["bench", "--archive-ab", str(path), "--out", str(out), "--r2b-checkpoints", "r2a_b=unused.pt"]
            with (patch.object(sys, "argv", argv), patch.object(bench.FeatureCatalog, "load", return_value=self.catalog),
                  patch.object(bench.torch, "set_num_interop_threads"), patch("builtins.print"),
                  patch.object(bench, "load_version", side_effect=AssertionError("loaded archived checkpoint")),
                  patch.object(bench, "SingleThreadOnnx", side_effect=AssertionError("loaded archived baseline")),
                  patch.object(bench, "simulate", side_effect=AssertionError("reconfirmed archived choice"))):
                bench.main()
            result = json.loads(out.read_bytes())
            self.assertEqual(result["summary"]["combined"]["contexts"], 256)
            self.assertEqual(set(result["summary"]["combined"]["policies"]), set(bench.ARCHIVE_POLICIES))
            self.assertTrue(all(s["normal"]["contexts"] == 128 for s in result["by_bucket"].values()))

    @unittest.skipUnless(find_spec("onnx") and find_spec("onnxruntime") and find_spec("numpy"),
                         "ONNX v2 export tests require ONNX, ONNX Runtime and NumPy")
    def test_onnx_v2_cross_rerank_state_value_export_and_parity(self):
        import numpy as np
        import onnxruntime as ort

        from labyrinth_nn.export.export_onnx import CASES, export_onnx

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            catalog_file = self.catalog.save(root / "catalog.json")
            model = TwoTowerBattleCritic(self.config).eval()
            with torch.no_grad():
                model.log_temperature.fill_(math.log(1.0646915435791016))
            calibration = {
                "global": {"temperature": 1.003, "bias": -0.038},
                "buckets": {name: {"temperature": 0.95, "bias": -0.02, "count": 10} for name in EVAL_BUCKETS},
                "shrinkage": 0.05,
            }
            ckpt = root / "v2.pt"
            torch.save({"model": model.state_dict(), "config": model.config.to_dict(),
                        "catalog_sha256": self.catalog.catalog_sha256,
                        "bucket_calibration": calibration}, ckpt)
            out_dir = root / "bundle_v2"
            manifest = export_onnx(ckpt, catalog_file, out_dir)
            self.assertEqual(manifest["format"], "limingjie_twotower_onnx_v2")
            self.assertEqual(manifest["dimensions"]["n_relic_queries"], 4)
            self.assertEqual(manifest["dimensions"]["env_slots"], 5 + self.config.relic_max_len)
            self.assertEqual(manifest["tower_a"]["output_names"],
                             ["roster_ctx", "unit_affinity", "context_summary", "env_tokens", "env_mask", "state_value"])
            self.assertEqual(manifest["tower_b"]["input_names"][-2:], ["env_tokens", "env_mask"])
            self.assertLess(manifest["validation"]["max_abs_diff"], 1e-4)
            self.assertAlmostEqual(manifest["tower_b"]["temperature"], 1.0646915435791016, places=6)
            self.assertEqual(manifest["tower_b"]["bucket_calibration"], calibration)

            golden = json.loads((out_dir / "golden_io.json").read_text(encoding="utf-8"))
            cases = {c["name"]: c for c in golden["cases"]}
            self.assertEqual(tuple(cases), CASES)
            empty_mask = np.asarray(cases["empty_relics"]["tower_a"]["outputs"]["env_mask"], dtype=np.bool_)
            self.assertEqual(empty_mask.shape, (1, 5 + self.config.relic_max_len))
            self.assertTrue(empty_mask[0, 0])

            options = ort.SessionOptions()
            options.intra_op_num_threads = 1
            options.inter_op_num_threads = 1
            sess_a = ort.InferenceSession(str(out_dir / "tower_a.onnx"), sess_options=options,
                                          providers=["CPUExecutionProvider"])
            sess_b = ort.InferenceSession(str(out_dir / "tower_b.onnx"), sess_options=options,
                                          providers=["CPUExecutionProvider"])
            for case in cases.values():
                a_feed = {n: np.asarray(case["tower_a"]["inputs"][n],
                                        dtype=np.bool_ if n.endswith("_mask") else (
                                            np.float32 if "feats" in n else np.int64))
                          for n in manifest["tower_a"]["input_names"]}
                ort_a = dict(zip(manifest["tower_a"]["output_names"],
                                 sess_a.run(manifest["tower_a"]["output_names"], a_feed)))
                b_feed = {}
                for n in manifest["tower_b"]["input_names"]:
                    if n in ort_a:
                        b_feed[n] = ort_a[n]
                    else:
                        b_feed[n] = np.asarray(case["tower_b"]["inputs"][n],
                                               dtype=np.bool_ if n.endswith("_mask") else (
                                                   np.float32 if n in ("team_pos_matrix", "team_synergy") else np.int64))
                ort_b = dict(zip(manifest["tower_b"]["output_names"],
                                 sess_b.run(manifest["tower_b"]["output_names"], b_feed)))
                for name in manifest["tower_b"]["output_names"]:
                    expected = np.asarray(case["tower_b"]["outputs"][name], dtype=np.float32)
                    self.assertLess(float(np.max(np.abs(ort_b[name] - expected))), 1e-4)
                state_val = float(ort_a["state_value"][0, 0])
                self.assertTrue(0.0 <= state_val <= 1.0)


if __name__ == "__main__":
    unittest.main()
