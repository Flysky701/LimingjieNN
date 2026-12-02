"""Train and calibrate both Round 2 critics on the sealed S4 split plus grouped contrast teams."""
from __future__ import annotations

import argparse
from array import array
from collections import defaultdict
from dataclasses import replace
import hashlib
import json
import math
from pathlib import Path
import pickle
import random
import tempfile
import time

import torch
from torch.utils.data import ConcatDataset, DataLoader

from labyrinth_nn.active_mining.identity import (
    build_s2_holdout_registry, semantic_context_sha256, sha256_file, split_digest_for_parts, write_json_atomic,
)
from labyrinth_nn.catalog.schema import FeatureCatalog
from labyrinth_nn.data.dataset import BattleDataset, collate_battle_batch, split_samples
from labyrinth_nn.data.sample_schema import BattleSample, read_samples_jsonl
from labyrinth_nn.models.critic import CriticConfig, TwoTowerBattleCritic
from labyrinth_nn.train.losses import (
    apply_bucket_calibration, batch_to_device, compute_critic_loss, fit_bucket_calibration, fit_temperature,
)
from labyrinth_nn.train.metrics import EVAL_BUCKETS, evaluate_predictions
from labyrinth_nn.train.train_critic import _cosine_scheduler, _save_checkpoint, _selection_nll

ROOT = Path(__file__).resolve().parents[1]
LOCAL = Path(r"D:\Project\LimingjieNN-local")
BUNDLE = ROOT / "models/s4_m2b_r1_seed43"
VERSIONS = ("version_a_compat", "version_b_cross_vpi")
FOLDS = {"train": 256065, "val_select": 11293, "val_calib": 11223, "test": 22419}
SEED = 43


def load_frozen(root, catalog):
    lock = json.loads((root / "s4_input_lock.json").read_text(encoding="utf-8"))
    if lock["catalog_sha256"] != catalog.catalog_sha256 or lock["db_version"] != catalog.db_version:
        raise ValueError("S4 lock and baseline catalog differ")
    s2, s3 = [], []
    for shard in lock["ordered_shards"]:
        data = (root / shard["archive_name"]).read_bytes()
        if hashlib.sha256(data).hexdigest() != shard["sha256"]:
            raise ValueError(f"changed frozen shard {shard['archive_name']}")
        rows = []
        for line in data.splitlines():
            row = json.loads(line)
            row.pop("runs", None)  # The published aggregate labels suffice for training.
            rows.append(BattleSample.from_dict(row))
        if len(rows) != shard["rows"]:
            raise ValueError(f"wrong row count in {shard['archive_name']}")
        (s2 if shard["source"] == "s2" else s3).extend(rows)
    registry, folds = build_s2_holdout_registry(
        s2, catalog_sha256=catalog.catalog_sha256, expected_split_sha256=lock["s2_split_sha256"])
    if len(s2) != lock["s2_rows"] or len(s2) + len(s3) != lock["total_rows"]:
        raise ValueError("S4 source totals differ from lock")
    seen_ids = set(registry.sample_folds)
    for row in s3:
        if (row.db_version != catalog.db_version or row.sample_id in seen_ids
                or registry.is_holdout_sample(row) or not sum(row.outcome_counts)):
            raise ValueError(f"ineligible S3 training row {row.sample_id}")
        seen_ids.add(row.sample_id)
    folds["train"].extend(sorted(s3, key=lambda s: (s.sample_id, s.physical_state_key())))
    counts = {k: len(v) for k, v in folds.items()}
    if counts != lock["folds"] or counts != FOLDS:
        raise ValueError(f"wrong frozen S4 folds {counts}")
    return folds, {"s2_split_sha256": registry.split_sha256, "s4_split_sha256": split_digest_for_parts(folds),
                   "s4_counts": counts}


def load_contrast(root, frozen, catalog):
    from local_collect_contrast_data import BUCKET_QUOTAS

    return read_contrast(root / "contrast_r2.jsonl", root / "contrast_r2_state_values.json", catalog, [frozen],
                         ratio=.075, seed=SEED, expected_contexts=sum(BUCKET_QUOTAS.values()))


def read_contrast(jsonl, state_values, catalog, existing, *, ratio, seed, expected_contexts=None):
    values = json.loads(state_values.read_text(encoding="utf-8"))
    rows = read_samples_jsonl(jsonl)
    groups = defaultdict(list)
    for row in rows:
        groups[row.context_id].append(row)
    if not groups or set(values) != set(groups) or (expected_contexts is not None and len(groups) != expected_contexts):
        raise ValueError("incomplete Round 2 collector output or unmatched state-value keys")
    # Compare physical context as well as the collector-local ID, across both corpora.
    known = {semantic_context_sha256(s) for corpus in existing for fold in corpus.values() for s in fold}
    known_ids = {s.context_id for corpus in existing for fold in corpus.values() for s in fold if s.context_id}
    targets = {}
    for cid, group in groups.items():
        keys = {semantic_context_sha256(s) for s in group}
        if (not cid or cid in known_ids or len(keys) != 1 or not keys.isdisjoint(known)
                or any(s.db_version != catalog.db_version or s.bucket != group[0].bucket or len(s.outcome_counts) != 3
                       or min(s.outcome_counts) < 0 or sum(s.outcome_counts) <= 0 for s in group)
                or values[cid].get("bucket", group[0].bucket) != group[0].bucket or values[cid].get("num_teams", 8) != 8
                or len(group) != 8 or len({s.canonical_team_sig() for s in group}) != 8):
            raise ValueError(f"overlapping, incomplete or inconsistent contrast context {cid}")
        known.update(keys)
        target = float(values[cid]["max_win_rate"])
        if not math.isclose(target, max(s.outcome_counts[0] / sum(s.outcome_counts) for s in group)):
            raise ValueError(f"state-value target differs from the eight labels in {cid}")
        targets[cid] = target
    parts = split_samples(rows, val_ratio=ratio, test_ratio=ratio, seed=seed, group_by="context")
    return dict(zip(("train", "val_select", "val_calib"), parts, strict=True)), targets


class ContrastDataset(BattleDataset):
    def __init__(self, catalog, samples, targets, **opts):
        super().__init__(catalog, samples, **opts)
        self.targets = targets

    def __getitem__(self, index):
        row = super().__getitem__(index)
        cid = row["context_id"]
        return {**row, "state_value_target": self.targets.get(cid, 0.0), "has_state_value_target": cid in self.targets}

    def warmed(self, num_workers):
        """Featurize once in the parent, before any DataLoader workers spawn."""
        if num_workers:
            return SharedRows(self._drain_eval_rows())
        for i in range(len(self)):
            self[i]
        return self

    def _drain_eval_rows(self):
        for i in range(len(self)):
            row = self[i]
            del self._eval_cache[i]  # SharedRows keeps the only copy.
            yield row


class SharedRows:
    """Map-style rows backed by shared CPU storage, including across Windows spawn."""

    block_size = 1024

    def __init__(self, rows):
        # A storage handle per block keeps both handle count and temporary memory bounded.
        self.blocks = []
        self.ends = array("I")
        block = bytearray()
        for row in rows:
            block.extend(pickle.dumps(row, protocol=pickle.HIGHEST_PROTOCOL))
            self.ends.append(len(block))
            if len(self.ends) % self.block_size == 0:
                self.blocks.append(torch.frombuffer(block, dtype=torch.uint8).share_memory_())
                block = bytearray()
        if block:
            self.blocks.append(torch.frombuffer(block, dtype=torch.uint8).share_memory_())

    def __len__(self):
        return len(self.ends)

    def __getitem__(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        block_index, position = divmod(index, self.block_size)
        start = self.ends[index - 1] if position else 0
        data = memoryview(self.blocks[block_index].numpy())
        return pickle.loads(data[start:self.ends[index]])


class ContextGroupedBatchSampler:
    """One shuffled S4 pass plus repeated passes over whole eight-team contexts."""

    def __init__(self, n_frozen, contrast_rows, batch_size=256, seed=SEED, upsample=3):
        self.n_frozen, self.batch_size, self.seed = n_frozen, batch_size, seed
        self.epoch = 0
        if upsample < 1:
            raise ValueError("upsample must be positive")
        self.upsample = upsample
        groups = defaultdict(list)
        for i, row in enumerate(contrast_rows, start=n_frozen):
            groups[row.context_id].append(i)
        self.groups = list(groups.values())
        if batch_size < 8 or not self.groups or any(len(g) != 8 for g in self.groups):
            raise ValueError("contrast sampling requires complete eight-team contexts")
        # Reserve group slots first, then evenly distribute the independent S4 rows.
        self.steps = max(math.ceil((n_frozen + 8 * upsample * len(groups)) / batch_size),
                         upsample * math.ceil(len(groups) / (batch_size // 8)))

    def __len__(self):
        return self.steps

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        frozen = list(range(self.n_frozen))
        rng.shuffle(frozen)
        batches = []
        for repeat in range(self.upsample):
            groups = self.groups.copy()
            rng.shuffle(groups)
            steps = (repeat + 1) * self.steps // self.upsample - repeat * self.steps // self.upsample
            for i in range(steps):
                chunk = groups[i * len(groups) // steps:(i + 1) * len(groups) // steps]
                batches.append([row for group in chunk for row in group])
        capacity = sum(self.batch_size - len(batch) for batch in batches)
        consumed = free = 0
        for batch in batches:
            free += self.batch_size - len(batch)
            end = free * len(frozen) // capacity if capacity else 0
            batch.extend(frozen[consumed:end])
            consumed = end
            if batch:
                yield batch


def smoke_data(catalog):
    """Disjoint synthetic contexts with real catalog IDs, including eight different team labels."""
    owned = catalog.sorted_unit_ids()[:12]
    quest = next(iter(catalog.quests.values()))

    def row(i, team, wins):
        return BattleSample(
            sample_id=f"smoke-{i}-{team}", round_id="smoke", source="sim", db_version=catalog.db_version,
            quest_id=quest.quest_id, canonical_wave_sig=quest.canonical_wave_sig, bucket="normal",
            area=quest.area, difficulty=5, guild_id=0, team_unit_ids=owned[team:team + 5], owned_unit_ids=owned,
            owned_unit_count=len(owned), owned_role_counts=[], owned_talent_counts=[], relic_ids=[], mark_stacks=[],
            alpha_rupee=i, outcome_counts=[wins, 7 - wins, 0], mean_damage_ratio=0.2 + 0.1 * wins,
            mean_win_rem_time=0.5 if wins else None, context_id=f"smoke-{i}")

    frozen = {k: [row(10 * i + j, 0, j) for j in range(4)] for i, k in enumerate(FOLDS)}
    contrast = {k: [row(50 + i, j, j) for j in range(8)] for i, k in enumerate(("train", "val_select", "val_calib"))}
    targets = {s.context_id: 1.0 for fold in contrast.values() for s in fold}
    return frozen, contrast, targets


def make_loaders(config, catalog, frozen, contrast, targets, device, num_workers, *, evaluation_only=False,
                 upsample=3, balanced_select=False):
    opts = dict(roster_max_len=config.roster_max_len, relic_max_len=config.relic_max_len)
    loader_opts = dict(num_workers=num_workers, pin_memory=device.type == "cuda",
                       prefetch_factor=4 if num_workers > 0 else None, persistent_workers=False,
                       collate_fn=collate_battle_batch)

    def cached(rows, labels):
        return ContrastDataset(catalog, rows, labels, cache_eval=True, **opts).warmed(num_workers)

    def sequential(dataset):
        return DataLoader(dataset, batch_size=config.batch_size, **loader_opts)

    r2_calib = cached(contrast["val_calib"], targets)
    loaders = {"test": sequential(cached(frozen["test"], {})), "r2_val_calib": sequential(r2_calib)}
    if evaluation_only:
        return loaders

    noise = {k: getattr(config, k) for k in ("unit_id_dropout", "relic_id_mask_prob", "relic_stack_noise_prob",
                                              "gold_mask_prob")}
    raw_train = SharedRows(frozen["train"]) if num_workers else frozen["train"]
    r1 = ContrastDataset(catalog, raw_train, {}, training=True, cache_eval=False, seed=SEED, **opts, **noise)
    sampler = ContextGroupedBatchSampler(len(r1), contrast["train"], config.batch_size, upsample=upsample)
    combined = ConcatDataset([r1, cached(contrast["train"], targets)])
    loaders["train"] = DataLoader(combined, batch_sampler=sampler, **loader_opts)
    s4_select, r2_select = cached(frozen["val_select"], {}), cached(contrast["val_select"], targets)
    loaders["val_select"] = sequential(ConcatDataset([s4_select, r2_select]))
    if balanced_select:
        loaders.update(s4_val_select=sequential(s4_select), r2_val_select=sequential(r2_select))
    loaders["val_calib"] = sequential(ConcatDataset([cached(frozen["val_calib"], {}), r2_calib]))
    return loaders


@torch.no_grad()
def fit_buckets(model, loader, device):
    logits, targets, buckets = [], [], []
    for raw in loader:
        out = model(batch_to_device(raw, device))
        logits.append(out["outcome_logits"].cpu() / model.log_temperature.exp().item())
        targets.append(raw["outcome_probs_target"])
        buckets.extend(raw["bucket"])
    return fit_bucket_calibration(torch.cat(logits), torch.cat(targets), buckets)


def train_version(version, config, catalog, loaders, out, device, amp, provenance, *,
                  seed=SEED, patience=6, resume=False):
    torch.manual_seed(seed)
    model = TwoTowerBattleCritic(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    loader = loaders["train"]
    loader.batch_sampler.seed = loader.dataset.datasets[0].seed = seed
    scheduler = _cosine_scheduler(optimizer, config, len(loader) * config.epochs)
    scaler = torch.amp.GradScaler("cuda", init_scale=1024, enabled=amp and device.type == "cuda")
    best, best_epoch, completed_epoch = math.inf, 0, 0
    best_model = None
    history = []
    out.mkdir(parents=True, exist_ok=True)
    last_path = out / "last.pt"
    best_path = out / "best.pt"
    metadata = {"config": config.to_dict(), "catalog_sha256": catalog.catalog_sha256,
                "version": version, "seed": seed, "split": provenance}
    resume_metadata = {**metadata, "checkpoint_version": 1, "amp": amp, "device_type": device.type,
                       "steps_per_epoch": len(loader), "patience": patience,
                       "balanced_select": "s4_val_select" in loaders}
    if resume and last_path.is_file():
        state = torch.load(last_path, map_location="cpu", weights_only=True)
        if any(state.get(key) != value for key, value in resume_metadata.items()):
            raise ValueError(f"{last_path} differs from the requested training configuration, seed or data")
        completed_epoch, best_epoch, best = state["epoch"], state["best_epoch"], state["best_score"]
        history, best_model = state["history"], state["best_model"]
        if (not 1 <= best_epoch <= completed_epoch <= config.epochs
                or len(history) != completed_epoch or not math.isfinite(best)):
            raise ValueError(f"{last_path} has inconsistent epoch or selection metadata")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        torch.set_rng_state(state["cpu_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(state["cuda_rng"], device)
        del state
        print(f"{version} seed={seed} resumed after epoch={completed_epoch} from {last_path}", flush=True)

    for epoch in range(completed_epoch + 1, config.epochs + 1):
        if epoch - 1 - best_epoch >= patience:
            break
        started = time.perf_counter()
        model.train()
        loader.batch_sampler.epoch = epoch
        loader.dataset.datasets[0].set_epoch(epoch)
        steps = 0
        for raw in loader:
            batch = batch_to_device(raw, device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, enabled=amp, dtype=torch.float16 if device.type == "cuda" else torch.bfloat16):
                loss, _ = compute_critic_loss(model(batch), batch, config)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"{version} epoch {epoch} has a nonfinite loss")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip_norm)
            before = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() >= before:
                scheduler.step()
                steps += 1
        components = {}
        if "s4_val_select" in loaders:
            for key in ("s4_val_select", "r2_val_select"):
                components[f"{key}_nll"] = _selection_nll(model, loaders[key], device)
            score = .5 * components["s4_val_select_nll"] + .5 * components["r2_val_select_nll"]
        else:
            score = _selection_nll(model, loaders["val_select"], device)
        if not steps or not math.isfinite(score):
            raise FloatingPointError(f"{version} epoch {epoch}: steps={steps}, selection NLL={score}")
        history.append({"epoch": epoch, "optimizer_steps": steps, "val_select_nll": score, **components})
        improved = score < best
        if improved:
            best, best_epoch = score, epoch
            best_model = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
        # Keep selection and restart state together so a crash between writes cannot invalidate the restart.
        _save_checkpoint(last_path, {
            **resume_metadata, "epoch": epoch, "model": model.state_dict(),
            "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(), "cpu_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
            "best_score": best, "best_epoch": best_epoch, "best_model": best_model, "history": history,
        })
        if improved:
            _save_checkpoint(best_path, {**metadata, "model": best_model, "best_epoch": best_epoch,
                                         "history": history})
        elapsed = time.perf_counter() - started
        print(f"{version} epoch={epoch} optimizer_steps={steps} val_select_nll={score:.6f} "
              f"epoch_sec={elapsed:.1f}", flush=True)
    model.load_state_dict(best_model)
    model.eval()
    temperature = fit_temperature(model, loaders["val_calib"], device)
    buckets = fit_buckets(model, loaders["val_calib"], device)
    calibration = {"temperature_fit": temperature, "bucket_calibration": buckets}
    _save_checkpoint(best_path, {**metadata, "model": model.state_dict(), "best_epoch": best_epoch,
                                 "history": history, **calibration})
    write_json_atomic(out / "calibration.json", calibration)
    return model, buckets


class BaselineOnnx:
    """Run the deployed v1 towers in batches with their exported global temperature."""

    def __init__(self, bundle):
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        self.a, self.b = [ort.InferenceSession(str(bundle / name), sess_options=options,
                                               providers=["CPUExecutionProvider"])
                          for name in ("tower_a.onnx", "tower_b.onnx")]

    def predict(self, batch):
        def run(session, inputs):
            feed = {arg.name: inputs[arg.name] for arg in session.get_inputs()}
            return dict(zip([arg.name for arg in session.get_outputs()], session.run(None, feed), strict=True))

        inputs = {k: v.numpy() for k, v in batch.items() if isinstance(v, torch.Tensor)}
        return {k: torch.from_numpy(v) for k, v in run(self.b, {**inputs, **run(self.a, inputs)}).items()}


def ranking_metrics(records, min_diff=0.15):
    groups = defaultdict(list)
    for r in records:
        if r["context_id"]:
            groups[r["context_id"]].append(r)
    correct = pairs = 0
    for group in groups.values():
        for i, a in enumerate(group):
            for j in range(i):
                b = group[j]
                delta = a["target_probs"][0] - b["target_probs"][0]
                if a["team_sig"] != b["team_sig"] and abs(delta) >= min_diff:
                    pred = a["pred_probs"][0] - b["pred_probs"][0]
                    correct += 0.5 if pred == 0 else float(pred * delta > 0)
                    pairs += 1
    return {"pairwise_accuracy": correct / pairs if pairs else None, "valid_pairs": pairs,
            "pair_min_win_diff": min_diff}


@torch.no_grad()
def evaluate(predict, loader, buckets=None):
    records = []
    for raw in loader:
        pred = predict(raw)
        probs = pred["outcome_probs"].cpu()
        if buckets is not None:
            probs = apply_bucket_calibration(probs, raw["bucket"], buckets)
        columns = {k: raw[k] for k in ("context_id", "canonical_wave_sig", "team_sig", "bucket", "gold_known",
                                         "has_gold_scaling_relic")}
        columns.update(pred_probs=probs.tolist(), target_probs=raw["outcome_probs_target"].tolist(),
                       pred_damage_mean=pred["damage_mean"].flatten().tolist(),
                       target_damage_ratio=raw["mean_damage_ratio"].tolist(),
                       pred_win_rem_time=pred["win_rem_time"].flatten().tolist(),
                       target_win_rem_time=raw["mean_win_rem_time"].tolist(),
                       has_win_target=raw["has_win_target"].tolist())
        records.extend(dict(zip(columns, x)) for x in zip(*columns.values(), strict=True))
    report = evaluate_predictions(records)
    report["global"].update(ranking_metrics(records))
    return report


def run(out, device, amp, smoke, num_workers=None, resume=False, *, extra_contrast_jsonl=None,
        extra_state_values=None, models=VERSIONS, seeds=None, epochs=22, patience=6, upsample=3,
        ranking_weight=.35, state_value_weight=.25, balanced_select=False):
    if num_workers is None:
        num_workers = 0 if smoke else 6
    print(f"device={device} num_workers={num_workers} pin_memory={device.type == 'cuda'}", flush=True)
    catalog = FeatureCatalog.load(BUNDLE / "feature_pack.json")
    base = CriticConfig.from_json(ROOT / "configs/critic_m2b_r1.json", catalog)
    if smoke:
        frozen, contrast, targets = smoke_data(catalog)
        provenance = {"synthetic": True}
        base = replace(base, batch_size=16)
    else:
        frozen, provenance = load_frozen(LOCAL / "s4_round1", catalog)
        contrast, targets = load_contrast(LOCAL / "data_r2", frozen, catalog)
    if (extra_contrast_jsonl is None) != (extra_state_values is None):
        raise ValueError("extra contrast JSONL and state values must be supplied together")
    if extra_contrast_jsonl is not None:
        extra, labels = read_contrast(extra_contrast_jsonl, extra_state_values, catalog, [frozen, contrast],
                                      ratio=.05, seed=SEED + 100)
        provenance["extra_contrast"] = {"jsonl_sha256": sha256_file(extra_contrast_jsonl),
                                       "state_values_sha256": sha256_file(extra_state_values),
                                       "contexts": {k: len({s.context_id for s in rows}) for k, rows in extra.items()}}
        for k, rows in extra.items():
            contrast[k].extend(rows)
        targets.update(labels)
        del extra, labels
    provenance.update(r2_rows={k: len(v) for k, v in contrast.items()},
                      r2_contexts={k: len({s.context_id for s in v}) for k, v in contrast.items()},
                      r2_split_sha256=split_digest_for_parts(contrast))
    # Old checkpoints predate these knobs and used exactly the defaults.
    if balanced_select or upsample != 3 or patience != 6:
        provenance["training_options"] = dict(balanced_select=balanced_select, upsample=upsample, patience=patience)
    jobs = {}
    completed = {}
    for name in models:
        cross = name == VERSIONS[1]
        config = replace(base, epochs=1 if smoke else epochs, ranking_loss_weight=ranking_weight,
                         use_cross_rerank=cross, use_state_value_head=cross, n_relic_queries=4 if cross else 1,
                         state_value_loss_weight=state_value_weight if cross else 0.0)
        for seed in (SEED,) if seeds is None else seeds:
            key = name if seeds is None else f"{name}_s{seed}"
            jobs[key] = (name, seed, config)
            if resume:
                saved = try_resume_version(out / key, name, config, catalog, provenance, seed=seed)
                if saved is not None:
                    completed[key] = saved
    loaders = make_loaders(base, catalog, frozen, contrast, targets, device, num_workers,
                           evaluation_only=len(completed) == len(jobs), upsample=upsample, balanced_select=balanced_select)
    del frozen, contrast, targets
    baseline = BaselineOnnx(BUNDLE)
    evaluation = ("test", "r2_val_calib")
    summary = {"split": provenance, "r2_val_calib_used_for_calibration": True,
               "baseline": {k: evaluate(baseline.predict, loaders[k]) for k in evaluation}}
    for key, (name, seed, config) in jobs.items():
        if key not in completed:
            print(f"Training {key} (seed={seed})", flush=True)
            model, buckets = train_version(name, config, catalog, loaders, out / key, device, amp, provenance,
                                           seed=seed, patience=patience, resume=resume)
        else:
            model, buckets = completed.pop(key)
            model.to(device)
            print(f"{key} resumed calibrated best.pt", flush=True)
        summary[key] = {k: evaluate(lambda raw: model(batch_to_device(raw, device)), loaders[k], buckets)
                        for k in evaluation}
    write_json_atomic(out / "offline_eval_summary.json", summary)
    for name in jobs:
        # Verify that the deployed inference path can strictly reload the calibrated best checkpoint.
        loaded, calibration = load_version(out / name / "best.pt", catalog)
        if not math.isfinite(loaded.log_temperature.item()) or len(calibration["buckets"]) != 6:
            raise ValueError(f"incomplete calibrated checkpoint for {name}")
    print(f"offline_eval_summary.json: baseline + {' + '.join(jobs)}; test={len(loaders['test'].dataset)}, "
          f"r2_val_calib={len(loaders['r2_val_calib'].dataset)}", flush=True)


def load_version(path, catalog):
    state = torch.load(path, map_location="cpu", weights_only=True)
    return _model_from_checkpoint(state, catalog), state.get("bucket_calibration")


def _model_from_checkpoint(state, catalog):
    if state["catalog_sha256"] != catalog.catalog_sha256:
        raise ValueError("checkpoint catalog differs")
    model = TwoTowerBattleCritic(CriticConfig.from_dict(state["config"], catalog))
    model.load_state_dict(state["model"], strict=True)
    return model.eval()


def try_resume_version(out, version, config, catalog, provenance, *, seed=SEED):
    best_path, calibration_path = out / "best.pt", out / "calibration.json"
    if not (best_path.is_file() and calibration_path.is_file()):
        return None
    try:
        state = torch.load(best_path, map_location="cpu", weights_only=True)
        if (state["version"] != version or state["config"] != config.to_dict()
                or state["split"] != provenance or state["seed"] != seed):
            raise ValueError("checkpoint version, configuration, seed or data split differs")
        calibration = json.loads(calibration_path.read_text(encoding="utf-8"))
        fit, buckets = calibration["temperature_fit"], calibration["bucket_calibration"]
        if fit != state["temperature_fit"] or buckets != state["bucket_calibration"]:
            raise ValueError("calibration.json and best.pt differ")
        model = _model_from_checkpoint(state, catalog)
        if (not all(torch.isfinite(t).all() for t in model.state_dict().values())
                or not all(math.isfinite(fit[k]) for k in ("temperature", "nll_before", "nll_after"))
                or fit["temperature"] <= 0
                or not math.isclose(model.log_temperature.exp().item(), fit["temperature"], rel_tol=1e-6)):
            raise ValueError("invalid weights or global temperature fit")
        by_bucket = buckets["buckets"]
        if (set(by_bucket) != set(EVAL_BUCKETS)
                or any(type(p["count"]) is not int or p["count"] < 0 for p in by_bucket.values())
                or any(not (math.isfinite(p["temperature"]) and p["temperature"] > 0 and math.isfinite(p["bias"]))
                       for p in (buckets["global"], *by_bucket.values()))):
            raise ValueError("invalid bucket calibration")
    except (OSError, EOFError, pickle.UnpicklingError, RuntimeError, ValueError, TypeError, KeyError, IndexError) as exc:
        print(f"{version} cannot resume ({exc}); retraining", flush=True)
        return None
    return model, buckets


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--smoke", action="store_true", help="train once per version in a disposable directory")
    parser.add_argument("--num-workers", type=int, help="DataLoader workers (default: 6, or 0 for smoke)")
    parser.add_argument("--resume", action="store_true",
                        help="reuse calibrated versions and continue unfinished versions from last.pt")
    parser.add_argument("--extra-contrast-jsonl", type=Path)
    parser.add_argument("--extra-state-values", type=Path)
    parser.add_argument("--out-dir", type=Path, default=LOCAL / "runs_r2")
    parser.add_argument("--models", default=",".join(VERSIONS), help="comma-separated model names")
    parser.add_argument("--seeds", help="comma-separated training seeds (explicit seeds suffix run directories)")
    parser.add_argument("--epochs", type=int, default=22)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--upsample", type=int, default=3)
    parser.add_argument("--ranking-weight", type=float, default=.35)
    parser.add_argument("--state-value-weight", type=float, default=.25)
    parser.add_argument("--balanced-select", action="store_true")
    args = parser.parse_args()
    if args.num_workers is not None and args.num_workers < 0:
        parser.error("--num-workers must be nonnegative")
    if (args.extra_contrast_jsonl is None) != (args.extra_state_values is None):
        parser.error("--extra-contrast-jsonl and --extra-state-values must be supplied together")
    models = [name.strip() for name in args.models.split(",")]
    if set(models) - set(VERSIONS) or len(set(models)) != len(models):
        parser.error(f"--models must be a unique subset of {VERSIONS}")
    try:
        seeds = None if args.seeds is None else [int(s) for s in args.seeds.split(",")]
    except ValueError:
        parser.error("--seeds must contain comma-separated integers")
    if seeds is not None and len(set(seeds)) != len(seeds):
        parser.error("--seeds must be unique")
    if min(args.epochs, args.patience, args.upsample) < 1:
        parser.error("--epochs, --patience and --upsample must be positive")
    if any(not math.isfinite(w) or w < 0 for w in (args.ranking_weight, args.state_value_weight)):
        parser.error("loss weights must be finite and nonnegative")
    options = dict(num_workers=args.num_workers, resume=args.resume, extra_contrast_jsonl=args.extra_contrast_jsonl,
                   extra_state_values=args.extra_state_values, models=models, seeds=seeds, epochs=args.epochs,
                   patience=args.patience, upsample=args.upsample, ranking_weight=args.ranking_weight,
                   state_value_weight=args.state_value_weight, balanced_select=args.balanced_select)
    device = torch.device(args.device)
    torch.set_num_threads(4 if device.type == "cuda" else 1)
    if args.smoke:
        with tempfile.TemporaryDirectory(prefix="limingjie-r2-smoke-") as tmp:
            print(f"Synthetic smoke; temporary output: {tmp}", flush=True)
            run(Path(tmp), device, args.amp, True, **options)
        print("Smoke passed; temporary outputs removed.")
    else:
        run(args.out_dir, device, args.amp, False, **options)


if __name__ == "__main__":
    main()
