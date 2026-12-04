"""Battle features shared by training, candidate search and ONNX fixtures."""
from __future__ import annotations

import hashlib
import math
import random
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import replace
from typing import Any

from labyrinth_nn.catalog.schema import (
    ATTR_BONUS_TABLE, ENEMY_STATIC_FEAT_NAMES, GLOBAL_FEAT_NAMES, MARK_THRESHOLDS,
    TEAM_POS_CHANNELS, TEAM_SYNERGY_FEAT_NAMES, UNIT_MECH_FLAG_NAMES,
    UNIT_STATIC_FEAT_NAMES, EnemyEntry, FeatureCatalog, RelicEntry, UnitEntry,
)
from labyrinth_nn.data.sample_schema import BattleSample, NUM_OUTCOME_CLASSES, OUTCOME_WIN


def build_vocab_maps(catalog: FeatureCatalog) -> dict[str, dict[int, int]]:
    return dict(unit_to_idx=catalog.unit_to_idx(), enemy_to_idx=catalog.enemy_to_idx(),
                quest_to_idx=catalog.quest_to_idx(), relic_to_idx=catalog.relic_to_idx())


def _log(value: float) -> float:
    return math.log1p(max(0.0, value))


def unit_static_features(unit: UnitEntry | None, dim: int | None = None) -> list[float]:
    target_dim = len(UNIT_STATIC_FEAT_NAMES) if dim is None else dim
    if unit is None:
        return [0.0] * target_dim
    if len(unit.static_feats) == target_dim:
        return list(unit.static_feats)
    if dim is None and unit.static_feats:
        return list(unit.static_feats)
    panels = (unit.panel_hp, unit.panel_atk, unit.panel_magic_str, unit.panel_def,
              unit.panel_magic_def, unit.panel_dodge, unit.panel_life_steal,
              unit.panel_hp_recovery_rate, unit.panel_energy_recovery_rate,
              unit.panel_energy_reduce_rate)
    base = [
        unit.search_area_width / 1000.0, float(unit.atk_type == 1), float(unit.atk_type == 2),
        float(unit.has_6star), float(unit.has_ue1), float(unit.has_ue2),
        float(unit.has_labyrinth_replace), *map(_log, panels),
        *(float(unit.mech_flags.get(name, False)) for name in UNIT_MECH_FLAG_NAMES),
    ]
    if len(base) < target_dim:
        base.extend([0.0] * (target_dim - len(base)))
    return base[:target_dim]


def enemy_static_features(enemy: EnemyEntry | None, dim: int | None = None) -> list[float]:
    target_dim = len(ENEMY_STATIC_FEAT_NAMES) if dim is None else dim
    if enemy is None:
        return [0.0] * target_dim
    if len(enemy.static_feats) == target_dim:
        return list(enemy.static_feats)
    if dim is None and enemy.static_feats:
        return list(enemy.static_feats)
    base = [
        enemy.level / 100.0, _log(enemy.hp), _log(enemy.atk), _log(enemy.magic_str),
        _log(enemy.physical_def), _log(enemy.magic_def), _log(enemy.dodge),
        _log(enemy.accuracy), float(enemy.is_boss_unit), float(enemy.has_dot_resist),
        float(enemy.has_cc_resist),
    ]
    if len(base) < target_dim:
        base.extend([0.0] * (target_dim - len(base)))
    return base[:target_dim]


def relic_static_features(relic: RelicEntry | None, dim: int) -> list[float]:
    if dim <= 0:
        return []
    if relic is None:
        return [0.0] * dim
    if len(relic.static_feats) == dim:
        return list(relic.static_feats)
    feats = list(relic.static_feats[:dim])
    if len(feats) < dim:
        feats.extend([0.0] * (dim - len(feats)))
    return feats


def _pad(values: Sequence, length: int) -> list:
    result = list(values[:length])
    return result + [0] * (length - len(result))


def _position(catalog: FeatureCatalog, uid: int) -> int:
    unit = catalog.units.get(uid)
    return unit.search_area_width if unit is not None else 10**9


def _sorted_units(catalog: FeatureCatalog, ids: Sequence[int]) -> list[int]:
    return sorted(set(ids) - {0}, key=lambda uid: (_position(catalog, uid), uid))


def team_features(catalog: FeatureCatalog, team_ids: Sequence[int], relic_ids: Sequence[int],
                  gold_norm: float, owned_norm: float) -> dict[str, Any]:
    """Build only the candidate-dependent inputs. Slot order is shared with training."""
    ids = _sorted_units(catalog, team_ids)[:5]
    units = [catalog.units.get(uid) for uid in ids]
    positions = [_position(catalog, uid) for uid in ids]
    size = len(ids)
    matrix = []
    for i in range(5):
        row = []
        for j in range(5):
            if i < size and j < size:
                diff = float(positions[j] - positions[i])
                row.append([diff / 1000.0, float(abs(diff) <= 300), float(abs(diff) <= 400)])
            else:
                row.append([0.0] * TEAM_POS_CHANNELS)
        matrix.append(row)
    talents = [0] * 5
    physical = magic = 0
    for unit in units:
        if unit is None:
            continue
        if 1 <= unit.talent_id <= 5:
            talents[unit.talent_id - 1] += 1
        static = unit_static_features(unit)
        physical += unit.atk_type == 1 or static[1] > 0.5
        magic += unit.atk_type == 2 or static[2] > 0.5
    most = max(talents)
    front = units[0] if units else None
    relics = [catalog.relics[rid] for rid in relic_ids if rid in catalog.relics]
    synergy = {
        "team_size_norm": size / 5, "max_same_talent_norm": most / 5,
        "attr_bonus_value": ATTR_BONUS_TABLE[min(5, most)],
        "is_mono_5": float(size == most == 5),
        "phys_ratio": physical / max(1, size), "mag_ratio": magic / max(1, size),
        "front_gap_norm": (positions[1] - positions[0]) / 1000.0 if size >= 2 else 0.0,
        "front_pdef_x_relic": (front.panel_def / 1000.0 if front else 0.0)
                              * sum(r.front_pdef_to_atk_mult for r in relics),
        "front_mdef_x_relic": (front.panel_magic_def / 1000.0 if front else 0.0)
                              * sum(r.front_mdef_to_atk_mult for r in relics),
        "gold_x_gold_relic": gold_norm * sum(r.gold_scaling for r in relics),
        "owned_x_owned_relic": owned_norm * sum(r.owned_unit_scaling for r in relics),
        "element_amp_sum": float(sum(r.element_bonus_amp for r in relics)),
    }
    synergy.update({f"team_talent_{i}_norm": count / 5 for i, count in enumerate(talents, 1)})
    return {
        "team_unit_ids_sorted": _pad(ids, 5), "team_slot_mask": [i < size for i in range(5)],
        "team_pos_matrix": matrix, "team_synergy": [synergy[name] for name in TEAM_SYNERGY_FEAT_NAMES],
    }


def featurize_sample(
    catalog: FeatureCatalog, sample: BattleSample, unit_to_idx: dict[int, int],
    enemy_to_idx: dict[int, int], quest_to_idx: dict[int, int], relic_to_idx: dict[int, int],
    *, relic_max_len: int = 32, roster_max_len: int = 64, training: bool = False,
    unit_id_dropout: float = 0.0, relic_id_mask_prob: float = 0.0,
    relic_stack_noise_prob: float = 0.0, gold_mask_prob: float = 0.0,
    rng: random.Random | None = None,
) -> dict[str, Any]:
    if roster_max_len < 1 or relic_max_len < 0:
        raise ValueError("roster_max_len must be positive and relic_max_len nonnegative")
    if not training:
        rng = None
    elif rng is None:
        rng = random.Random()

    def draw(probability: float) -> bool:
        return rng is not None and probability > 0.0 and rng.random() < probability

    visible_relic_ids = []
    stacks = _pad(sample.mark_stacks, 5)
    for rid in sample.relic_ids:
        if draw(relic_id_mask_prob):
            rel = catalog.relics.get(rid)
            if (rel is not None and 1 <= rel.relic_mark_id <= 5 and rel.relic_mark_count > 0
                    and draw(relic_stack_noise_prob)):
                slot = rel.relic_mark_id - 1
                stacks[slot] = max(0, stacks[slot] - rel.relic_mark_count)
        else:
            visible_relic_ids.append(rid)
    gold_known = sample.alpha_rupee is not None and not draw(gold_mask_prob)
    gold_norm = min(max(0.0, float(sample.alpha_rupee)), 10000.0) / 10000.0 if gold_known else 0.0
    owned_count = float(sample.owned_unit_count)
    owned_norm = min(owned_count, 25.0) / 25.0
    global_values = {
        "owned_unit_count_25_norm": owned_norm, "owned_unit_count_60_norm": owned_count / 60.0,
        "alpha_rupee_norm": gold_norm, "gold_known": float(gold_known),
        "difficulty_norm": sample.difficulty / max(1, catalog.max_difficulty),
        "area_norm": sample.area / max(1, catalog.max_area),
        "has_empty_relics": float(not visible_relic_ids), "revive_available": float(sample.revive_available),
    }
    for i, stack in enumerate(stacks, 1):
        global_values[f"mark_{i}_norm"] = stack / 15.0
        for threshold in MARK_THRESHOLDS:
            global_values[f"mark_{i}_ge{threshold}"] = float(stack >= threshold)
    for kind, counts, length in (("role", sample.owned_role_counts, 8),
                                 ("talent", sample.owned_talent_counts, 5)):
        for i, count in enumerate(_pad(counts, length), 1):
            global_values[f"owned_{kind}_{i}_norm"] = count / 20.0

    team = team_features(catalog, sample.team_unit_ids, visible_relic_ids, gold_norm, owned_norm)
    team_ids = [uid for uid in team["team_unit_ids_sorted"] if uid]
    if len(team_ids) > roster_max_len:
        raise ValueError("roster_max_len cannot hold every active team slot")
    selected = set(team_ids)
    others = [uid for uid in _sorted_units(catalog, sample.owned_unit_ids) if uid not in selected]
    roster = _pad(team_ids + others, roster_max_len)
    roster_pos = {uid: i for i, uid in enumerate(roster) if uid}
    quest = catalog.quests.get(sample.quest_id)
    enemies = _pad(quest.enemy_ids if quest else [], 5)
    relics = _pad(visible_relic_ids, relic_max_len)
    unit_dim = len(catalog.unit_feat_names) or len(UNIT_STATIC_FEAT_NAMES)
    enemy_dim = len(catalog.enemy_feat_names) or len(ENEMY_STATIC_FEAT_NAMES)
    relic_dim = len(catalog.relic_feat_names)
    counts = sample.outcome_counts
    if len(counts) != NUM_OUTCOME_CLASSES or any(c < 0 for c in counts):
        raise ValueError("outcome_counts must contain three nonnegative counts")
    total = sum(counts)
    has_time = sample.mean_win_rem_time is not None and counts[OUTCOME_WIN] > 0
    result = {
        **team, "team_roster_pos": [roster_pos.get(uid, 0) for uid in team["team_unit_ids_sorted"]],
        "roster_raw_ids": roster, "roster_mask": [bool(uid) for uid in roster],
        "roster_unit_ids": [0 if uid and draw(unit_id_dropout) else unit_to_idx.get(uid, 0) for uid in roster],
        "roster_unit_feats": [unit_static_features(catalog.units.get(uid), unit_dim) for uid in roster],
        "quest_idx": quest_to_idx.get(sample.quest_id, 0), "area_idx": max(0, sample.area),
        "difficulty_idx": max(0, sample.difficulty), "enemy_ids": [enemy_to_idx.get(e, 0) for e in enemies],
        "enemy_feats": [enemy_static_features(catalog.enemies.get(e), enemy_dim) for e in enemies],
        "enemy_mask": [bool(e) for e in enemies], "relic_ids": [relic_to_idx.get(r, 0) for r in relics],
        "relic_mask": [bool(r) for r in relics], "global_feats": [global_values[n] for n in GLOBAL_FEAT_NAMES],
        "outcome_probs_target": [c / total for c in counts] if total else [0.0, 0.0, 1.0],
        "has_outcome_target": bool(total), "mean_damage_ratio": min(1.0, max(0.0, sample.mean_damage_ratio)),
        "mean_win_rem_time": min(1.0, max(0.0, sample.mean_win_rem_time)) if has_time else 0.0,
        "has_win_target": has_time, "sample_id": sample.sample_id, "quest_id": sample.quest_id,
        "canonical_wave_sig": sample.canonical_wave_sig, "team_sig": sample.canonical_team_sig(),
        "bucket": sample.bucket, "gold_known": gold_known,
        "context_id": sample.context_id,
        "has_gold_scaling_relic": any(
            relic.gold_scaling for rid in visible_relic_ids if (relic := catalog.relics.get(rid)) is not None
        ),
    }
    if relic_dim > 0:
        result["relic_feats"] = [relic_static_features(catalog.relics.get(r), relic_dim) for r in relics]
    return result


def mask_gold_sample(sample: BattleSample) -> BattleSample:
    return replace(sample, alpha_rupee=None)


def split_samples(samples: Sequence[BattleSample], val_ratio: float = 0.15,
                  test_ratio: float = 0.15, seed: int = 42, group_by: str = "wave_team"
                  ) -> tuple[list[BattleSample], list[BattleSample], list[BattleSample]]:
    if not (0 <= val_ratio and 0 <= test_ratio and val_ratio + test_ratio < 1):
        raise ValueError("split ratios must be nonnegative and sum to less than one")
    if group_by not in ("wave_team", "context", "wave"):
        raise ValueError("group_by must be wave_team, context or wave")
    groups = defaultdict(list)
    for sample in samples:
        wave = sample.canonical_wave_sig
        if group_by == "wave":
            key = (wave,)
        elif group_by == "context" and sample.context_id:
            key = (sample.context_id,)
        else:
            key = (wave, sample.canonical_team_sig())
        groups[key].append(sample)

    def order(key: tuple[str, ...]) -> tuple[str, tuple[str, ...]]:
        digest = hashlib.sha256(f"{seed}|{'|'.join(key)}".encode("utf-8")).hexdigest()
        return digest, key

    keys = sorted(groups, key=order)
    n = len(keys)
    min_val = int(n >= 3 and val_ratio > 0)
    min_test = int(n >= 3 and test_ratio > 0)
    n_test = min(max(min_test, int(n * test_ratio)), max(0, n - 1 - min_val))
    n_val = min(max(min_val, int(n * val_ratio)), max(0, n - 1 - n_test))
    cut = n - n_test - n_val

    def flatten(selected: list[tuple[str, ...]]) -> list[BattleSample]:
        return [sample for key in selected for sample in groups[key]]

    return flatten(keys[:cut]), flatten(keys[cut:cut + n_val]), flatten(keys[cut + n_val:])


def _torch():
    try:
        import torch
    except ImportError as exc:
        raise ImportError("BattleDataset and tensor collation require PyTorch") from exc
    return torch


class BattleDataset:
    """Map-style PyTorch dataset. Noise is reproducible per epoch and sample index."""

    def __init__(self, catalog: FeatureCatalog, samples: Sequence[BattleSample], *,
                 seed: int = 42, training: bool = False, cache_eval: bool = False, **feature_options: Any):
        _torch()
        self.catalog = catalog
        self.samples = samples
        self.maps = build_vocab_maps(catalog)
        self.options = feature_options
        self.training = training
        self.seed = seed
        self.epoch = 0
        self._eval_cache: dict[int, dict[str, Any]] | None = {} if cache_eval and not training else None

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, Any]:
        if self._eval_cache is not None and index in self._eval_cache:
            return self._eval_cache[index]
        rng = random.Random(f"{self.seed}|{self.epoch}|{index}") if self.training else None
        row = featurize_sample(self.catalog, self.samples[index], **self.maps, **self.options,
                               training=self.training, rng=rng)
        if self._eval_cache is not None:
            self._eval_cache[index] = row
        return row


_INT_FIELDS = {"quest_idx", "area_idx", "difficulty_idx", "enemy_ids", "relic_ids",
               "roster_unit_ids", "team_roster_pos"}
_BOOL_FIELDS = {
    "enemy_mask", "relic_mask", "roster_mask", "team_slot_mask",
    "has_outcome_target", "has_win_target", "has_state_value_target", "has_damage_target",
    "has_state_value_rem_time_target", "has_time_std_target", "has_cluster_win_target",
    "has_teacher_target", "has_teacher_cluster_target",
}
_FLOAT_FIELDS = {
    "roster_unit_feats", "enemy_feats", "relic_feats", "global_feats", "team_pos_matrix",
    "team_synergy", "outcome_probs_target", "mean_damage_ratio", "mean_win_rem_time",
    "state_value_target", "state_value_rem_time_target", "win_rem_time_std_target",
    "cluster_win_target", "sample_reliability_weight",
    "teacher_outcome_probs", "teacher_win_rem_time", "teacher_p_win_std", "teacher_cluster_win_probs",
}


def collate_battle_batch(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Tensorize model inputs and labels, retaining raw IDs and group metadata as lists."""
    torch = _torch()
    if not rows:
        raise ValueError("cannot collate an empty battle batch")
    optional_defaults: dict[str, Any] = {
        "has_damage_target": True,
        "has_outcome_target": True,
        "state_value_target": 0.0,
        "has_state_value_target": False,
        "state_value_rem_time_target": 0.0,
        "has_state_value_rem_time_target": False,
        "win_rem_time_std_target": 0.0,
        "has_time_std_target": False,
        "cluster_win_target": [0.0, 0.0, 0.0, 0.0],
        "has_cluster_win_target": False,
        "sample_reliability_weight": 1.0,
        "teacher_outcome_probs": [0.0, 0.0, 1.0],
        "teacher_win_rem_time": 0.0,
        "teacher_p_win_std": 0.0,
        "teacher_cluster_win_probs": [0.0, 0.0, 0.0, 0.0],
        "has_teacher_target": False,
        "has_teacher_cluster_target": False,
    }
    optional = set(optional_defaults)
    batch = {name: [row[name] for row in rows] for name in rows[0] if name not in optional}
    for flag in ("has_damage_target", "has_outcome_target"):
        if any(flag in row for row in rows):
            batch[flag] = [row.get(flag, True) for row in rows]
    if any("state_value_target" in row or "has_state_value_target" in row for row in rows):
        batch["state_value_target"] = [row.get("state_value_target", 0.0) for row in rows]
        batch["has_state_value_target"] = [
            row.get("has_state_value_target", "state_value_target" in row) for row in rows]
    for target_key, mask_key in (
        ("state_value_rem_time_target", "has_state_value_rem_time_target"),
        ("win_rem_time_std_target", "has_time_std_target"),
        ("cluster_win_target", "has_cluster_win_target"),
    ):
        if any(target_key in row or mask_key in row for row in rows):
            batch[target_key] = [row.get(target_key, optional_defaults[target_key]) for row in rows]
            batch[mask_key] = [row.get(mask_key, target_key in row) for row in rows]
    if any("sample_reliability_weight" in row for row in rows):
        batch["sample_reliability_weight"] = [row.get("sample_reliability_weight", 1.0) for row in rows]
    teacher_keys = ("teacher_outcome_probs", "teacher_win_rem_time", "teacher_p_win_std", "teacher_cluster_win_probs",
                    "has_teacher_target", "has_teacher_cluster_target")
    if any(k in row for row in rows for k in teacher_keys):
        for k in ("teacher_outcome_probs", "teacher_win_rem_time", "teacher_p_win_std", "teacher_cluster_win_probs"):
            batch[k] = [row.get(k, optional_defaults[k]) for row in rows]
        batch["has_teacher_target"] = [
            row.get("has_teacher_target", "teacher_outcome_probs" in row) for row in rows]
        batch["has_teacher_cluster_target"] = [
            row.get("has_teacher_cluster_target", "teacher_cluster_win_probs" in row) for row in rows]
    for fields, dtype in ((_INT_FIELDS, torch.long), (_BOOL_FIELDS, torch.bool),
                          (_FLOAT_FIELDS, torch.float32)):
        for name in fields & batch.keys():
            batch[name] = torch.tensor(batch[name], dtype=dtype)
    return batch
