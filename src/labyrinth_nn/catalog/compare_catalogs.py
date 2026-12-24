"""Compare two saved feature packs before a master-data upgrade. Never modifies a bundle."""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from dataclasses import fields
from pathlib import Path
from typing import Any

from .schema import FeatureCatalog


# Match the actual vocabulary maps used by data.dataset, including the reserved zero.
_TABLES = {
    "units": ("unit_id", FeatureCatalog.unit_to_idx, "unit_feat_names"),
    "enemies": ("enemy_id", FeatureCatalog.enemy_to_idx, "enemy_feat_names"),
    "quests": ("quest_id", FeatureCatalog.quest_to_idx, None),
    "relics": ("relic_id", FeatureCatalog.relic_to_idx, "relic_feat_names"),
}
_METADATA = ("schema_version", "db_version", "db_sha256", "catalog_sha256")


def _unique_fields(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate JSON key")
    return result


def _finite(value: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("non-finite number")
    return number


def _load(path: Path) -> FeatureCatalog:
    raw = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique_fields,
                     parse_float=_finite, parse_constant=_finite)
    catalog = FeatureCatalog.from_dict(raw)
    # from_dict fills defaults and coerces values. Compare JSON types as well:
    # Python dict equality alone would accept True or 1.0 in place of 1.
    if catalog.schema_version not in (1, 2) or (
        json.dumps(catalog.to_dict(), sort_keys=True) != json.dumps(raw, sort_keys=True)
    ):
        raise ValueError("unsupported or non-canonical feature pack")
    if catalog.compute_sha256() != catalog.catalog_sha256:
        raise ValueError("catalog_sha256 mismatch")
    for name, labels in vars(catalog).items():
        if name.endswith("_feat_names") and (
            any(not isinstance(label, str) or not label for label in labels) or len(set(labels)) != len(labels)
        ):
            raise ValueError(f"invalid {name}")
    for table, (key, _, columns) in _TABLES.items():
        for ident, entry in getattr(catalog, table).items():
            if type(getattr(entry, key)) is not int or ident <= 0 or getattr(entry, key) != ident:
                raise ValueError(f"{table}: key does not match {key}")
            if columns and (not isinstance(entry.static_feats, list)
                            or len(entry.static_feats) != len(getattr(catalog, columns))
                            or any(type(v) not in (int, float) for v in entry.static_feats)):
                raise ValueError(f"{table}: invalid static_feats for ID {ident}")
    return catalog


def _table_diff(table: str, before: FeatureCatalog, after: FeatureCatalog) -> dict[str, Any]:
    index = _TABLES[table][1]
    old, new = index(before), index(after)
    left, right = getattr(before, table), getattr(after, table)
    moved = []
    changed_ids = []
    changed_fields: Counter[str] = Counter()
    for ident in sorted(old.keys() & new.keys()):
        if old[ident] != new[ident]:
            moved.append({"id": ident, "before": old[ident], "after": new[ident]})
        if left[ident] != right[ident]:
            changed_ids.append(ident)
            changed_fields.update(
                field.name for field in fields(left[ident])
                if getattr(left[ident], field.name) != getattr(right[ident], field.name)
            )
    return {
        "before": len(old), "after": len(new),
        "added_ids": sorted(new.keys() - old.keys()),
        "removed_ids": sorted(old.keys() - new.keys()),
        "reindexed": moved, "changed_ids": changed_ids, "changed_fields": dict(changed_fields),
    }


def _compare(before: FeatureCatalog, after: FeatureCatalog) -> dict[str, Any]:
    """Summarize field and vocabulary changes between two verified catalogs."""
    layouts = {}
    sections = []
    for field in fields(FeatureCatalog):
        name = field.name
        if name in _TABLES or name in _METADATA:
            continue
        old, new = getattr(before, name), getattr(after, name)
        if old != new:
            if name.endswith("_feat_names"):
                layouts[name] = {"before": old, "after": new}
            else:
                sections.append(name)
    return {
        "identical": before.catalog_sha256 == after.catalog_sha256,
        "baseline": {k: getattr(before, k) for k in _METADATA},
        "candidate": {k: getattr(after, k) for k in _METADATA},
        "tables": {name: _table_diff(name, before, after) for name in _TABLES},
        "feature_layout_changes": layouts, "other_changed_sections": sections,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    args = parser.parse_args(argv)
    packs = []
    for side, path in (("baseline", args.baseline), ("candidate", args.candidate)):
        try:
            packs.append(_load(path))
        except (OSError, ValueError, TypeError, KeyError, AttributeError, OverflowError, RecursionError) as exc:
            print(json.dumps({"input": side, "error": str(exc)}), file=sys.stderr)
            return 2
    report = _compare(*packs)
    print(json.dumps(report, sort_keys=True))
    return 0 if report["identical"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
