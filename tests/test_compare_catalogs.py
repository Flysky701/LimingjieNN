"""Offline feature-pack upgrade checks using the shared synthetic CN database."""
from __future__ import annotations

import io
import json
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace

from labyrinth_nn.catalog.build_catalog import build_catalog
from labyrinth_nn.catalog.compare_catalogs import main
from tests.test_catalog_and_data import FixtureCase, NORMAL


class CatalogComparisonTests(FixtureCase):
    def setUp(self):
        self.pack = build_catalog(self.db_path, schema_version=2)
        self.baseline = self.pack.save(self.root / "before.json")
        self.candidate = self.root / f"{self._testMethodName}.json"

    def run_diff(self, expected, bad_side="candidate"):
        stdout, stderr = io.StringIO(), io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            code = main(["--baseline", str(self.baseline), "--candidate", str(self.candidate)])
        self.assertEqual(code, expected, stderr.getvalue())
        if code == 2:
            self.assertEqual(stdout.getvalue(), "")
            failure = json.loads(stderr.getvalue())
            self.assertEqual(failure["input"], bad_side)
            return failure["error"]
        self.assertEqual(stderr.getvalue(), "")
        return json.loads(stdout.getvalue())

    def test_identical_despite_json_key_order_and_whitespace(self):
        self.candidate.write_text(json.dumps(self.pack.to_dict(), sort_keys=True), encoding="utf-8")
        original = self.baseline.read_bytes(), self.candidate.read_bytes()
        self.assertTrue(self.run_diff(0)["identical"])
        self.assertEqual(original, (self.baseline.read_bytes(), self.candidate.read_bytes()))

    def test_insert_and_remove_at_equal_size(self):
        # 201..209, 211, 212, ...: replace 212 with 210, shifting only 211.
        self.pack.enemies[212] = replace(self.pack.enemies[211], enemy_id=212)
        self.pack.save(self.baseline)
        self.pack.enemies[210] = replace(self.pack.enemies.pop(212), enemy_id=210)
        self.pack.save(self.candidate)
        table = self.run_diff(1)["tables"]["enemies"]
        self.assertEqual(table["before"], table["after"])
        self.assertEqual(table["added_ids"], [210])
        self.assertEqual(table["removed_ids"], [212])
        self.assertEqual(table["reindexed"], [{"id": 211, "before": 10, "after": 11}])
        self.assertEqual(table["changed_ids"], [])

    def test_append_does_not_shift_or_grant_compatibility(self):
        self.pack.units[999] = replace(self.pack.units[1], unit_id=999)
        self.pack.save(self.candidate)
        report = self.run_diff(1)
        self.assertFalse(report["identical"])
        self.assertEqual(report["tables"]["units"]["reindexed"], [])
        self.assertEqual(report["tables"]["units"]["added_ids"], [999])

    def test_database_version_alone_does_not_imply_feature_changes(self):
        self.pack.db_version = "next"
        self.pack.save(self.candidate)
        report = self.run_diff(1)
        self.assertEqual(report["candidate"]["db_version"], "next")
        self.assertFalse(any(row["changed_ids"] for row in report["tables"].values()))
        self.assertEqual(report["feature_layout_changes"], {})
        self.assertEqual(report["other_changed_sections"], [])

    def test_existing_row_features_and_semantics_are_separate_from_index_changes(self):
        self.pack.units[2].static_feats[0] += 1
        self.pack.units[1].static_feats[0] += 1
        self.pack.quests[NORMAL].limit_time += 1
        self.pack.relics[10101].price += 1
        self.pack.score_settings.boss_pts += 1
        self.pack.save(self.candidate)
        report = self.run_diff(1)
        tables = report["tables"]
        self.assertFalse(any(row["reindexed"] for row in tables.values()))
        self.assertEqual(tables["units"]["changed_ids"], [1, 2])
        self.assertEqual(tables["units"]["changed_fields"], {"static_feats": 2})
        self.assertEqual(tables["quests"]["changed_fields"], {"limit_time": 1})
        self.assertEqual(tables["relics"]["changed_ids"], [10101])
        self.assertEqual(report["other_changed_sections"], ["score_settings"])

    def test_same_width_reorder_and_schema_upgrade(self):
        self.pack.global_feat_names.reverse()
        self.pack.save(self.candidate)
        delta = self.run_diff(1)["feature_layout_changes"]["global_feat_names"]
        self.assertEqual(delta["before"], delta["after"][::-1])
        self.catalog.save(self.baseline)  # v1 has no relic feature names
        report = self.run_diff(1)
        self.assertEqual(report["baseline"]["schema_version"], 1)
        self.assertEqual(report["candidate"]["schema_version"], 2)
        self.assertEqual(report["feature_layout_changes"]["relic_feat_names"]["before"], [])

    def test_invalid_or_missing_input_is_not_a_diff(self):
        self.assertTrue(self.run_diff(2))  # no candidate yet
        for bad, error in [('{"x":1,"x":2}', "duplicate"), ('{"x":NaN}', "non-finite"),
                           ('{"x":1e999}', "non-finite"), ('{}', "score_settings"), ('null', ""), ('{', "")]:
            with self.subTest(bad=bad):
                self.candidate.write_text(bad, encoding="utf-8")
                self.assertIn(error, self.run_diff(2))
        self.pack.db_version = "different"
        self.candidate.write_text(json.dumps(self.pack.to_dict()), encoding="utf-8")
        self.assertIn("catalog_sha256", self.run_diff(2))
        self.pack.units[1].unit_id = 2
        self.pack.save(self.candidate)
        self.assertIn("unit_id", self.run_diff(2))
        self.pack.units[1].unit_id = 1
        self.pack.units[1].static_feats.pop()
        self.pack.save(self.candidate)
        self.assertIn("static_feats", self.run_diff(2))

    def test_unsupported_schema_is_identified_as_a_baseline_error(self):
        self.pack.schema_version = 3
        self.pack.save(self.baseline)
        self.assertIn("unsupported", self.run_diff(2, "baseline"))

    def test_type_coercion_cannot_hide_a_change_behind_the_original_hash(self):
        self.pack.max_area = 1
        self.pack.enhance_node_ids = [1]
        self.pack.save(self.baseline)
        for key, value in (("max_area", True), ("max_difficulty", float(self.pack.max_difficulty)),
                           ("enhance_node_ids", [True])):
            with self.subTest(key=key):
                raw = self.pack.to_dict()
                raw[key] = value
                self.candidate.write_text(json.dumps(raw), encoding="utf-8")
                self.assertIn("non-canonical", self.run_diff(2))

    def test_repeated_feature_name_is_invalid_even_with_a_fresh_hash(self):
        self.pack.unit_feat_names[1] = self.pack.unit_feat_names[0]
        self.pack.save(self.candidate)
        self.assertIn("unit_feat_names", self.run_diff(2))
