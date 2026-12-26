"""Desktop export contract. Fixtures contain no player records."""
import unittest
from copy import deepcopy

from labyrinth_nn.env.run_env import MapReplayEpisode, ReplayContext, run_episode


def export():
    return dict(
        episode_id='fixture', difficulty=5, initial_state=dict(initial_gold=None, guild_id=3),
        allNodes=[dict(block_id=1, area=1, column=1, row=1, block_type=1),
                  dict(block_id=2, area=1, column=2, row=1, block_type=2)],
        ledger_entries=[
            dict(kind='OPENING', balanceAfter=1000, estimated=True, timestampMillis=1),
            dict(kind='BALANCE', blockId=1, balanceAfter=2000, timestampMillis=2,
                 txKey='map-ocr:1', estimated=False, balanceUncertain=False, uncertain=False),
            dict(kind='BATTLE_ATTEMPT', itemId='s', area=1, blockId=2, outcome='0',
                 encounterKey='win:2', txKey='win:2:attempt:s', timestampMillis=3)],
        battle_samples=[dict(sample_id='s', round_id='r', area=1, guild_id=3, difficulty=5,
                             bucket='normal', source='live', quest_id=0, canonical_wave_sig='',
                             submitted_teams=[[1], [2]], team_unit_ids=[2], owned_unit_ids=[1, 2],
                             owned_unit_count=2, owned_role_counts=[], owned_talent_counts=[],
                             relic_ids=[], mark_stacks=[], mean_damage_ratio=0, outcome_counts=[1, 0, 0],
                             runs=[dict(seed=1, result=0, outcome_class=0, battle_frames=0,
                                        limit_time=90, elapsed_sec=None, rem_time_ratio=0,
                                        total_damage=0, damage_ratio=0)])],
        battle_team_attempts=[dict(sampleId='s', roundId='r', teamIndex=i, teamUnitIds=[i])
                              for i in (1, 2)])


class DesktopEvidenceTests(unittest.TestCase):
    def test_desktop_decision_metadata_is_optional_and_separate_from_submission(self):
        row = export()
        legacy = MapReplayEpisode.from_dict(row)
        self.assertIsNone(legacy.desktop_attempts[0].selection)
        self.assertIsNone(legacy.final_unit_count)
        row.update(final_unit_count=9, final_relic_count=0)
        row['battle_samples'][0].update(team_index=1, submitted_teams=[[2]])
        row['battle_team_attempts'] = [dict(sampleId='s', roundId='r', teamIndex=1, teamUnitIds=[2])]
        row['battle_samples'][0]['runs'][0].update(result=1, outcome_class=2)
        row['battle_samples'][0]['outcome_counts'] = [0, 0, 1]
        receipt = row['ledger_entries'][-1]
        receipt.update(outcome='1', afterFailure='RETRY', selection=dict(
            eligibleUnitIds=[2, 1], unavailableUnitIds=[3], committedUnitIds=[],
            recommendedUnitIds=[1], requestedFormation='STABLE', effectiveFormation=None,
            formationFallback=None, modelStatus='LOW_CONFIDENCE_FALLBACK', retryCount=0))
        episode = MapReplayEpisode.from_dict(row)
        a, = episode.desktop_attempts
        self.assertEqual((episode.final_unit_count, episode.final_relic_count), (9, 0))
        self.assertEqual(episode.initial_state, legacy.initial_state)
        self.assertEqual((a.selection.eligible, a.selection.recommended, a.after_failure), ((2, 1), (1,), 'RETRY'))
        self.assertIsNotNone(episode.recorded_sample(2, 's', 'r', [[2]]))
        self.assertIsNone(episode.recorded_sample(2, 's', 'r', [[1]]))

    def test_anchor_and_conflict(self):
        row = export()
        episode = MapReplayEpisode.from_dict(row)
        self.assertEqual(episode.initial_state.gold, 2000)
        self.assertTrue(episode.initial_gold_known)
        self.assertIsNone(row['initial_state']['initial_gold'])
        row['initial_state']['initial_gold'] = 0
        with self.assertRaisesRegex(ValueError, 'conflicting'):
            MapReplayEpisode.from_dict(row)
        row['ledger_entries'] = []
        self.assertTrue(MapReplayEpisode.from_dict(row).initial_gold_known)

    def test_no_late_or_uncertain_balance(self):
        for change in ({'estimated': True}, {'blockId': 2}, {'timestampMillis': 0}, {'balanceUncertain': True}, {}):
            row = export()
            row['ledger_entries'][1].update(change)
            if not change:
                row['ledger_entries'].insert(1, dict(kind='NODE_ENTERED'))
            episode = MapReplayEpisode.from_dict(row)
            self.assertFalse(episode.initial_gold_known)
            with self.assertRaisesRegex(ValueError, 'opening balance'):
                run_episode(episode, None)

    def test_action_identity(self):
        row = export()
        episode = MapReplayEpisode.from_dict(row)
        lookup = episode.recorded_sample
        self.assertIs(lookup(2, 's', 'r', [[1], [2]]), episode.battle_samples[0])
        self.assertIsNone(lookup(2, 's', 'r', [[2], [1]]))
        self.assertIsNone(lookup(2, 's', 'retry', [[1], [2]]))
        self.assertIsNone(lookup(1, 's', 'r', [[1], [2]]))
        self.assertEqual(ReplayContext(episode, None, None, None, None, {}, {}).matching_runs(
            episode.nodes[1], episode.initial_state), [])
        row['allNodes'][1]['block_type'] = 5
        row['ledger_entries'][-1].update(encounterKey='win:2:event:1', txKey='win:2:event:1:attempt:s')
        lookup = MapReplayEpisode.from_dict(row).recorded_sample
        self.assertIsNone(lookup(2, 's', 'r', [[1], [2]]))
        self.assertIsNotNone(lookup(2, 's', 'r', [[1], [2]], event=True))

    def test_reject_ambiguous_or_inconsistent_links(self):
        for field, change in [('ledger_entries', {'area': 2}), ('battle_samples', {'quest_id': 7}),
                              ('battle_team_attempts', {'teamIndex': 1}), ('ledger_entries', None),
                              ('battle_samples', None), ('battle_samples', {'owned_unit_ids': [1, 3]})]:
            row = export()
            if change is None:
                row[field].append(deepcopy(row[field][-1]))
            else:
                row[field][-1].update(change)
            if 'quest_id' in (change or {}):
                row['allNodes'][1]['quest_id'] = 8
            self.assertEqual(MapReplayEpisode.from_dict(row).desktop_attempts, ())

    def test_pwin_coverage_counts_first_action_once_and_preserves_missing_gold(self):
        from pathlib import Path
        from scripts.audit_desktop_replays import FeatureCatalog, audit

        catalog = FeatureCatalog.load(Path(__file__).resolve().parents[1] /
                                      'models/r3_v3_a128_b128_dist4_s45/feature_pack.json')
        q = next(q for q in catalog.quests.values() if q.bucket == 'robot_ex')
        uid = next(iter(catalog.units))
        row = export()
        row['settled_score'] = None
        row['allNodes'][1]['block_type'] = 3
        row['battle_team_attempts'] = [dict(sampleId='s', roundId='r', teamIndex=1, teamUnitIds=[uid])]
        sample = row['battle_samples'][0]
        sample.update(team_unit_ids=[uid], owned_unit_ids=[uid], owned_unit_count=1, submitted_teams=[[uid]],
                      team_index=1, planned_teams=1, is_continuation=False, db_version=catalog.db_version,
                      bucket=q.bucket, quest_id=q.quest_id, canonical_wave_sig=q.canonical_wave_sig,
                      owned_role_counts=[0]*8, owned_talent_counts=[0]*5, mark_stacks=[0]*5)
        sample['runs'][0].update(result=1, outcome_class=2)
        sample['outcome_counts'] = [0, 0, 1]
        row['ledger_entries'][-1]['outcome'] = '1'
        row['ledger_entries'].append(dict(row['ledger_entries'][-1], itemId='retry', txKey='win:2:attempt:retry'))
        row['battle_samples'].append(dict(sample, sample_id='retry'))
        row['battle_team_attempts'].append(dict(row['battle_team_attempts'][0], sampleId='retry'))
        from scripts.audit_desktop_replays import build_vocab_maps, pwin_coverage
        selected = []
        pwin_coverage(row, MapReplayEpisode.from_dict(row), catalog, build_vocab_maps(catalog),
                      selected=selected)
        self.assertEqual(len(selected), 1)
        features, bucket, label = selected[0]
        self.assertEqual((bucket, label), (q.bucket, 0))
        self.assertFalse(features['has_outcome_target'])
        counts = audit([row], catalog)['pwin_coverage']
        self.assertEqual((counts['single_nonwins'], counts['single_nonwins_episodes']), (2, 1))
        self.assertEqual((counts['complete_first'], counts['complete_nonwins'], counts['masked_gold']), (1, 1, 1))
        sample['owned_unit_ids'] = [uid, -1]
        sample['owned_unit_count'] = 2
        self.assertEqual(audit([row], catalog)['pwin_coverage']['complete_first'], 0)


class FrozenPwinTests(unittest.TestCase):
    def test_calibration_uses_combined_failure_mass_once(self):
        from scripts.frozen_desktop_pwin import calibrate
        cfg = {'buckets': {'robot_ex': dict(temperature=2, bias=0)},
               'global': dict(temperature=1, bias=0)}
        self.assertAlmostEqual(calibrate([.8, .05, .15], 'robot_ex', cfg), 2/3)
        self.assertAlmostEqual(calibrate([.8, .05, .15], 'other_ex', cfg), .8)
        for bad in ([.5, .1, .1], [float('nan'), .1, .9]):
            with self.assertRaises(ValueError):
                calibrate(bad, 'other_ex', cfg)

    def test_sensitivity_removes_whole_episodes(self):
        from scripts.frozen_desktop_pwin import summary
        metrics = summary([[(.5, 1), (.5, 1)], [(.75, 0)]])
        self.assertEqual(metrics['wins'], 2)
        self.assertEqual(metrics['actions'], 3)
        self.assertEqual(metrics['bias'][1:], [-.5, .75])
        self.assertAlmostEqual(metrics['brier'][0], (2*.25 + .75**2)/3)
        self.assertEqual(metrics['brier'][1:], [.25, .75**2])


class ActionAuditTests(unittest.TestCase):
    def test_only_pre_entry_inventory_and_no_team_or_label_in_context(self):
        from dataclasses import replace
        from scripts.frozen_action_audit import at_entry, blind
        row = export()
        row['ledger_entries'][1:1] = [dict(kind='UNIT', itemId='1001'), dict(kind='RELIC', itemId='7'),
                                      dict(kind='NODE_ENTERED', blockId=2), dict(kind='UNIT', itemId='1002')]
        snapshot = at_entry(row)[2]
        self.assertEqual(snapshot, ({100101}, [7]))
        sample = replace(MapReplayEpisode.from_dict(row).battle_samples[0], owned_unit_ids=[100101],
                         owned_unit_count=1, team_unit_ids=[100101], relic_ids=[7])
        ctx = blind(sample, snapshot)
        self.assertEqual(ctx.team_unit_ids, [])
        self.assertEqual(ctx.runs, [])
        self.assertEqual(ctx, blind(replace(sample, team_unit_ids=[], runs=[], sample_id='other',
                                            mean_damage_ratio=.8, mean_win_rem_time=.7), snapshot))
        self.assertIsNone(blind(sample, ({100101, 100201}, [7])))
        self.assertIsNone(blind(sample, None))
        row['ledger_entries'].insert(1, dict(kind='UNIT', itemId=None))
        self.assertNotIn(2, at_entry(row))

    def test_order_is_required_even_when_all_members_match(self):
        from scripts.frozen_action_audit import compare
        result = dict(ranked=[dict(team_unit_ids=[1, 2, 3, 4, 5]), dict(team_unit_ids=[1, 2, 3, 4, 6])])
        match = compare(result, [2, 1, 3, 4, 5])
        self.assertEqual((match['top_exact'], match['top_members'], match['pool_exact']), (0, 1, 0))
        match = compare(result, [1, 2, 3, 4, 6])
        self.assertEqual((match['top_exact'], match['pool_exact']), (0, 1))
        self.assertEqual(compare(result, [1, 2, 3, 4, 5])['top_exact'], 1)
