"""Aggregate Desktop replay evidence locally. Never print identifiers or raw records."""
import json
from collections import Counter
from dataclasses import replace
from pathlib import Path
from statistics import mean, median

from labyrinth_nn.catalog.schema import FeatureCatalog
from labyrinth_nn.data.dataset import build_vocab_maps, featurize_sample
from labyrinth_nn.env.run_env import MapReplayEpisode
from labyrinth_nn.planning.route_dp import BlockType
from labyrinth_nn.planning.scoring import ScoreCounts, compute_final_score


def ledger_counts(entries):
    """Mirror LabyrinthAlphaRupeeLedger.confirmedCounts on the reconstructed export."""
    events = {e['blockId'] for e in entries if e['kind'] == 'NODE_ENTERED' and e['blockType'] == BlockType.EVENT}
    wins = Counter(e['battleKind'] for e in entries if e['kind'] == 'BATTLE_WIN' and (
        e.get('battleOrigin') == 'MAP' or (e.get('battleOrigin') is None and e['blockId'] not in events
        and e['choiceId'] is None and ':event:' not in e['txKey'] and ':event:' not in (e['encounterKey'] or ''))))

    def inventory(kind, key):
        for i in reversed(range(len(entries))):
            hud = entries[i]
            if hud['kind'] == 'HUD_SYNC' and hud.get(key) is not None:
                return hud[key] + sum(e['kind'] == kind and e['timestampMillis'] >= hud['timestampMillis']
                                      for e in entries[i + 1:])
        return sum(e['kind'] == kind for e in entries)

    return ScoreCounts(
        {e['area'] for e in entries if e['kind'] == 'AREA_CLEARED' and e['area'] is not None},
        Counter(e['area'] for e in entries if e['kind'] == 'BLOCK_CLEARED' and e['area'] is not None),
        inventory('UNIT', 'hudUnitCount'), inventory('RELIC', 'hudRelicCount'),
        wins['NORMAL'], wins['EX'], wins['BOSS'],
    )


def pwin_coverage(row, episode, catalog, vocab, *, selected=None):
    """Count first recorded map actions with complete R3 vocabulary, per episode."""
    counts = Counter()
    if not episode.initial_gold_known:
        return counts
    first = {}
    for e in row['ledger_entries']:
        if e['kind'] == 'BATTLE_ATTEMPT':
            first.setdefault(e['blockId'], e.get('itemId'))
    raw = {s['sample_id']: s for s in row['battle_samples']}
    for a in episode.desktop_attempts or ():
        if a.event:
            continue
        s = episode.recorded_sample(a.block_id, a.sample_id, a.round_id, a.teams)
        if s.db_version != catalog.db_version:
            continue
        r = raw[a.sample_id]
        if (len(a.teams) != 1 or r.get('team_index') != 1 or r.get('planned_teams') != 1
                or r.get('is_continuation') is not False):
            continue
        counts['single'] += 1
        counts['single_nonwins'] += s.runs[0].result != 0
        if first[a.block_id] != a.sample_id:
            continue
        counts['first_single'] += 1
        q = catalog.quests.get(s.quest_id)
        if (not q or q.canonical_wave_sig != s.canonical_wave_sig or q.bucket != s.bucket
                or set(s.owned_unit_ids) - catalog.units.keys() or set(s.relic_ids) - catalog.relics.keys()
                or len(s.owned_unit_ids) > 64 or len(s.relic_ids) > 32 or len(s.team_unit_ids) > 5
                or (len(s.mark_stacks), len(s.owned_role_counts), len(s.owned_talent_counts)) != (5, 8, 5)):
            continue
        clean = replace(s, runs=[], outcome_counts=[0, 0, 0], mean_damage_ratio=0, mean_win_rem_time=None)
        features = featurize_sample(catalog, clean, **vocab)
        if len(features['global_feats']) != 41 or len(features['team_synergy']) != 17:
            raise ValueError('unexpected R3 feature dimensions')
        counts['complete_first'] += 1
        counts['complete_nonwins'] += s.runs[0].result != 0
        counts['masked_gold'] += not features['gold_known']
        if selected is not None:
            selected.append((features, s.bucket, int(s.runs[0].result == 0)))
    for name in ('single', 'single_nonwins', 'complete_first', 'complete_nonwins'):
        counts[name + '_episodes'] = int(bool(counts[name]))
    return counts


def audit(rows, catalog):
    vocab = build_vocab_maps(catalog)
    coverage = Counter()
    totals = Counter()
    scores = []
    deltas = Counter()
    for row in rows:
        entries = row['ledger_entries']
        samples = row['battle_samples']
        quests = {(n['area'], n['quest_id']) for n in row['allNodes']
                  if n.get('quest_id') and n['block_type'] in (BlockType.NORMAL_BATTLE, BlockType.EX_BATTLE, BlockType.BOSS)}
        episode = MapReplayEpisode.from_dict(row)
        coverage.update(pwin_coverage(row, episode, catalog, vocab))
        known = episode.initial_gold_known
        attempts = episode.desktop_attempts or ()
        totals['final_units_known'] += episode.final_unit_count is not None
        totals['final_relics_known'] += episode.final_relic_count is not None
        totals['known_gold'] += known
        totals['maps_linked'] += bool(attempts)
        totals['maps_linked_known_gold'] += bool(attempts) and known
        totals['unlinked'] += len(samples) - len(attempts)
        for a in attempts:
            sample = episode.recorded_sample(a.block_id, a.sample_id, a.round_id, a.teams, event=a.event)
            if sample is None:
                raise ValueError('attempt lookup failed')
            totals['linked_event' if a.event else 'linked_map'] += 1
            totals['linked_selection'] += a.selection is not None
            if a.after_failure is not None:
                totals['after_failure_' + a.after_failure] += 1
            totals['linked_multi'] += len(a.teams) > 1
            totals['linked_teams'] += len(a.teams)
            if known and not a.event:
                totals['map_with_gold'] += 1
                totals['map_with_gold_locked'] += sample.db_version == catalog.db_version
        locked = bool(samples) and all(s['db_version'] == catalog.db_version for s in samples)
        totals['maps'] += 1
        totals['with_ledger'] += bool(entries)
        totals['opening_gold'] += row['initial_state'].get('initial_gold') is not None
        totals['with_samples'] += bool(samples)
        totals['samples'] += len(samples)
        for s in samples:
            totals['live'] += s['source'] == 'live'
            totals['locked_version'] += s['db_version'] == catalog.db_version
            totals['unknown_quest'] += s['quest_id'] == 0
            totals['map_area_quest'] += (s['area'], s['quest_id']) in quests
            totals['wall_clock'] += s.get('time_source') == 'wall_clock'
        score = row['settled_score']
        if score is None:
            continue
        totals['settled'] += 1
        if not any(e['kind'] == 'END' and e['settledScore'] == score for e in entries):
            raise ValueError('settlement lacks matching ledger end')
        counts = ledger_counts(entries)
        delta = compute_final_score(catalog.score_settings, row['difficulty'], counts) - score
        deltas[delta] += 1
        hud = any(e['kind'] == 'HUD_SYNC' for e in entries)
        totals['settled_with_hud'] += hud
        totals['mismatch_without_hud'] += bool(delta) and not hud
        if row['end_reason'] == 'CLEARED':
            scores.append(score)
            totals['cleared_exact'] += delta == 0
            totals['cleared_known_gold'] += known
            totals['cleared_locked_samples'] += locked
            totals['cleared_known_and_locked'] += known and locked
    summary = dict(totals=totals, pwin_coverage=coverage, ledger_minus_settled=deltas)
    if scores:
        summary['cleared'] = dict(n=len(scores), minimum=min(scores), maximum=max(scores),
                                  mean=mean(scores), median=median(scores), hits_53000=sum(s >= 53000 for s in scores))
    return summary


if __name__ == '__main__':
    pack = FeatureCatalog.load(Path('models/r3_v3_a128_b128_dist4_s45/feature_pack.json'))
    with Path('replays.jsonl').open(encoding='utf-8-sig') as stream:
        print(json.dumps(audit((json.loads(line) for line in stream if line.strip()), pack), allow_nan=False))
