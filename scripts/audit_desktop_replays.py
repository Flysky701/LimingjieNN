"""Aggregate Desktop replay evidence locally. Never print identifiers or raw records."""
import json
from collections import Counter
from pathlib import Path
from statistics import mean, median

from labyrinth_nn.catalog.schema import FeatureCatalog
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


def early_balance(entries):
    """Candidate evidence only. Never substitute it for a missing opening balance."""
    for e in entries:
        if e['kind'] == 'BALANCE':
            if not (e['balanceUncertain'] or e['estimated'] or e['uncertain']):
                return e['balanceAfter']
            break
        if e['kind'] in ('BATTLE_WIN', 'PURCHASE', 'REFRESH', 'EVENT_CHOICE', 'BATTLE_PAYOUT') or e.get('goldDelta'):
            break
    return None


def audit(rows, catalog):
    totals = Counter()
    scores = []
    deltas = Counter()
    for row in rows:
        entries = row['ledger_entries']
        samples = row['battle_samples']
        quests = {(n['area'], n['quest_id']) for n in row['allNodes']
                  if n.get('quest_id') and n['block_type'] in (BlockType.NORMAL_BATTLE, BlockType.EX_BATTLE, BlockType.BOSS)}
        early = early_balance(entries)
        locked = bool(samples) and all(s['db_version'] == catalog.db_version for s in samples)
        totals['maps'] += 1
        totals['with_ledger'] += bool(entries)
        totals['opening_gold'] += row['initial_state'].get('initial_gold') is not None
        totals['early_balance'] += early is not None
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
            totals['cleared_early_balance'] += early is not None
            totals['cleared_locked_samples'] += locked
            totals['cleared_early_and_locked'] += early is not None and locked
    summary = dict(totals=totals, ledger_minus_settled=deltas)
    if scores:
        summary['cleared'] = dict(n=len(scores), minimum=min(scores), maximum=max(scores),
                                  mean=mean(scores), median=median(scores), hits_53000=sum(s >= 53000 for s in scores))
    return summary


if __name__ == '__main__':
    pack = FeatureCatalog.load(Path('models/r3_v3_a128_b128_dist4_s45/feature_pack.json'))
    with Path('replays.jsonl').open(encoding='utf-8-sig') as stream:
        print(json.dumps(audit((json.loads(line) for line in stream if line.strip()), pack), allow_nan=False))
