"""Desktop observations, scoped to one exported episode. No counterfactual outcomes."""
from collections import Counter, defaultdict
from dataclasses import dataclass, field

from labyrinth_nn.planning.route_dp import BlockType


def opening_balance(row):
    """Accept only a confirmed first-area start HUD reading before any action."""
    entries = row.get('ledger_entries') or []
    if not entries or entries[0].get('kind') != 'OPENING':
        return None
    starts = [n['block_id'] for n in row['allNodes'] if n.get('area') == 1
              and n.get('column') == 1 and n.get('block_type') == BlockType.START]
    if len(starts) != 1:
        return None
    start = starts[0]
    previous = entries[0].get('timestampMillis')
    balance = None
    for e in entries[1:]:
        kind = e.get('kind')
        if kind not in ('UNIT', 'RELIC', 'HUD_SYNC', 'BALANCE') or e.get('goldDelta') is not None:
            break
        if kind in ('UNIT', 'RELIC') and not e.get('initial'):
            break
        stamp = e.get('timestampMillis')
        if previous is None or stamp is None or stamp < previous:
            return None
        previous = stamp
        if kind != 'BALANCE':
            continue
        value = e.get('balanceAfter')
        if (e.get('blockId') != start or not (e.get('txKey') or '').startswith('map-ocr:')
                or any(e.get(flag) is not False for flag in ('estimated', 'uncertain', 'balanceUncertain'))
                or type(value) is not int or value < 0):
            return None
        if balance is not None and balance != value:
            return None
        balance = value
    return balance


@dataclass(frozen=True)
class DesktopSelection:
    eligible: tuple[int, ...]
    unavailable: tuple[int, ...]
    committed: tuple[int, ...]
    recommended: tuple[int, ...]
    requested_formation: str
    effective_formation: str | None
    formation_fallback: str | None
    model_status: str | None
    retry_count: int

    @classmethod
    def from_dict(cls, raw):
        return cls(tuple(raw['eligibleUnitIds']), tuple(raw['unavailableUnitIds']),
                   tuple(raw['committedUnitIds']), tuple(raw['recommendedUnitIds']),
                   raw['requestedFormation'], raw.get('effectiveFormation'),
                   raw.get('formationFallback'), raw.get('modelStatus'), raw['retryCount'])


@dataclass(frozen=True)
class DesktopAttempt:
    block_id: int
    event: bool
    sample_id: str
    round_id: str
    teams: tuple[tuple[int, ...], ...]
    # Observations describe the receipt but are not lookup keys or planner inputs.
    selection: DesktopSelection | None = field(default=None, compare=False)
    after_failure: str | None = field(default=None, compare=False)


def linked_attempts(row):
    """Join by explicit journal receipt. Neither positional guesses nor quest-ID wildcards."""
    nodes = {n['block_id']: n for n in row['allNodes']}
    if len(nodes) != len(row['allNodes']):
        return
    samples = row.get('battle_samples', [])
    by_id = {s['sample_id']: s for s in samples}
    entries = [e for e in row['ledger_entries'] if e['kind'] == 'BATTLE_ATTEMPT']
    counts = Counter(e.get('itemId') for e in entries)
    ids = Counter(s['sample_id'] for s in samples)
    teams = defaultdict(list)
    for t in row.get('battle_team_attempts', []):
        teams[t['sampleId']].append(t)
    for e in entries:
        key = e.get('itemId')
        if not key or counts[key] != 1 or ids[key] != 1:
            continue
        s = by_id[key]
        n = nodes.get(e.get('blockId'))
        enc = e.get('encounterKey')
        if not n or not enc or e.get('txKey') != enc + ':attempt:' + key:
            continue
        event = n['block_type'] == BlockType.EVENT
        prefix = 'win:' + str(n['block_id'])
        if not (enc.startswith(prefix + ':event:') if event else enc == prefix):
            continue
        bucket = s['bucket']
        if bucket == 'normal':
            kind = BlockType.NORMAL_BATTLE
        elif bucket.startswith('boss_'):
            kind = BlockType.BOSS
        elif bucket.endswith('_ex'):
            kind = BlockType.EX_BATTLE
        else:
            continue
        if ((not event and n['block_type'] != kind)
                or not n['area'] == e.get('area') == s['area'] or row['difficulty'] != s['difficulty']
                or row['initial_state'].get('guild_id') != s['guild_id']
                or (not event and n.get('quest_id') and n['quest_id'] != s['quest_id'])
                or s['source'] != 'live' or len(s['runs']) != 1
                or str(s['runs'][0]['result']) != e.get('outcome')):
            continue
        submitted = s.get('submitted_teams') or [s['team_unit_ids']]
        owned = set(s['owned_unit_ids'])
        indexes = [s.get('team_index')] if len(submitted) == 1 else list(range(1, len(submitted) + 1))
        if (not s['round_id'] or [t.get('teamIndex') for t in teams[key]] != indexes
                or len(owned) != len(s['owned_unit_ids']) or len(owned) != s['owned_unit_count'] or submitted[-1] != s['team_unit_ids']
                or any(not team or len(set(team)) != len(team) or not set(team) <= owned for team in submitted)
                or [t['teamUnitIds'] for t in teams[key]] != submitted
                or any(t['roundId'] != s['round_id'] for t in teams[key])):
            continue
        selection = e.get('selection')
        action = e.get('afterFailure')
        if action is not None and (e['outcome'] not in ('1', '2') or
                                   action not in ('RETRY', 'RETRY_MULTI', 'REQUEST_REROLL')):
            raise ValueError('invalid Desktop failure action')
        yield DesktopAttempt(n['block_id'], event, key, s['round_id'], tuple(map(tuple, submitted)),
                             DesktopSelection.from_dict(selection) if selection is not None else None, action)
