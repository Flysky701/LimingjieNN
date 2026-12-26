"""Conditional NN recommendations from pre-entry inventory. Output aggregates only."""
from collections import Counter
from dataclasses import replace
import json
from pathlib import Path

from labyrinth_nn.catalog.schema import FeatureCatalog, GLOBAL_FEAT_NAMES
from labyrinth_nn.data.dataset import build_vocab_maps, featurize_sample, team_features
from labyrinth_nn.env.run_env import MapReplayEpisode, _desktop_unit_id


def at_entry(row):
    owned, relics, snapshots = set(), [], {}
    for e in row['ledger_entries']:
        if e['kind'] in ('UNIT', 'RELIC') and not e.get('itemId'):
            break  # Later entry snapshots no longer have a fully identified prefix.
        if e['kind'] == 'NODE_ENTERED':
            snapshots.setdefault(e['blockId'], (frozenset(owned), sorted(relics)))
        elif e['kind'] == 'UNIT':
            owned.add(_desktop_unit_id(e['itemId']))
        elif e['kind'] == 'RELIC':
            relics.append(int(e['itemId']))
    return snapshots


def blind(sample, snapshot):
    if not snapshot or snapshot != (set(sample.owned_unit_ids), sorted(sample.relic_ids)):
        return None
    # featurize_sample puts the active team first. Remove it before encoding the roster.
    return replace(sample, owned_unit_ids=sorted(snapshot[0]), team_unit_ids=[], runs=[],
                   outcome_counts=[0, 0, 0], mean_damage_ratio=0, mean_win_rem_time=None,
                   sample_id='', round_id='', context_id='')


class R3Search:
    def __init__(self, catalog, sessions, calibration):
        self.catalog, self.sessions, self.calibration = catalog, sessions, calibration
        self.maps = build_vocab_maps(catalog)

    def recommend(self, sample):
        from local_diag_recall_vs_scoring import run_onnx_search
        import numpy as np

        if sample.team_unit_ids or sample.runs or len(sample.owned_unit_ids) < 5:
            raise ValueError('need blind single-team context')
        f = featurize_sample(self.catalog, sample, **self.maps)
        a = self.sessions[0]
        types = {'tensor(float)': np.float32, 'tensor(int64)': np.int64, 'tensor(bool)': np.bool_}
        data = {i.name: np.asarray([f[i.name]], dtype=types[i.type]) for i in a.get_inputs()}
        out = dict(zip([o.name for o in a.get_outputs()], a.run(None, data)))
        if not all(np.isfinite(v).all() for v in out.values()):
            raise ValueError('nonfinite context')
        index = {uid: i for i, uid in enumerate(f['roster_raw_ids']) if uid}
        ctx = dict(roster_index=index, unit_affinity=out['unit_affinity'][0], out=out, sample=sample,
                   gold=f['global_feats'][GLOBAL_FEAT_NAMES.index('alpha_rupee_norm')],
                   owned=f['global_feats'][GLOBAL_FEAT_NAMES.index('owned_unit_count_25_norm')])
        return run_onnx_search(self, ctx, max_candidates=384, beam_size=8, search_rounds=2)

    def score_teams(self, ctx, teams, batch_size=64):
        import numpy as np
        from frozen_desktop_pwin import calibrate

        b = self.sessions[1]
        sample = ctx['sample']
        for start in range(0, len(teams), batch_size):
            rows = []
            for ids in teams[start:start+batch_size]:
                if len(ids) != 5 or len(set(ids)) != 5:
                    raise ValueError('illegal team size')
                row = team_features(self.catalog, ids, sample.relic_ids, ctx['gold'], ctx['owned'])
                row['team_roster_pos'] = [ctx['roster_index'][u] for u in row['team_unit_ids_sorted']]
                rows.append(row)
            feed = {}
            for i in b.get_inputs():
                if i.name in ctx['out']:
                    feed[i.name] = np.repeat(ctx['out'][i.name], len(rows), axis=0)
                else:
                    dtype = {'tensor(float)': np.float32, 'tensor(int64)': np.int64, 'tensor(bool)': np.bool_}
                    feed[i.name] = np.asarray([r[i.name] for r in rows], dtype=dtype[i.type])
            probs, rem = b.run(['outcome_probs', 'win_rem_time'], feed)
            if not np.isfinite(rem).all():
                raise ValueError('nonfinite time estimate')
            for r, p, t in zip(rows, probs, rem):
                ids = r['team_unit_ids_sorted']
                yield dict(team_unit_ids=ids, team_sig=','.join(map(str, sorted(ids))),
                           p_win=calibrate(p.tolist(), sample.bucket, self.calibration), win_rem_time=float(t[0]))


def compare(result, submitted):
    teams = [tuple(t['team_unit_ids']) for t in result['ranked']]
    actual = tuple(submitted)
    return Counter(candidates=len(teams), top_exact=int(teams[0] == actual),
                   top_members=int(set(teams[0]) == set(actual)),
                   pool_exact=int(actual in teams),
                   pool_members=int(any(set(t) == set(actual) for t in teams)))


def audit(rows, search):
    from audit_desktop_replays import pwin_coverage

    total = Counter()
    seen = set()
    for row in rows:
        episode = MapReplayEpisode.from_dict(row)
        if not episode.episode_id or episode.episode_id in seen:
            raise ValueError('missing or duplicate episode')
        seen.add(episode.episode_id)
        selected = []
        pwin_coverage(row, episode, search.catalog, search.maps, selected=selected)
        if not selected:
            continue
        entries = at_entry(row)
        attempts = {a.sample_id: a for a in episode.desktop_attempts if not a.event}
        counts = Counter(a.block_id for a in attempts.values())
        group = Counter()
        for f, _, _ in selected:
            a = attempts[f['sample_id']]
            sample = episode.recorded_sample(a.block_id, a.sample_id, a.round_id, a.teams)
            context = blind(sample, entries.get(a.block_id))
            if context is None or len(context.owned_unit_ids) < 5:
                total['excluded'] += 1
                continue
            result = search.recommend(context)
            match = compare(result, a.teams[0])
            group.update(match)
            group['actions'] += 1
            group['cap_reached'] += result['evaluated_count'] == 384
            group['later_attempt_recorded'] += counts[a.block_id] > 1
            if match['top_exact']:
                group['observed_top_wins'] += sample.runs[0].result == 0
        total.update(group)
        for name in ('actions', 'top_exact', 'top_members', 'pool_exact', 'pool_members'):
            total[name + '_episodes'] += bool(group[name])
    return dict(total)


def main():
    from frozen_desktop_pwin import load_checked
    pack = Path('models/r3_v3_a128_b128_dist4_s45')
    sessions, cal, _, error = load_checked(pack)
    search = R3Search(FeatureCatalog.load(pack/'feature_pack.json'), sessions, cal)
    with Path('replays.jsonl').open(encoding='utf-8-sig') as stream:
        print(json.dumps(dict(golden=error, **audit((json.loads(l) for l in stream if l.strip()), search))))


if __name__ == '__main__':
    main()
