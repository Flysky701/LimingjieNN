"""CPU-only descriptive R3 audit of first recorded single-team actions."""
import hashlib
import json
import math
from pathlib import Path

from labyrinth_nn.catalog.schema import FeatureCatalog
from labyrinth_nn.data.dataset import build_vocab_maps
from labyrinth_nn.env.run_env import MapReplayEpisode
if __package__:
    from .audit_desktop_replays import pwin_coverage
else:
    from audit_desktop_replays import pwin_coverage

LOCK = '3a5ee50d4d3f1b5958dc90e08277c62510b4109b9eddb8ab0aadd090b8e9fcde'


def calibrate(probs, bucket, calibration):
    if len(probs) != 3 or not all(0 <= x <= 1 for x in probs) or abs(sum(probs) - 1) > 1e-5:
        raise ValueError('invalid outcome probabilities')
    params = calibration['buckets'].get(bucket, calibration['global'])
    tiny = 2.0 ** -126
    odds = math.log(max(probs[0], tiny)) - math.log(max(sum(probs[1:]), tiny))
    return 1 / (1 + math.exp(-odds / params['temperature'] - params['bias']))


def summary(groups):
    """Action-weighted means, with delete-one-episode sensitivity, not a confidence interval."""
    n = sum(map(len, groups))
    if len(groups) < 2 or not all(groups):
        raise ValueError('need at least two nonempty episodes')
    result = dict(actions=n, episodes=len(groups), wins=sum(y for g in groups for p, y in g))
    for name, fn in [('pwin', lambda p, y: p), ('bias', lambda p, y: p-y),
                     ('mae', lambda p, y: abs(p-y)), ('brier', lambda p, y: (p-y)**2)]:
        sums = [math.fsum(fn(p, y) for p, y in group) for group in groups]
        total = math.fsum(sums)
        loo = [(total-s)/(n-len(g)) for s, g in zip(sums, groups)]
        result[name] = [total/n, min(loo), max(loo)]
    return result


def load_checked(pack):
    import numpy as np
    import onnxruntime as ort

    lock = (pack/'SHA256SUMS.txt').read_bytes()
    if hashlib.sha256(lock).hexdigest() != LOCK:
        raise ValueError('wrong release lock')
    for line in lock.decode().splitlines():
        h, name = line.split()
        if hashlib.sha256((pack/name).read_bytes()).hexdigest() != h:
            raise ValueError('release checksum mismatch')
    cal = json.loads((pack/'manifest.json').read_bytes())['tower_b']['bucket_calibration']
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = opt.inter_op_num_threads = 1
    sessions = [ort.InferenceSession(str(pack/(k+'.onnx')), opt, providers=['CPUExecutionProvider'])
                for k in ('tower_a', 'tower_b')]
    types = {'tensor(float)': np.float32, 'tensor(int64)': np.int64, 'tensor(bool)': np.bool_}

    def forward(row):
        out = {}
        for session in sessions:
            inputs = {i.name: out[i.name] if i.name in out else np.asarray([row[i.name]], dtype=types[i.type])
                      for i in session.get_inputs()}
            values = session.run(None, inputs)
            if not all(np.isfinite(v).all() for v in values):
                raise ValueError('nonfinite R3 output')
            out.update((i.name, v) for i, v in zip(session.get_outputs(), values))
        return out

    error = 0.
    for case in json.loads((pack/'golden_io.json').read_bytes())['cases']:
        row = {k: v[0] for t in ('tower_a', 'tower_b') for k, v in case[t]['inputs'].items()
               if k not in case['tower_a']['outputs']}
        out = forward(row)
        for tower in ('tower_a', 'tower_b'):
            for k, ref in case[tower]['outputs'].items():
                if out[k].shape != np.shape(ref):
                    raise ValueError('golden shape mismatch')
                error = max(error, float(np.abs(out[k].astype(float) - ref).max()))
    if error >= 1e-4:
        raise ValueError('R3 golden mismatch')
    return sessions, cal, forward, error


def evaluate(groups, pack):
    import numpy as np
    import onnxruntime as ort

    _, cal, forward, error = load_checked(pack)
    scored = []
    for group in groups:
        scored.append([])
        for features, bucket, label in group:
            probs = forward(features)['outcome_probs'][0].tolist()
            scored[-1].append((calibrate(probs, bucket, cal), label))
    return dict(ort=ort.__version__, numpy=np.__version__, golden_max_abs_diff=error, **summary(scored))


def main():
    pack = Path('models/r3_v3_a128_b128_dist4_s45')
    catalog = FeatureCatalog.load(pack/'feature_pack.json')
    vocab = build_vocab_maps(catalog)
    groups = []
    seen = set()
    with Path('replays.jsonl').open(encoding='utf-8-sig') as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            episode = MapReplayEpisode.from_dict(row)
            if not episode.episode_id or episode.episode_id in seen:
                raise ValueError('missing or duplicate episode')
            seen.add(episode.episode_id)
            selected = []
            pwin_coverage(row, episode, catalog, vocab, selected=selected)
            if selected:
                groups.append(selected)
    print(json.dumps(evaluate(groups, pack), allow_nan=False))


if __name__ == '__main__':
    main()
