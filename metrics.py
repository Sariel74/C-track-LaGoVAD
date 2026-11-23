import json
import random
from pathlib import Path

import numpy as np

from data import model_query


def grouped_folds(groups, queries, labels, n=4):
    rng = random.Random(447)
    category = {v: model_query(q, {}) if (v, q) in labels else 'negative' for v, q in queries.items()}
    cats = sorted(set(category.values()))
    best = None
    for _ in range(500):
        order = groups.copy()
        rng.shuffle(order)
        order.sort(key=len, reverse=True)
        folds = [[] for _ in range(n)]
        for group in order:
            def penalty(fold):
                return len(fold) * 2 + sum(category[a] == category[b] for a in fold for b in group)
            idx = min(range(n), key=lambda i: penalty(folds[i]))
            folds[idx].extend(group)
        cost = sum((len(f) - len(queries) / n) ** 2 for f in folds)
        for cat in cats:
            ideal = sum(c == cat for c in category.values()) / n
            cost += 2 * sum((sum(category[v] == cat for v in f) - ideal) ** 2 for f in folds)
        if best is None or cost < best[0]:
            best = cost, folds
    folds = best[1]
    assert sorted(v for f in folds for v in f) == sorted(queries)
    assert all(folds)
    return folds


def runs(mask):
    changes = np.flatnonzero(np.diff(np.pad(mask, 1).astype(np.int8)))
    return zip(changes[::2], changes[1::2])


def intervals_from_mask(mask, record):
    centers = record['centers']
    def boundary(i):
        if i == 0:
            return 0
        if i == len(centers):
            return record['frame_count']
        return (centers[i - 1] + centers[i]) // 2 + 1
    return [(boundary(start), boundary(stop) - 1) for start, stop in runs(mask)]


def decode(curve, record, policy):
    threshold = policy['threshold']
    if policy['decoder'] in ('multiscale', 'adaptive'):
        curve = curve - policy.get('background', 0) * np.median(curve)
    if policy['decoder'] == 'threshold':
        return intervals_from_mask(curve >= threshold, record)
    scores = curve
    radius = policy['smooth']
    if radius:
        scores = np.convolve(np.pad(scores, radius, mode='edge'), np.ones(2 * radius + 1) / (2 * radius + 1), mode='valid')
    active = scores >= threshold - policy['extension']
    if policy['gap']:
        for start, stop in runs(~active):
            if start and stop < len(active) and stop - start <= policy['gap']:
                active[start:stop] = True
    mask = np.zeros(len(scores), dtype=bool)
    floor = np.median(scores)
    for start, stop in runs(active):
        peak = scores[start:stop].max()
        if stop - start >= policy['minimum'] and peak >= threshold and peak - floor >= policy['prominence']:
            mask[start:stop] = True
    intervals = intervals_from_mask(mask, record)
    start_shift = round(policy.get('start_shift_seconds', 0) * record['fps'])
    end_shift = round(policy.get('end_shift_seconds', 0) * record['fps'])
    if not (start_shift or end_shift):
        return intervals
    shifted = []
    for start, end in intervals:
        start = max(0, start + start_shift)
        end = min(record['frame_count'] - 1, end + end_shift)
        if start <= end:
            if shifted and start <= shifted[-1][1] + 1:
                shifted[-1] = (shifted[-1][0], max(shifted[-1][1], end))
            else:
                shifted.append((start, end))
    return shifted


def predict(curves_by_query, records, policy):
    return {k: decode(c, records[k[0]], policy) for k, c in curves_by_query.items()}


def metric_key(metrics):
    return metrics['f1'], -metrics['negative_queries_with_predictions'], metrics['recall']


def write_predictions(path, predictions):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(''.join(f'{v} {a} {b} {q}\n' for (v, q), spans in predictions.items() for a, b in spans),
                    encoding='utf-8')


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def load_map(path):
    if not path:
        return {}
    result = json.loads(Path(path).read_text(encoding='utf-8-sig'))
    if not isinstance(result, dict) or any(
        not isinstance(key, str) or not isinstance(value, str) or not value.strip()
        for key, value in result.items()
    ):
        raise ValueError('--query-map 应是中文原指令到英文描述的 JSON 对象。')
    return result
