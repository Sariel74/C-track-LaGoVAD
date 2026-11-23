"""Tune LaGoVAD adaptations on development data, then score a held-out split."""
import argparse
import itertools
import json
import time
from pathlib import Path

import numpy as np
import torch

from data import evaluate, read_queries, read_intervals, video_groups
from metrics import grouped_folds, predict, write_predictions, metric_key, write_json


def load_records(folder, queries):
    records = {}
    for v in queries:
        with np.load(folder / f'{v}.npz') as data:
            records[v] = dict(data)
        records[v]['centers'] = records[v]['centers'].tolist()
        records[v]['fps'] = float(records[v]['fps'])
        records[v]['frame_count'] = int(records[v]['frame_count'])
    return records


def inputs(d):
    original_bin = d['official_bin']
    original_sim = d['official_sim'][:, 0]
    paired_margin = d['paired_sim'][:, 0] - d['paired_sim'][:, 1]
    expanded_sim = d['expanded_sim'][:, :2].mean(1)
    expanded_margin = expanded_sim - d['expanded_sim'][:, 2]
    return np.stack((original_bin, original_sim, paired_margin, expanded_margin,
                     d['paired_bin'], d['expanded_bin'], expanded_sim), axis=1)


def fit(ids, records, queries, labels):
    data, target, weights = [], [], []
    for v in ids:
        d = records[v]
        center = np.asarray(d['centers'])
        y = np.zeros(len(center), dtype=bool)
        for start, end in labels.get((v, queries[v]), []):
            y |= (center >= start) & (center <= end)
        data.append(inputs(d))
        target.append(y)
        weights.append(np.full(len(center), 1 / np.sqrt(len(center))))
    x = torch.tensor(np.concatenate(data), dtype=torch.float32)
    y = torch.tensor(np.concatenate(target), dtype=torch.float32)
    w = torch.tensor(np.concatenate(weights), dtype=torch.float32)
    offset = x.mean(0)
    scale = x.std(0).clamp_min(1e-4)
    x = (x - offset) / scale
    # Balance frame-level foreground/background while tempering the effect of video duration.
    positives = w[y == 1].sum().clamp_min(1e-6)
    negatives = w[y == 0].sum().clamp_min(1e-6)
    w = w * torch.where(y == 1, 1 / positives, 1 / negatives)
    theta = torch.zeros(x.shape[1], requires_grad=True)
    optim = torch.optim.LBFGS([theta], max_iter=35, line_search_fn='strong_wolfe')
    def closure():
        optim.zero_grad()
        loss = (w * torch.nn.functional.binary_cross_entropy_with_logits(x @ theta, y, reduction='none')).sum()
        loss = loss + 0.08 * theta.square().sum()
        loss.backward()
        return loss
    optim.step(closure)
    return dict(offset=offset.tolist(), scale=scale.tolist(), weight=theta.detach().tolist())


def combine(d, kind, learned=None):
    x = inputs(d)
    if kind == 'official':
        return x[:, 0]
    if kind == 'similarity':
        return x[:, 1]
    if kind == 'combine':
        return x[:, 1] + 0.25 * np.tanh(x[:, 0])
    if kind == 'paired':
        return x[:, 2]
    if kind == 'expanded':
        return x[:, 3]
    if kind in ('gate25', 'gate50', 'gate75'):
        visual = int(kind[-2:]) / 100
        return visual * d['expanded_visual'] + (1 - visual) * d['expanded_fused']
    if kind == 'learned':
        return ((x - learned['offset']) / learned['scale']) @ learned['weight']
    raise ValueError(kind)


def choose(scores, records, q, y, decoder):
    grid = np.unique(np.quantile(np.concatenate(list(scores.values())), np.linspace(0.03, 0.998, 30)))
    best = None
    settings = [(0, 0, 0, 1)]
    if decoder != 'threshold':
        settings = list(itertools.product((0, 1, 3), (0, 0.08, 0.25), (0, 1), (1, 2)))
    for smooth, extension, gap, minimum in settings:
        for threshold in grid:
            policy = dict(decoder=decoder, smooth=smooth, extension=extension,
                          gap=gap, minimum=minimum, prominence=0, threshold=float(threshold))
            prediction = predict(scores, records, policy)
            m = evaluate(q, y, prediction)
            rank = metric_key(m)
            if best is None or rank > best[0]:
                best = rank, policy, m, prediction
    return best[1:]


def main(a):
    a.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    train = read_queries(a.root / 'train/queries.txt')
    test = read_queries(a.root / 'test/queries.txt')
    labels = read_intervals(a.root / 'train/groundtruth.txt')
    records = load_records(a.raw, train)
    folds = grouped_folds(video_groups(a.root / 'train', train), train, labels)
    write_json(a.out / 'folds.json', folds)
    fitted = fit(list(train), records, train, labels)
    oof = {}
    for fold in folds:
        w = fit([v for v in train if v not in fold], records, train, labels)
        oof.update({(v, train[v]): combine(records[v], 'learned', w) for v in fold})
    # All variants and post-processing decisions use only the 40 development videos.
    variants = [
        ('官方文本条件异常分', 'official', 'threshold'),
        ('官方文本匹配分', 'similarity', 'threshold'),
        ('匹配分与异常分融合', 'combine', 'threshold'),
        ('异常与正常描述对照', 'paired', 'threshold'),
        ('双描述与正常场景对照', 'expanded', 'threshold'),
        ('文本匹配加时序去碎片', 'similarity', 'hysteresis'),
        ('双描述加时序去碎片', 'expanded', 'hysteresis'),
        ('训练轻量校准层', 'learned', 'threshold'),
        ('校准层加时序去碎片', 'learned', 'hysteresis'),
        ('官方异常分加时序去碎片', 'official', 'hysteresis'),
        ('融合分加时序去碎片', 'combine', 'hysteresis'),
        ('官方检测头改动：视觉权重 25%', 'gate25', 'hysteresis'),
        ('官方检测头改动：视觉权重 50%', 'gate50', 'hysteresis'),
        ('官方检测头改动：视觉权重 75%', 'gate75', 'hysteresis'),
    ]
    rows = []
    curves_by_kind = {}
    for idx, (name, kind, decoder) in enumerate(variants):
        if kind not in curves_by_kind:
            curves_by_kind[kind] = oof if kind == 'learned' else {
                (v, q): combine(records[v], kind) for v, q in train.items()
            }
        p, m, predictions = choose(curves_by_kind[kind], records, train, labels, decoder)
        row = dict(id=idx, name=name, kind=kind, policy=p, development=m)
        rows.append(row)
        write_predictions(a.out / f'round_{idx}_40.txt', predictions)
        print(idx, name, f"dev={m['f1']:.4f}", flush=True)
    winner = max(rows, key=lambda x: metric_key(x['development']))
    misses = 0
    initial_count = len(rows)
    for idx in range(len(rows), len(rows) + 6):
        parent = winner
        scale = 0.14 if idx % 2 else 0.045
        base = parent['policy']
        current = None
        for dt, e, smooth, gap in itertools.product(
            (-scale, 0, scale), (0, -scale, scale),
            sorted({base['smooth'], max(0, base['smooth']-1), base['smooth']+1}),
            sorted({base['gap'], max(0, base['gap']-1), base['gap']+1}),
        ):
            policy = dict(base, decoder='hysteresis',
                          threshold=base['threshold'] + dt,
                          extension=max(0, base['extension'] + e), smooth=smooth, gap=gap)
            prediction = predict(curves_by_kind[parent['kind']], records, policy)
            m = evaluate(train, labels, prediction)
            rank = metric_key(m), -abs(dt)-abs(e), -abs(smooth-base['smooth'])-abs(gap-base['gap'])
            if current is None or rank > current[0]:
                current = rank, policy, m, prediction
        _, policy, m, prediction = current
        row = dict(id=idx, name=f'局部区间参数复查 {idx-initial_count+1}', kind=parent['kind'], policy=policy, development=m)
        rows.append(row)
        write_predictions(a.out / f'round_{idx}_40.txt', prediction)
        print(idx, row['name'], f"dev={m['f1']:.4f}", flush=True)
        if metric_key(m) > metric_key(winner['development']):
            winner, misses = row, 0
        else:
            misses += 1
            if misses == 2:
                break
    write_json(a.out / 'selection.json', dict(selected=winner['id'], trials=rows, learned=fitted))
    if a.wait_for_scores:
        deadline = time.monotonic() + 1200
        while not all((a.raw / f'{video}.npz').is_file() for video in test):
            if time.monotonic() >= deadline:
                raise TimeoutError('115 段原始分数尚未全部生成。')
            time.sleep(2)
        time.sleep(1)
    records = load_records(a.raw, test)
    labels = read_intervals(a.root / 'test_key/groundtruth.txt')
    unseen = {v: q for v, q in test.items() if '爆炸' in q or '骚乱' in q}
    for row in rows:
        scores = {(v, q): combine(records[v], row['kind'], fitted) for v, q in test.items()}
        p = predict(scores, records, row['policy'])
        row['test'] = evaluate(test, labels, p)
        row['unseen'] = evaluate(unseen, {k: v for k,v in labels.items() if k[0] in unseen},
                                 {k: v for k,v in p.items() if k[0] in unseen})
        print(row['id'], f"test={row['test']['f1']:.4f}", flush=True)
        write_predictions(a.out / f"round_{row['id']}_75.txt", p)
    write_json(a.out / 'results.json', dict(selected=winner['id'], trials=rows, learned=fitted,
                                            train_count=len(train), test_count=len(test), stagnant_sweeps=misses))


if __name__ == '__main__':
    p=argparse.ArgumentParser()
    for name in ('root','raw','out'):
        p.add_argument(f'--{name}', type=Path, required=True)
    p.add_argument('--wait-for-scores', action='store_true')
    main(p.parse_args())
