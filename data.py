"""Dataset readers and frame-based interval scoring (standard library only)."""

import json
import random
from collections import defaultdict
from pathlib import Path

MOCK_QUERIES = {
    phrase: english
    for phrases, english in (
        (('检测打斗', '找出多人发生肢体冲突的片段'), 'people physically fighting each other'),
        (('检测车辆碰撞', '查找车辆发生撞击的时间段'), 'two vehicles colliding in a traffic accident'),
        (('检测明火', '找出画面里出现明显火焰的片段'), 'visible flames in the scene'),
        (('检测人员摔倒', '找出有人失去平衡后倒下的片段'), 'a person falling to the ground'),
        (('检测爆炸', '找出发生爆炸的片段'), 'an explosion with a sudden blast'),
        (('检测骚乱', '找出发生骚乱的片段'), 'a crowd in a violent public disturbance'),
    )
    for phrase in phrases
}


def model_query(query, overrides):
    if query in overrides:
        return overrides[query]
    if query in MOCK_QUERIES:
        return MOCK_QUERIES[query]
    if not any('\u4e00' <= char <= '\u9fff' for char in query):
        return query
    raise ValueError(f'请为现场中文指令提供完整英文翻译：{query!r}。单视频用 --model-query，批量用 --query-map。')


def read_queries(path):
    queries = {}
    for line in Path(path).read_text(encoding='utf-8-sig').splitlines():
        if not line.strip():
            continue
        video, query = line.split(maxsplit=1)
        if video in queries:
            raise ValueError(f'重复视频 ID：{video}')
        queries[video] = query.strip()
    if not queries:
        raise ValueError(f'空查询文件：{path}')
    return queries


def read_intervals(path):
    result = defaultdict(list)
    for line in Path(path).read_text(encoding='utf-8-sig').splitlines():
        if not line.strip():
            continue
        video, start, end, query = line.split(maxsplit=3)
        start, end = int(start), int(end)
        if start < 0 or end < start:
            raise ValueError(f'无效帧区间：{line}')
        result[video, query.strip()].append((start, end))
    return dict(result)


def video_groups(root, queries):
    groups = defaultdict(list)
    manifest = root / 'manifest.jsonl'
    originals = {}
    if manifest.is_file():
        for line in manifest.read_text(encoding='utf-8').splitlines():
            if not line.strip():
                continue
            entry = json.loads(line)
            original = entry['original']
            if original.startswith(('v=', 'fall__')):
                original = original.split('__')[0] if original.startswith('v=') else original.split('__')[1]
            elif original.startswith('fire__'):
                name = original.lower().split('__', 1)[1]
                original = 'case2' if name.startswith('case2') else 'nasa' if 'nasa' in name else name
            originals[entry['video_id']] = (entry['source'], original)
    for video in queries:
        groups[originals.get(video, video)].append(video)
    return list(groups.values())


def split_videos(root, queries, labels, seed):
    rng = random.Random(seed)
    choices = video_groups(root, queries)
    if len(choices) < 2:
        raise ValueError('至少需要两个不同来源的视频组，以划分训练与验证。')
    target = max(1, round(len(queries) * 0.25))
    best = None
    for _ in range(200):
        rng.shuffle(choices)
        valid = []
        for group in choices[:-1]:
            valid.extend(group)
            if len(valid) >= target:
                break
        train = [video for video in queries if video not in set(valid)]
        counts = lambda videos: sum((v, queries[v]) in labels for v in videos)
        score = (
            int(counts(train) == 0),
            int(counts(valid) == 0) + int(counts(valid) == len(valid)),
            abs(len(valid) - target),
            abs(counts(valid) / len(valid) - counts(queries) / len(queries)),
        )
        if best is None or score < best[0]:
            best = score, train, valid
    if best[0][0] or best[0][1]:
        raise ValueError('当前数据无法划出含正负样本的验证集，并保留训练正样本。')
    return best[1:]


def segments(scores, centers, frame_count, threshold):
    boundaries = [0, *((a + b) // 2 + 1 for a, b in zip(centers, centers[1:])), frame_count]
    result = []
    start = None
    for index, score in enumerate(scores):
        if score >= threshold and start is None:
            start = boundaries[index]
        elif score < threshold and start is not None:
            result.append((start, boundaries[index] - 1))
            start = None
    if start is not None:
        result.append((start, frame_count - 1))
    return result


def evaluate(queries, expected, predicted, iou_threshold=0.5):
    valid = set(queries.items())
    extra = (set(expected) | set(predicted)) - valid
    if extra:
        raise ValueError(f'视频 ID 或查找文本与 queries.txt 不一致：{sorted(extra)[:4]}')
    tp = fp = fn = false_alarm = negatives = 0
    start_errors, end_errors = [], []
    for key in queries.items():
        actual = expected.get(key, [])
        guesses = predicted.get(key, [])
        negatives += not actual
        false_alarm += bool(guesses) and not actual
        edges = []
        for i, (a, b) in enumerate(actual):
            for j, (c, d) in enumerate(guesses):
                overlap = max(0, min(b, d) - max(a, c) + 1)
                iou = overlap / (b - a + d - c + 2 - overlap)
                if iou >= iou_threshold:
                    edges.append((iou, i, j))
        used_a, used_g = set(), set()
        for _, i, j in sorted(edges, reverse=True):
            if i in used_a or j in used_g:
                continue
            used_a.add(i)
            used_g.add(j)
            start_errors.append(abs(actual[i][0] - guesses[j][0]))
            end_errors.append(abs(actual[i][1] - guesses[j][1]))
        tp += len(used_a)
        fp += len(guesses) - len(used_g)
        fn += len(actual) - len(used_a)
    return dict(
        iou_threshold=iou_threshold, tp=tp, fp=fp, fn=fn,
        precision=tp / (tp+fp) if tp+fp else 0.0,
        recall=tp / (tp+fn) if tp+fn else 0.0,
        f1=2*tp / (2*tp+fp+fn) if tp+fp+fn else 0.0,
        negative_queries=negatives, negative_queries_with_predictions=false_alarm,
        start_mae_frames=sum(start_errors) / tp if tp else None,
        end_mae_frames=sum(end_errors) / tp if tp else None,
    )
