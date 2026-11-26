"""C-track frame AUC and per-ground-truth best-match interval scoring."""
import argparse
import json
from pathlib import Path

import numpy as np

IOU_THRESHOLDS = (0.1, 0.2, 0.3, 0.4, 0.5)


def mask(count, intervals):
    result = np.zeros(count, dtype=bool)
    for start, end in intervals:
        if not 0 <= start < end <= count:
            raise ValueError(f"Invalid half-open frame interval {(start, end)} for {count} frames")
        result[start:end] = True
    return result


def frame_index(centers, count):
    centers = np.asarray(centers)
    if (len(centers) == 0 or not np.issubdtype(centers.dtype, np.integer)
            or not 0 <= centers[0] <= centers[-1] < count or np.any(np.diff(centers) <= 0)):
        raise ValueError("Expected unique, increasing original-frame centers")
    return np.searchsorted((centers[1:] + centers[:-1]) / 2, np.arange(count), side="right")


def spans(active):
    bounds = np.flatnonzero(np.diff(np.r_[0, active, 0].astype(np.int8)))
    return [[int(a), int(b)] for a, b in zip(bounds[::2], bounds[1::2])]


def decoder(scores, threshold, min_frames=1, low_ratio=1.0, gap_frames=0):
    # Work on the score scale centered at the selected high threshold.
    low = threshold - (1 - low_ratio) * np.std(scores)
    active = scores >= low
    if gap_frames:
        for start, stop in spans(~active):
            if start > 0 and stop < len(active) and stop - start <= gap_frames:
                active[start:stop] = True
    return [[start, stop] for start, stop in spans(active)
            if stop - start >= min_frames and np.max(scores[start:stop]) >= threshold]


def counts(expected, actual, thresholds=IOU_THRESHOLDS):
    # Each GT interval selects its highest-IoU prediction. An unmatched prediction is FP.
    # The statement does not require exclusivity when GT intervals share the same best prediction.
    hits = []
    for start, stop in expected:
        best = (0.0, -1)
        for idx, (left, right) in enumerate(actual):
            overlap = max(0, min(stop, right) - max(start, left))
            iou = overlap / (stop - start + right - left - overlap)
            if iou > best[0]:
                best = (iou, idx)
        hits.append(best)
    return [(sum(iou >= t for iou, _ in hits), len(actual)-len({i for iou,i in hits if iou >= t}),
             sum(iou < t for iou, _ in hits)) for t in thresholds]


def frame_metrics(scores, target):
    if not np.isfinite(scores).all():
        raise ValueError("Non-finite frame score")
    order = np.argsort(-scores, kind="stable")
    sorted_scores = scores[order]
    ends = np.flatnonzero(np.r_[sorted_scores[:-1] != sorted_scores[1:], True])
    tp = np.cumsum(target[order], dtype=np.int64)[ends]
    fp = ends + 1 - tp
    if tp[-1] == 0 or fp[-1] == 0:
        return {"roc_auc": None, "ap": None, "pr_auc": None, "positive_frames": int(tp[-1]), "frames": len(scores)}
    auc = np.dot(np.diff(fp, prepend=0), tp + np.r_[0, tp[:-1]]) / (2.0 * tp[-1] * fp[-1])
    precision = tp / (ends + 1)
    prev = np.r_[1.0, precision[:-1]]
    increment = np.diff(tp, prepend=0) / tp[-1]
    ap = np.dot(increment, precision)
    pr_auc = np.dot(increment, (precision + prev) / 2)
    return {"roc_auc": float(auc), "ap": float(ap), "pr_auc": float(pr_auc), "positive_frames": int(tp[-1]), "frames": len(scores)}


def interval_metrics(rows, predicted):
    total = np.zeros((len(IOU_THRESHOLDS), 3), dtype=int)
    absent = alarms = 0
    for row, guess in zip(rows, predicted, strict=True):
        total += counts(row["intervals"], guess)
        if not row["intervals"]:
            absent += 1
            alarms += bool(guess)
    ious = {}
    for t, (tp, fp, fn) in zip(IOU_THRESHOLDS, total, strict=True):
        tp, fp, fn = int(tp), int(fp), int(fn)
        ious[str(t)] = dict(tp=tp, fp=fp, fn=fn, precision=tp/max(1,tp+fp), recall=tp/max(1,tp+fn),
                            f1=2*tp/max(1,2*tp+fp+fn))
    return dict(iou=ious, mf1=float(np.mean([row["f1"] for row in ious.values()])),
                negative_queries=absent, false_alarm_queries=alarms, false_alarm_rate=alarms/absent if absent else None)


def evaluate(rows, scores, predicted):
    if not rows or len(scores) != len(rows) or len(predicted) != len(rows):
        raise ValueError("Exactly one continuous score array and interval list are required per query")
    target = [mask(len(s), row["intervals"]) for row,s in zip(rows, scores)]
    for s, row, guess in zip(scores, rows, predicted):
        if s.ndim != 1 or len(s) != row["frame_count"]:
            raise ValueError(f"Score length mismatch for {row['id']}")
        mask(len(s), guess)
    frames = frame_metrics(np.concatenate(scores), np.concatenate(target))
    ranked = interval_metrics(rows, predicted)
    by_video = {}
    for row,s in zip(rows,scores):
        by_video.setdefault(row["id"], []).append((float(np.max(s)), bool(row["intervals"])))
    hits = clips = 0
    for values in by_video.values():
        if any(y for _,y in values) and any(not y for _,y in values):
            clips += 1
            p = max(s for s,y in values if y)
            n = max(s for s,y in values if not y)
            hits += (1 if p > n else 0.5 if p == n else 0)
    return dict(**frames, **ranked, score=None if frames["roc_auc"] is None else (frames["roc_auc"] + ranked["mf1"])/2,
                query_choice_accuracy=hits/clips if clips else None, query_choice_videos=clips)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path, help="JSONL output of phase2/run.py")
    parser.add_argument("frame_scores", type=Path, help="NPZ paired with the JSONL")
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.predictions.read_text(encoding="utf-8").splitlines() if line]
    with np.load(args.frame_scores, allow_pickle=False) as arrays:
        curves = [arrays[row["key"]] for row in rows]
    print(json.dumps(evaluate(rows, curves, [row["predicted"] for row in rows]), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
