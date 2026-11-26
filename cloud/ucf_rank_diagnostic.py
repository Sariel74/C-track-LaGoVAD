"""Inspect saved UCF rank metrics and uncertainty without rerunning or selecting a model."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

LABELS = "64b8886b94897c681c4b21fdb46072e1ca4901a1157a3d2fe5077afd304ae1fe"
SCORES = "5e7271614a3fd1480c6188ae25d24481479213f331e36a0b43782aa30e9eb8da"


class Ranking:
    def __init__(self, scores, labels, groups=None):
        order = np.argsort(-scores, kind="stable")
        self.labels = labels[order]
        self.groups = None if groups is None else groups[order]
        curve = scores[order]
        self.ends = np.flatnonzero(np.r_[curve[:-1] != curve[1:], True])

    def metrics(self, multiplicities=None):
        if multiplicities is None:
            weights = np.ones(len(self.labels), dtype=np.int64)
        else:
            weights = multiplicities[self.groups]
        total = np.cumsum(weights)[self.ends]
        tp = np.cumsum(self.labels * weights)[self.ends]
        fp = total - tp
        positive, negative = tp[-1], fp[-1]
        if not positive or not negative:
            raise ValueError("ROC/AP require both label classes")
        auc = np.dot(np.diff(fp, prepend=0), tp + np.r_[0, tp[:-1]]) / (2.0 * positive * negative)
        precision = np.divide(tp, total, out=np.zeros(len(tp)), where=total > 0)
        ap = np.dot(np.diff(tp, prepend=0), precision) / positive
        return {"roc_auc": float(auc), "ap": float(ap), "steps": int(total[-1]), "positive_steps": int(positive)}


def wins(positive, negative):
    negative = np.sort(negative)
    low = np.searchsorted(negative, positive, side="left")
    high = np.searchsorted(negative, positive, side="right")
    return int(np.sum(high + low)), len(positive) * len(negative)


def read_videos(annotation, predictions):
    anno = annotation.read_bytes().replace(b"\r\n", b"\n")
    pred = predictions.read_bytes()
    if sha256(anno).hexdigest() != LABELS or sha256(pred).hexdigest() != SCORES:
        raise ValueError("Expected the exact pinned labels and archived official predictions")
    stored = defaultdict(list)
    for line in pred.splitlines():
        row = json.loads(line)
        seq = stored[row["video"]]
        values = row["anomaly_scores"]
        if row["feature_start"] != len(seq) or len(values) != row["steps"] or not 0 < len(values) <= 512:
            raise ValueError(f"Invalid score block for {row['video']}")
        seq.extend(values)
    annotations = json.loads(anno)
    names = [Path(row["video_path"]).stem for row in annotations]
    if len(stored) != 290 or len(set(names)) != len(names) or stored.keys() != set(names):
        raise ValueError("Expected 290 aligned videos")
    score_groups, target_groups = [], []
    for name, row in zip(names, annotations):
        scores = np.asarray(stored[name], dtype=np.float32)
        target = np.zeros(len(scores), dtype=bool)
        spans = np.rint(np.asarray(row["anomaly_span"], dtype=np.float32) * len(scores)).astype(np.int64)
        for start, stop in spans:
            target[start:stop] = True
        if not np.isfinite(scores).all() or not ((0 <= scores) & (scores <= 1)).all():
            raise ValueError(f"Invalid official scores for {name}")
        score_groups.append(scores)
        target_groups.append(target)
    if sum(map(len, target_groups)) != 138953 or sum(int(x.sum()) for x in target_groups) != 10523:
        raise ValueError("Label alignment differs from the independently audited official result")
    return score_groups, target_groups


def compute(score_groups, target_groups):
    sizes = np.asarray([len(group) for group in score_groups])
    labels = np.concatenate(target_groups)
    scores = np.concatenate(score_groups)
    groups = np.repeat(np.arange(len(sizes)), sizes)
    ranking = Ranking(scores, labels, groups)
    result = {"official_aggregation": ranking.metrics()}
    within = [wins(p[t], p[~t]) for p, t in zip(score_groups, target_groups) if t.any() and not t.all()]
    within_wins, within_pairs = map(sum, zip(*within))
    all_wins, all_pairs = wins(scores[labels], scores[~labels])
    result["pair_decomposition"] = {
        "mixed_videos": len(within), "same_video_pairs": within_pairs,
        "same_video_auc": within_wins / (2 * within_pairs),
        "macro_mixed_video_auc": float(np.mean([won / (2 * n) for won, n in within])),
        "cross_video_pairs": all_pairs - within_pairs,
        "cross_video_auc": (all_wins - within_wins) / (2 * (all_pairs - within_pairs)),
    }
    for label, subset in (("up_to_512_steps", sizes <= 512), ("over_512_steps", sizes > 512)):
        select = subset[groups]
        result[label] = {"videos": int(subset.sum()), **Ranking(scores[select], labels[select]).metrics()}
    rng = np.random.default_rng(7)
    positives = np.flatnonzero([x.any() for x in target_groups])
    negatives = np.flatnonzero([not x.any() for x in target_groups])
    repeats = 400
    roc, ap = [], []
    for _ in range(repeats):
        ids = np.r_[rng.choice(positives, len(positives)), rng.choice(negatives, len(negatives))]
        measured = ranking.metrics(np.bincount(ids, minlength=len(sizes)))
        roc.append(measured["roc_auc"])
        ap.append(measured["ap"])
    result["stratified_video_bootstrap"] = {
        "replicates": repeats, "seed": 7, "confidence_level": 0.95,
        "roc_auc_interval": np.quantile(roc, [0.025, 0.975]).tolist(),
        "ap_interval": np.quantile(ap, [0.025, 0.975]).tolist(),
    }
    if abs(result["official_aggregation"]["roc_auc"] - 0.8083433509) > 1e-7:
        raise ValueError("Offline rank computation disagrees with the pinned official run")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("annotation", type=Path)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    scores, target = read_videos(args.annotation, args.predictions)
    report = {"annotation_sha256": LABELS, "prediction_sha256": SCORES, **compute(scores, target)}
    content = json.dumps(report, indent=2, allow_nan=False) + "\n"
    with args.output.open("x", encoding="utf-8") as stream:
        stream.write(content)
    print(content, end="")


if __name__ == "__main__":
    main()
