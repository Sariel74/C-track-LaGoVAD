"""Audit the pinned VadCLIP roster against the completed LaGoVAD UCF roster."""
import argparse
from collections import Counter
import csv
from hashlib import file_digest
import json
from pathlib import Path
import re

import numpy as np

VADCLIP_REVISION = "c41067f07d252efcda18008bea367886070c33b0"
VADCLIP_LIST = "d621f4ccfb3e26274d215ad53b83fd1f596bb7e9f85cde69e01399db3da97c7f"
VADCLIP_GT = "c6448801e0f73d19adf82506cd58d60a90c4f0913e49dcc1ad1d677ee12d6301"


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def csv_rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def audit(vadclip_list, vadclip_gt, lagovad_list):
    if digest(vadclip_list) != VADCLIP_LIST or digest(vadclip_gt) != VADCLIP_GT:
        raise ValueError(f"Expected files from VadCLIP {VADCLIP_REVISION}")
    rows = csv_rows(vadclip_list)
    stems = [Path(row["path"]).stem for row in rows]
    names = [re.sub(r"__\d+$", "", stem) for stem in stems]
    gt = np.load(vadclip_gt, allow_pickle=False)
    expected = csv_rows(lagovad_list)
    ids = [row["video"] for row in expected]
    if not (len(names) == len(ids) == len(set(names)) == 290 and set(names) == set(ids)):
        raise ValueError("Expected 290 identical official video IDs")
    if gt.ndim != 1 or set(np.unique(gt)) != {0.0, 1.0}:
        raise ValueError("Expected the author's flat binary labels")
    positive = {row["video"]: int(row["labeled_positive_steps"]) > 0 for row in expected}
    binary_match = sum(positive[name] == (row["label"] != "Normal") for name, row in zip(names, rows))
    if binary_match != 290:
        raise ValueError("Video-level binary labels differ")
    lengths = [int(row["decoded_frames"]) for row in expected]
    return {
        "revision": VADCLIP_REVISION, "test_list_sha256": VADCLIP_LIST, "test_ground_truth_sha256": VADCLIP_GT,
        "total": len(names), "unique": len(set(names)), "matching": 290,
        "binary_video_label_matching": binary_match,
        "order_matching_positions": sum(i == j for i, j in zip(ids, names)),
        "normal": sum(row["label"] == "Normal" for row in rows),
        "gt_shape": list(gt.shape), "gt_dtype": str(gt.dtype),
        "gt_values": {str(k): int(v) for k, v in zip(*np.unique(gt, return_counts=True))},
        "lagovad_decoded_frames": sum(lengths),
        "floor_16_frames": sum(n // 16 * 16 for n in lengths),
        "ceil_16_frames": sum((n + 15) // 16 * 16 for n in lengths),
        "list_feature_suffix_counts": dict(Counter(re.search(r"__\d+$", stem).group(0) for stem in stems)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("vadclip_list", type=Path)
    parser.add_argument("vadclip_gt", type=Path)
    parser.add_argument("lagovad_list", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.vadclip_list, args.vadclip_gt, args.lagovad_list), indent=2))


if __name__ == "__main__":
    main()
