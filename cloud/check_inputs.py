"""Validate the pinned split and record exact inputs before official evaluation."""
import argparse
import csv
import json
from hashlib import file_digest
from pathlib import Path

from stage_ucf import ANNOTATION, ROOT, read_split


def sha256(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["videos", "features"])
    parser.add_argument("data_root", type=Path)
    parser.add_argument("manifest", type=Path)
    args = parser.parse_args()
    ann = args.data_root / ANNOTATION
    if sha256(ann) != sha256(ROOT / "data" / ANNOTATION):
        raise SystemExit("The UCF annotation file differs from the pinned author copy")
    records = read_split()
    video_dir = args.data_root / "other_datasets/ucf_videos"
    expected = {args.data_root / r["video_path"] for r in records}
    extra = set(video_dir.glob("*.mp4")) - expected
    if extra:
        raise SystemExit(f"Video directory contains unlisted MP4s: {sorted(extra)}")
    rows = []
    for record in records:
        video = args.data_root / record["video_path"]
        if not video.is_file() or video.stat().st_size == 0:
            raise SystemExit(f"Missing or empty video: {video}")
        row = {"video": record["video_path"], "bytes": video.stat().st_size, "sha256": sha256(video),
               "class": record["class_name"], "anomaly_span": json.dumps(record["anomaly_span"])}
        if args.stage == "features":
            import numpy as np
            feature = args.data_root / record["path"]
            array = np.load(feature, mmap_mode="r", allow_pickle=False)
            if array.ndim != 2 or not len(array) or array.shape[1] != 512 or array.dtype != np.float16:
                raise SystemExit(f"Unexpected CLIP feature shape or dtype: {feature} {array.shape} {array.dtype}")
            if not np.isfinite(array).all():
                raise SystemExit(f"Nonfinite CLIP features: {feature}")
            row.update(feature=record["path"], feature_steps=len(array), feature_dtype=str(array.dtype),
                       feature_sha256=sha256(feature))
        rows.append(row)
    with args.manifest.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print(f"Verified {len(rows)} {args.stage} against the pinned author split")


if __name__ == "__main__":
    main()
