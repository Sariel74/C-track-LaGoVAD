"""Prepare the fixed UCF pilot subset or audit a competition development split."""
import argparse
import json
from pathlib import Path
import re

from stage_ucf import ANNOTATION, read_split


def pilot_records():
    records = read_split()
    # Four per group, spread through the pinned manifest. No predictions enter selection.
    groups = [[r for r in records if bool(r["anomaly_span"]) == positive]
              for positive in (False, True)]
    indices = {r["path"] for group in groups for i in (0, 1, 2, 3)
               for r in [group[round(i * (len(group) - 1) / 3)]]}
    return [r for r in records if r["path"] in indices]


def select_pilot(root, source):
    selected = pilot_records()
    if source is None:
        print("\n".join(r["video_path"] for r in selected))
        return
    for record in selected:
        video = source / Path(record["video_path"]).name
        if not video.is_file() or video.stat().st_size == 0:
            raise ValueError(f"Missing or empty pilot video: {video}")
    root.mkdir(parents=True)
    for record in selected:
        target = root / record["video_path"]
        target.parent.mkdir(parents=True, exist_ok=True)
        target.symlink_to((source / target.name).resolve())
    (root / ANNOTATION).write_text(json.dumps(selected, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def read_dev(root):
    queries, truth = {}, {}
    video_dir = root / "videos"
    for line in (root / "queries.txt").read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        video, query = line.split(maxsplit=1)
        if video in queries or not re.fullmatch(r"[\w-]+", video) or "/" in video:
            raise ValueError(f"Invalid or repeated development ID: {video}")
        queries[video] = query.strip()
    if len(queries) != 40:
        raise ValueError(f"Expected exactly 40 development IDs, got {len(queries)}")
    actual_files = {p.name for p in video_dir.glob("*.mp4")}
    if actual_files != {f"{video}.mp4" for video in queries}:
        raise ValueError("Development videos and queries differ")
    for line in (root / "groundtruth.txt").read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        video, start, end, query = line.split(maxsplit=3)
        span = (int(start), int(end))
        if queries.get(video) != query.strip() or not 0 <= span[0] <= span[1]:
            raise ValueError(f"Invalid query or frame span for {video}")
        truth.setdefault(video, []).append(span)
    return queries, truth


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("pilot-list", "pilot-stage", "competition-inventory"))
    parser.add_argument("root", type=Path, nargs="?")
    parser.add_argument("--source", type=Path)
    args = parser.parse_args()
    if args.mode == "pilot-list":
        select_pilot(None, None)
    elif args.mode == "pilot-stage" and args.root and args.source:
        select_pilot(args.root, args.source)
    elif args.mode == "competition-inventory" and args.root:
        queries, truth = read_dev(args.root)
        print(json.dumps({"videos": len(queries), "positive_queries": len(truth),
                          "intervals": sum(map(len, truth.values()))}))
    else:
        parser.error("Supply a development root, or pilot root and --source")


if __name__ == "__main__":
    main()
