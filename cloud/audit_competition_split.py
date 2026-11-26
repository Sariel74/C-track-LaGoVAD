"""Validate a team-authored, source-grouped C-track video/query manifest."""
import argparse
from collections import Counter
from hashlib import file_digest, sha256
import json
from pathlib import Path
import re

import av


def text(record, key):
    value = record.get(key)
    if not isinstance(value, str) or not value.strip() or value.strip() != value:
        raise ValueError(f"Expected nonempty, trimmed {key}")
    return value


def inspect_video(root, item):
    name = text(item, "file")
    file = (root / name).resolve()
    if Path(name).is_absolute() or not file.is_relative_to(root) or not file.is_file():
        raise ValueError(f"Video must be a real file inside the dataset root: {name}")
    expected = text(item, "sha256")
    with file.open("rb") as stream:
        if not re.fullmatch(r"[a-f0-9]{64}", expected) or file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"Video SHA-256 mismatch: {name}")
    with av.open(str(file)) as container:
        frames = sum(1 for _ in container.decode(video=0))
    if frames == 0:
        raise ValueError(f"No frames decoded: {name}")
    return frames


def check_queries(item, frames):
    records = item.get("queries")
    if not isinstance(records, list) or not records:
        raise ValueError(f"Expected at least one explicit query for {item['id']}")
    counts = Counter()
    seen = set()
    for row in records:
        query = text(row, "text")
        status = row.get("status")
        spans = row.get("intervals")
        if query in seen or status not in ("present", "absent") or not isinstance(spans, list):
            raise ValueError(f"Invalid, repeated or unreviewed query in {item['id']}")
        seen.add(query)
        if bool(spans) != (status == "present"):
            raise ValueError(f"Query status and interval presence disagree in {item['id']}")
        last = 0
        for span in spans:
            if (not isinstance(span, list) or len(span) != 2 or any(type(x) is not int for x in span)
                    or not last <= span[0] < span[1] <= frames):
                raise ValueError(f"Overlapping or out-of-range 0-based [start,end) interval in {item['id']}")
            last = span[1]
        counts[status] += 1
        counts["intervals"] += len(spans)
    return counts


def audit(root, manifest):
    raw = manifest.read_bytes()
    doc = json.loads(raw)
    videos = doc.get("videos")
    if doc.get("schema_version") != 1 or not isinstance(videos, list) or not videos:
        raise ValueError("Expected schema_version 1 and a nonempty video list")
    groups = {}
    seen_ids, seen_hash = set(), set()
    splits = {"dev": Counter(), "holdout": Counter()}
    for item in videos:
        video = text(item, "id")
        group = text(item, "source_id")
        text(item, "permission_note")
        split = item.get("split")
        digest = text(item, "sha256")
        if not re.fullmatch(r"[\w-]+", video) or video in seen_ids or split not in splits:
            raise ValueError(f"Invalid split or repeated ID: {video}")
        if digest in seen_hash:
            raise ValueError(f"Identical media bytes recorded under multiple IDs: {video}")
        if groups.setdefault(group, split) != split:
            raise ValueError(f"Source material appears in both splits: {group}")
        seen_ids.add(video)
        seen_hash.add(digest)
        frames = inspect_video(root, item)
        bucket = splits[split]
        bucket.update(check_queries(item, frames))
        bucket["videos"] += 1
        bucket["decoded_frames"] += frames
    for split, bucket in splits.items():
        if not bucket["present"] or not bucket["absent"]:
            raise ValueError(f"{split} requires reviewed present and absent queries")
        bucket["source_groups"] = sum(value == split for value in groups.values())
    return dict(manifest_sha256=sha256(raw).hexdigest(), splits=splits)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = json.dumps(audit(args.root.resolve(), args.manifest), indent=2) + "\n"
    if args.output:
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(result)
    print(result, end="")


if __name__ == "__main__":
    main()
