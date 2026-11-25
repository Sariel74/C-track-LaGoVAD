"""Stage only pinned UCF-Crime test videos from approved archives or folders."""
import argparse
import json
import shutil
from collections import Counter, defaultdict
from contextlib import ExitStack
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

from workspace import ROOT
ANNOTATION = Path("other_datasets/ucf_test_anno.json")


def read_split():
    records = json.loads((ROOT / "data" / ANNOTATION).read_text(encoding="utf-8"))
    counts = (len(records), len({r["video_path"] for r in records}),
              len({r["path"] for r in records}), sum(bool(r["anomaly_span"]) for r in records))
    if counts != (290, 290, 290, 140):
        raise ValueError(f"Unexpected author split: {counts}")
    return records


def is_action_recognition_copy(path):
    return any(part.lower() in {'normal_videos_event', 'z_normal_videos_event', 'normal_videos_for_event_recognition'} for part in path.parts[:-1])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--source", nargs="+", type=Path, required=True)
    parser.add_argument("--inventory-only", action="store_true")
    args = parser.parse_args()
    records = read_split()
    requested = {Path(r["video_path"]).name: r["video_path"] for r in records}
    matches = defaultdict(list)

    with ExitStack() as stack:
        for source in args.source:
            if source.is_dir():
                for path in source.rglob("*.mp4"):
                    if path.name in requested and not is_action_recognition_copy(path):
                        matches[path.name].append((path, None, path.stat().st_size))
            elif source.is_file() and source.suffix.lower() == ".zip":
                archive = stack.enter_context(ZipFile(source))
                for member in archive.infolist():
                    name = PurePosixPath(member.filename).name
                    if not member.is_dir() and name in requested and not is_action_recognition_copy(PurePosixPath(member.filename)):
                        matches[name].append((archive, member, member.file_size))
            else:
                parser.error(f"Expected a ZIP or directory: {source}")
        missing = sorted(set(requested) - matches.keys())
        ambiguous = sorted(name for name in matches if len(matches[name]) != 1)
        if missing or ambiguous:
            raise SystemExit(f"Missing ({len(missing)}): {missing}\nAmbiguous ({len(ambiguous)}): {ambiguous}")
        size = sum(entries[0][2] for entries in matches.values())
        print(f"Matched 290 official test filenames, {size} bytes uncompressed")
        print(Counter(record["class_name"] for record in records))
        if args.inventory_only:
            return

        for name, destination in requested.items():
            target = args.data_root / destination
            if target.exists():
                raise SystemExit(f"Target exists. Choose a new staging directory: {target}")
        for name, destination in requested.items():
            owner, member, expected_size = matches[name][0]
            target = args.data_root / destination
            target.parent.mkdir(parents=True, exist_ok=True)
            partial = target.with_suffix(".mp4.partial")
            with (owner.open(member) if member else owner.open("rb")) as source, partial.open("xb") as output:
                shutil.copyfileobj(source, output)
            if partial.stat().st_size != expected_size:
                raise OSError(f"Incorrect extracted size: {partial}")
            partial.rename(target)
        shutil.copyfile(ROOT / "data" / ANNOTATION, args.data_root / ANNOTATION)


if __name__ == "__main__":
    main()
