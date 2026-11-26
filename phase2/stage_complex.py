"""Stage a fixed object-conditioned ComplexVAD pilot from the publisher ZIP."""
import argparse
from collections import defaultdict
from hashlib import file_digest
import json
from pathlib import Path
import shutil
from zipfile import ZipFile

import av

from merl_index import RangeZip, SIZE, URL

# Fixed before any model inference. ComplexVAD source split is Test for all.
PILOT = (
    ("4236", "fit", "skateboard"), ("4272", "fit", "car"),
    ("4283", "fit", "skateboard"), ("4285", "fit", "car"),
    ("4229", "dev", "skateboard"), ("4238", "dev", "car"),
    ("4287", "holdout", "skateboard"), ("4256", "holdout", "car"),
    ("4218", "holdout", "scooter"), ("4289", "holdout", "scooter"),
)
CLASSES = ("car", "skateboard", "scooter")
TEXT = {
    "car": {"en": "An unusual event involving a car in the street scene.", "zh": "检测涉及汽车的异常事件",
            "alt_en": "A car is involved in an abnormal incident.", "alt_zh": "有没有汽车参与的异常情况"},
    "skateboard": {"en": "An unusual event involving a person with a skateboard.", "zh": "检测涉及滑板的异常事件",
                   "alt_en": "An abnormal incident involving someone on a skateboard.", "alt_zh": "有没有滑板相关的异常情况"},
    "scooter": {"en": "An unusual event involving a rider on a scooter.", "zh": "检测涉及滑板车的异常事件",
                "alt_en": "An abnormal incident involving a person with a kick scooter.", "alt_zh": "有没有滑板车相关的异常情况"},
}


def annotation_bytes(path, video):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with ZipFile(RangeZip(URL, SIZE)) as archive:
            member = archive.getinfo(f"annotations/{video}_annotation.json")
            if member.file_size > 16_000_000:
                raise ValueError("Unexpected publisher annotation size")
            raw = archive.read(member)
        json.loads(raw)
        tmp = path.with_suffix(".partial")
        tmp.write_bytes(raw)
        tmp.replace(path)
    return path.read_bytes()


def sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def labels(annotation):
    grouped = defaultdict(set)
    for r in annotation["annotations"]:
        # The release uses 1-based frame_id, including total_frames at the right boundary.
        ix = int(r["frame_id"]) - 1
        if not 0 <= ix < annotation["total_frames"]:
            raise ValueError("Publisher frame ID outside original video")
        grouped[str(r["object_type"]).strip().lower()].add(ix)
    return grouped


def intervals(frames, start, stop):
    result = []
    for i in sorted(i-start for i in frames if start <= i < stop):
        if result and result[-1][1] == i:
            result[-1][1] += 1
        else:
            result.append([i, i+1])
    return result


def make_excerpt(raw, target, start, stop, expected_frames):
    with av.open(str(raw)) as source:
        stream = source.streams.video[0]
        stream.thread_type = "AUTO"
        if stream.frames and int(stream.frames) != expected_frames:
            raise ValueError(f"Publisher indexed frames differ from container: {raw.name} {stream.frames}/{expected_frames}")
        rate = stream.average_rate
        if not rate:
            raise ValueError("Missing source frame rate")
        if not target.exists():
            tmp = target.with_suffix(".partial.mp4")
            with av.open(str(tmp), "w") as output:
                dst = output.add_stream("libx264", rate=rate, options={"preset": "veryfast", "crf": "17"})
                dst.width, dst.height, dst.pix_fmt = 640, 360, "yuv420p"
                pts = []
                for i, frame in enumerate(source.decode(stream)):
                    if i >= stop:
                        break
                    if i < start:
                        continue
                    pts.append(float(frame.time))
                    resized = frame.reformat(width=640, height=360, format="yuv420p")
                    resized.pts = len(pts)-1
                    resized.time_base = 1 / rate
                    output.mux(dst.encode(resized))
                output.mux(dst.encode())
            if len(pts) != stop-start or any(b <= a for a,b in zip(pts, pts[1:])):
                raise ValueError("Incomplete excerpt or non-increasing source PTS")
            tmp.replace(target)
            return float(rate), [pts[0], pts[-1]]
    return float(rate), [start/float(rate), (stop-1)/float(rate)]


def stage(root, annotation_root, only=None):
    clips = root / "videos"
    inputs = root / "originals"
    clips.mkdir(parents=True, exist_ok=True)
    inputs.mkdir(parents=True, exist_ok=True)
    rows = []
    for video, split, category in PILOT:
        if only and video != only:
            continue
        anno = annotation_root / f"{video}_annotation.json"
        document = json.loads(annotation_bytes(anno, video))
        labeled = labels(document)
        query_categories = CLASSES if split == "holdout" else CLASSES[:2]
        if split != "holdout" and labeled["scooter"]:
            raise ValueError("Held-out category appears in fit or development annotations")
        relevant = sorted(labeled[category])
        if not relevant:
            raise ValueError(f"No {category} tracks for {video}")
        # Include context before the first labeled frame, and up to 16 seconds after.
        start = max(0, relevant[0] - 180)
        stop = min(document["total_frames"], relevant[0] + 480)
        raw = inputs / f"{video}.mp4"
        if not raw.exists():
            with ZipFile(RangeZip(URL,SIZE)) as archive:
                entry = archive.getinfo(f"Test/{video}.mp4")
                if entry.file_size > 365_000_000:
                    raise ValueError(f"Unexpected size for {video}")
                tmp = raw.with_suffix(".partial")
                with archive.open(entry) as source, tmp.open("wb") as destination:
                    shutil.copyfileobj(source, destination, 32*2**20)
                if tmp.stat().st_size != entry.file_size:
                    raise ValueError(f"Invalid ZIP member size for {video}")
                tmp.replace(raw)
        clipped = clips / f"{video}.mp4"
        fps, times = make_excerpt(raw, clipped, start, stop, document["total_frames"])
        with av.open(str(clipped)) as check:
            count = sum(1 for _ in check.decode(video=0))
        if count != stop - start:
            raise ValueError(f"Excerpt decoder mismatch for {video}")
        row = dict(id=video,file=f"videos/{video}.mp4",source_id=f"complexvad-{video}",split=split,fps=fps,
                   frame_count=count,sha256=sha(clipped),source_sha256=sha(raw),source_member=f"Test/{video}.mp4",
                   annotation_sha256=sha(anno), source_span=[start,stop],source_time_bounds=times,
                   source_frame_count=document["total_frames"],source_data_split="Test",
                   queries=[dict(category=q,text=TEXT[q],intervals=intervals(labeled[q],start,stop)) for q in query_categories])
        rows.append(row)
        print(video,split,count,fps,[len(q["intervals"]) for q in row["queries"]],raw.stat().st_size,flush=True)
        partial = root / (f"manifest-{only}.partial.json" if only else "manifest.partial.json")
        partial.write_text(json.dumps(dict(source_url=URL, license="CC-BY-SA-4.0", videos=rows),
                                      ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    partial.replace(root/(f"manifest-{only}.json" if only else "manifest.json"))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("annotation_root",type=Path)
    parser.add_argument("--only")
    args=parser.parse_args()
    stage(args.root,args.annotation_root,args.only)
