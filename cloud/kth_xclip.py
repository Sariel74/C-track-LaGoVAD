"""Measure X-CLIP on the frozen KTH d1 comparison split."""
import argparse
from hashlib import file_digest
import json
from pathlib import Path
from time import perf_counter

import av
import numpy as np
import torch
import transformers
from transformers import XCLIPModel, XCLIPProcessor

from kth_query_metrics import IOU, PROMPTS, QUERIES, score_splits

MODEL_REVISION = "a2e27a78a2b5d802e894b8a1ef14f3a8ce490963"
WEIGHT_SHA256 = "abf286e8cdd0612761c3e42d3a55eca998382dfa67a04a0f3fdcdfa4f150cdbb"
METHODS = ("xclip", "xclip_contrast")
WINDOW = np.arange(-9, 13, 3)
SAMPLE = 8
START = 4


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def known_frames(row, count):
    known = np.zeros(count, dtype=bool)
    for start, end in row["spans_original_1_based_closed"]:
        if not 1 <= start <= end <= count:
            raise ValueError(f"Invalid labeled frame range for {row['video']}: {start}–{end}/{count}")
        known[start - 1:end] = True
    if not known.any():
        raise ValueError(f"No labeled frames for {row['video']}")
    return known


def evaluate_video(row, reference, path, processor, model, tokens, device, batch_size, offsets):
    start = perf_counter()
    if digest(path) != reference["sha256"]:
        raise ValueError(f"Source file differs from GPU KTH run: {path.name}")
    with av.open(str(path)) as container:
        frames = [frame.to_ndarray(format="rgb24") for frame in container.decode(video=0)]
        fps = float(container.streams.video[0].average_rate)
    count = reference["frames"]
    if len(frames) != count or fps != 25:
        raise ValueError(f"Unexpected frames / FPS for {path.name}: {len(frames)}/{fps}")
    centers = np.arange(START, count, SAMPLE)[:reference["sampled_frames"]]
    known = known_frames(row, count)
    if len(centers) != reference["sampled_frames"] or known.sum() != reference["known_frames"]:
        raise ValueError(f"Frame indexing or label count mismatch: {path.name}")
    windows = np.clip(centers[:, None] + offsets, 0, count - 1)
    selection = np.searchsorted((centers[:-1] + centers[1:]) / 2, np.arange(count), side="right")
    forward_start = perf_counter()
    parts = []
    for offset in range(0, len(centers), batch_size):
        indexes = windows[offset:offset + batch_size]
        videos = [[frames[frame] for frame in window] for window in indexes]
        pixels = processor.image_processor(videos, return_tensors="pt")["pixel_values"].to(device)
        result = model(pixel_values=pixels, **tokens).logits_per_video
        if result.shape != (len(indexes), len(PROMPTS)) or not torch.isfinite(result).all():
            raise ValueError(f"Invalid video–text output for {path.name}: {result.shape}")
        parts.append(result.float().cpu().numpy())
    raw = np.concatenate(parts)
    records = []
    for query in QUERIES:
        index = list(PROMPTS).index(query)
        margin = raw[:, index] - np.delete(raw, index, axis=1).max(axis=1)
        records.append({**row, "query": query, "known": known, "target": known & (row["action"] == query),
                        "scores": {"xclip": raw[:, index][selection], "xclip_contrast": margin[selection]}})
    timing = dict(video=path.name, split=row["split"], fps=fps, frames=count, windows=len(centers),
                  seconds=perf_counter()-start, forward_including_preprocess_s=perf_counter()-forward_start)
    return records, timing


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("weights", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--repeat-center", action="store_true", help="Use eight copies of the center frame")
    parser.add_argument("--smoke", action="store_true", help="Infer one clip and skip metrics")
    args = parser.parse_args()
    if args.batch_size < 1 or args.threads < 1:
        parser.error("Batch size and thread count must be positive")
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested and is unavailable")
        torch.cuda.reset_peak_memory_stats()
    source = json.loads((args.data / "manifest.json").read_text(encoding="utf-8"))
    baseline = json.loads(args.baseline.read_text(encoding="utf-8"))
    refs = {item["video"]: item for item in baseline["per_video"]}
    rows = source["rows"]
    if (len(rows) != 51 or len(refs) != 51 or refs.keys() != {row["video"] for row in rows}
            or source["annotation_sha256"] != baseline["annotation_sha256"]):
        raise ValueError("Expected the exact 51 media files and original labels used in the baseline")
    for row in rows:
        if any(row[key] != refs[row["video"]][key] for key in
               ("sha256", "subject", "split", "action", "spans_original_1_based_closed")):
            raise ValueError(f"Changed KTH manifest row: {row['video']}")
    if digest(args.weights / "model.safetensors") != WEIGHT_SHA256:
        raise ValueError("X-CLIP checkpoint does not match the pinned release")
    args.output.mkdir(parents=True, exist_ok=False)
    start = perf_counter()
    processor = XCLIPProcessor.from_pretrained(args.weights, local_files_only=True)
    model = XCLIPModel.from_pretrained(args.weights, local_files_only=True, use_safetensors=True).eval().to(device)
    if model.config.vision_config.num_frames != len(WINDOW) or next(model.parameters()).device.type != device.type:
        raise ValueError("Unexpected number of input frames or model device")
    tokens = processor(text=list(PROMPTS.values()), padding=True, return_tensors="pt").to(device)
    offsets = np.zeros_like(WINDOW) if args.repeat_center else WINDOW
    groups = {"dev": [], "holdout": []}
    timings = []
    if args.smoke:
        rows = [min((row for row in rows if row["split"] == "dev"), key=lambda row: refs[row["video"]]["frames"])]
    with (args.output / "videos.jsonl").open("x", encoding="utf-8") as out, torch.inference_mode():
        for row in rows:
            records, timing = evaluate_video(row, refs[row["video"]], args.data / "videos" / row["video"],
                                             processor, model, tokens, device, args.batch_size, offsets)
            groups[row["split"]].extend(records)
            timings.append(timing)
            out.write(json.dumps(timing, allow_nan=False) + "\n")
            out.flush()
            print(json.dumps(timing, allow_nan=False), flush=True)
    methods, selected = ({}, None) if args.smoke else score_splits(groups, METHODS)
    data = dict(model="microsoft/xclip-base-patch32", revision=MODEL_REVISION, weight_sha256=WEIGHT_SHA256,
                annotation_sha256=source["annotation_sha256"], prompts=PROMPTS, queries=QUERIES,
                fps=25, center_start=START, center_interval=SAMPLE, offsets=offsets.tolist(), interval_iou=IOU,
                device=str(device), threads=args.threads, batch_size=args.batch_size,
                torch=torch.__version__, transformers=transformers.__version__, av=av.__version__,
                dev_selected=selected, methods=methods, smoke=args.smoke, per_video=timings,
                wall_seconds=perf_counter() - start,
                peak_cuda_mib=torch.cuda.max_memory_allocated() / 2**20 if device.type == "cuda" else None)
    (args.output / "summary.json").write_text(json.dumps(data, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in data.items() if key != "per_video"}, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
