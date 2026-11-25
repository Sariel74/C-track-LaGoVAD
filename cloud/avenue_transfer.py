"""Frozen LaGoVAD transfer checks on CUHK Avenue's 21 official test clips."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.io import loadmat
import torch
from torchmetrics.functional.classification import binary_average_precision, binary_auroc

from diagnostic_run import extract_video, timed_cuda, verify_tensor
from official_entry import ROOT, load_released_model
from preflight import check_environment
from workspace import CLOUD_DIR, sha256, verify_author, verify_weights
from src.datasets.UCFCrime import DEFAULT_CLASSES
from src.models import clip
from src.models.LaGoVAD.verbalizer import DatasetSpecVerbalizer


QUERY = ("Unusual activity on a campus walkway, such as running, walking in the "
         "wrong direction, or throwing an object.")
NORMAL = "People are walking normally along a campus walkway."
ALL_IDS = list(range(1, 22))
STRIDE = 8
BLOCK_STEPS = 512


def write_json(path, data):
    partial = path.with_suffix(".json.partial")
    partial.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    partial.replace(path)


def load_labels(path):
    masks = loadmat(path, variable_names=["volLabel"])["volLabel"]
    if masks.ndim != 2 or masks.dtype != object or 1 not in masks.shape:
        raise ValueError(f"Unexpected label encoding: {path}")
    return np.array([mask.any() for mask in masks.ravel()], dtype=bool)


def metrics(scores, labels):
    if not labels.any() or labels.all():
        return {"roc_auc": None, "ap": None}
    scores = torch.as_tensor(scores, dtype=torch.float64)
    labels = torch.as_tensor(labels, dtype=torch.long)
    return {"roc_auc": float(binary_auroc(scores, labels)),
            "ap": float(binary_average_precision(scores, labels))}


def smooth(scores):
    return np.convolve(np.pad(scores, (1, 1), mode="edge"), [1 / 3] * 3, "valid")


def clip_scores(model, classes, visual):
    device = torch.device("cuda:0")
    scores = {name: [] for name in ("ucf_class_binary", "caption_binary", "caption_similarity",
                                     "caption_vs_normal")}
    model_seconds = 0.0
    for start in range(0, len(visual), BLOCK_STEPS):
        block = torch.as_tensor(visual[start:start + BLOCK_STEPS], device=device, dtype=torch.float32)
        batch = {"v_feat": block[None], "v_feat_l": torch.tensor([len(block)], device=device)}
        (pred, seconds) = timed_cuda(torch, model, batch=batch, class_names=classes,
                                     query_captions=[QUERY])
        model_seconds += seconds
        (paired, seconds) = timed_cuda(torch, model, batch=batch, query_captions=[QUERY, NORMAL])
        model_seconds += seconds
        for target, tensor in (
                ("ucf_class_binary", pred["cls_bin_logits"].sigmoid()),
                ("caption_binary", pred["cap_bin_logits"].sigmoid()),
                ("caption_similarity", paired["cap_sim_mat"][:, :, 0]),
                ("caption_vs_normal", paired["cap_sim_mat"][:, :, 0] - paired["cap_sim_mat"][:, :, 1]),
        ):
            verify_tensor(tensor, (1, len(block)))
            scores[target].append(tensor[0].float().cpu().numpy())
    scores = {name: np.concatenate(parts) for name, parts in scores.items()}
    scores["caption_binary_mean3"] = smooth(scores["caption_binary"])
    return scores, model_seconds


def run_clip(index, dataset, out, vision, model, classes):
    video = dataset / "Avenue Dataset/testing_videos" / f"{index:02d}.avi"
    annotation = dataset / "ground_truth_demo/testing_label_mask" / f"{index}_label.mat"
    labels = load_labels(annotation)
    fingerprint = {"video_sha256": sha256(video), "label_sha256": sha256(annotation)}
    metadata_path = out / f"{index:02d}.json"
    tensor_path = out / f"{index:02d}.npz"
    if metadata_path.is_file():
        item = json.loads(metadata_path.read_text(encoding="utf-8"))
        if item["input"] != fingerprint or item["tensor_sha256"] != sha256(tensor_path):
            raise RuntimeError(f"Cached input or output changed for video {index}")
        return item

    details = {}
    start = perf_counter()
    visual, frame_indices, timestamps = extract_video(video, vision, details)
    if details["decord_frames"] != len(labels):
        raise ValueError(f"{video.name}: {details['decord_frames']} frames, {len(labels)} labels")
    expected = list(range(STRIDE // 2, details["author_effective_frames"], STRIDE))
    if frame_indices != expected or len(timestamps) != len(frame_indices):
        raise ValueError(f"Unexpected sampling or timestamps: {video.name}")
    if not all(0 <= a < b for a, b in timestamps) or not all(
            a[0] < b[0] for a, b in zip(timestamps, timestamps[1:])):
        raise ValueError(f"Nonmonotonic timestamp: {video.name}")

    samples, forward_seconds = clip_scores(model, classes, visual)
    frame_indices = np.asarray(frame_indices)
    boundaries = (frame_indices[1:] + frame_indices[:-1]) / 2
    nearest_step = np.searchsorted(boundaries, np.arange(len(labels)), side="right")
    curves = {name: values[nearest_step] for name, values in samples.items()}
    stage = tensor_path.with_suffix(".partial")
    with stage.open("wb") as output:
        np.savez_compressed(output, labels=labels, frame_indices=frame_indices,
                            timestamps=np.asarray(timestamps), clip_fp16=visual, **curves)
    stage.replace(tensor_path)
    item = {
        "id": index, "input": fingerprint, "tensor_sha256": sha256(tensor_path),
        "frames": len(labels), "positives": int(labels.sum()),
        "sampled_positives": int(labels[frame_indices].sum()), "timing": details,
        "forward_seconds_all_variants": forward_seconds, "total_seconds": perf_counter() - start,
        "peak_allocated_mib": round(torch.cuda.max_memory_allocated() / 2**20, 3),
        "metrics": {name: metrics(score, labels) for name, score in curves.items()},
        "caption_ranges": [float(curves["caption_binary"].min()), float(curves["caption_binary"].max())],
    }
    write_json(metadata_path, item)
    return item


def summarize(items, out):
    clips = []
    for item in items:
        with np.load(out / f"{item['id']:02d}.npz", allow_pickle=False) as payload:
            clips.append({name: payload[name] for name in ("labels", *item["metrics"])})
    labels = np.concatenate([clip["labels"] for clip in clips])
    methods = {}
    for name in items[0]["metrics"]:
        curve = np.concatenate([clip[name] for clip in clips])
        by_video = [item["metrics"][name]["roc_auc"] for item in items]
        available = [value for value in by_video if value is not None]
        methods[name] = {
            **metrics(curve, labels),
            "macro_video_roc_auc": float(np.mean(available)) if available else None,
            "normal_score_mean": float(curve[~labels].mean()) if (~labels).any() else None,
            "abnormal_score_mean": float(curve[labels].mean()) if labels.any() else None,
            "std_video_means": float(np.std([clip[name].mean() for clip in clips])),
        }
    return {"videos": len(items), "frames": len(labels), "positive_frames": int(labels.sum()),
            "sampled_steps": sum(item["timing"]["sampled_frames"] for item in items),
            "sampled_positive_steps": sum(item["sampled_positives"] for item in items),
            "nominal_fps": sorted({item["timing"]["average_fps"] for item in items}),
            "peak_allocated_mib": max(item["peak_allocated_mib"] for item in items),
            "total_clip_seconds": sum(item["timing"]["clip_s"] for item in items),
            "total_decode_seconds": sum(item["timing"]["decode_s"] for item in items),
            "methods": methods, "per_video": items}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--pilot", action="store_true", help="Run the fixed 01, 04, 08, 15 smoke subset")
    args = parser.parse_args()
    with torch.no_grad():
        installed = check_environment()
        author = verify_author()
        verify_weights()
        args.output.mkdir(parents=True, exist_ok=True)
        specification = {
            "author": author, "package_versions": installed, "script_sha256": sha256(Path(__file__)),
            "weights_manifest_sha256": sha256(CLOUD_DIR / "weights.sha256"),
            "seed": 7, "query": QUERY, "normal": NORMAL, "stride": STRIDE, "block_steps": BLOCK_STEPS,
            "frame_map": "nearest sampled frame, midpoints assigned to later step",
        }
        spec_path = args.output / "specification.json"
        if spec_path.exists():
            if json.loads(spec_path.read_text(encoding="utf-8")) != specification:
                raise RuntimeError("Existing results were made under a different setup")
        else:
            write_json(spec_path, specification)
        indices = [1, 4, 8, 15] if args.pilot else ALL_IDS
        vision, _ = clip.load(str(ROOT / "ckpts/ViT-B-16.pt"), device=torch.device("cuda:0"), jit=True)
        model = load_released_model()
        verbalizer = DatasetSpecVerbalizer()
        verbalizer.set_dataset("ucf")
        classes = verbalizer(DEFAULT_CLASSES)
        items = []
        for index in indices:
            item = run_clip(index, args.dataset, args.output, vision, model, classes)
            items.append(item)
            print(json.dumps({key: item[key] for key in ("id", "frames", "positives", "metrics")}),
                  flush=True)
        summary = summarize(items, args.output)
        if not args.pilot and summary["frames"] != 15324:
            raise ValueError("Full split frame count differs from the publisher's 15,324")
        path = args.output / ("pilot.json" if args.pilot else "complete.json")
        write_json(path, summary)
        print(json.dumps({key: value for key, value in summary.items() if key != "per_video"}),
              flush=True)


if __name__ == "__main__":
    main()
