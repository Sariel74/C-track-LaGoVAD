"""Evaluate the released LaGoVAD checkpoint on CUHK Avenue's test split."""

import argparse
import csv
import json
import math
from pathlib import Path

import av
import numpy as np
from scipy.io import loadmat

from data import evaluate, segments


ROOT = Path(__file__).resolve().parent
FRAME_INTERVAL = 8
THRESHOLD = 0.5
TEMPORAL_IOUS = (0.1, 0.2, 0.3, 0.4, 0.5)
QUERY = (
    "Unusual activity on a campus walkway, such as running, walking in the "
    "wrong direction, or throwing an object."
)


def indexed_files(root, pattern, suffix, count):
    files = {}
    for path in sorted(root.rglob(pattern)):
        video_id = int(path.name.removesuffix(suffix))
        if video_id in files:
            raise ValueError(f"Duplicate ID {video_id}: {files[video_id]} and {path}")
        files[video_id] = path
    expected = set(range(1, count + 1))
    if files.keys() != expected:
        raise ValueError(
            f"{root}: missing IDs {sorted(expected - files.keys())}; "
            f"unexpected IDs {sorted(files.keys() - expected)}"
        )
    return files


def videos(root, split, count):
    folders = [
        path for path in root.rglob(f"{split}_videos")
        if path.is_dir() and any(path.glob("*.avi"))
    ]
    if len(folders) != 1:
        raise ValueError(f"Expected one nonempty {split}_videos folder, got {folders}")
    return indexed_files(folders[0], "*.avi", ".avi", count)


def frame_labels(path):
    masks = loadmat(path, variable_names=["volLabel"])["volLabel"]
    if masks.dtype != object or masks.ndim != 2 or 1 not in masks.shape:
        raise ValueError(f"Invalid volLabel cell array: {path}")
    return np.array([bool(mask.any()) for mask in masks.ravel()], dtype=bool)


def video_info(path, root):
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        fps = float(stream.average_rate or stream.base_rate or 0)
        width, height = stream.width, stream.height
        frames = sum(1 for _ in container.decode(stream))
    if not frames or not math.isfinite(fps) or fps <= 0 or not width or not height:
        raise ValueError(f"Invalid video metadata or empty video: {path}")
    return dict(path=path.relative_to(root).as_posix(), frames=frames,
                fps=fps, width=width, height=height)


def validate_dataset(root):
    report = {}
    train = videos(root, "training", 16)
    test = videos(root, "testing", 21)
    annotations = indexed_files(root, "*_label.mat", "_label.mat", 21)
    labels = {}
    for split, files, expected_frames in (("train", train, 15328), ("test", test, 15324)):
        details = {}
        for video_id, video in files.items():
            key = f"{video_id:02d}"
            info = video_info(video, root)
            if split == "test":
                annotation = annotations[video_id]
                mask = frame_labels(annotation)
                if len(mask) != info["frames"]:
                    raise ValueError(f"{video.name}: {info['frames']} frames, {len(mask)} labels")
                labels[key] = mask
                info.update(annotation=annotation.relative_to(root).as_posix(),
                            labeled_frames=len(mask), anomalous_frames=int(mask.sum()))
            details[key] = info
        total = sum(info["frames"] for info in details.values())
        if total != expected_frames:
            raise ValueError(f"{split}: decoded {total} frames, expected {expected_frames}")
        report[split] = dict(video_count=len(details), frame_count=total, videos=details)
    return report, labels


def write_json(path, data):
    staging = path.with_suffix(".json.part")
    staging.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    staging.replace(path)


def load_models(device):
    from inspect import signature
    from unittest.mock import patch

    from transformers import CLIPConfig, CLIPImageProcessor, CLIPModel, CLIPTextModel

    from lago import load_lago

    source, clip = ROOT / "upstream", ROOT / "clip16"
    for path in (source / "ckpts/best.ckpt", source / "ckpts/config.yaml",
                 clip / "pytorch_model.bin"):
        if not path.is_file():
            raise FileNotFoundError(f"Required official weight or configuration: {path}")
    processor = CLIPImageProcessor.from_pretrained(clip, local_files_only=True)
    vision = CLIPModel.from_pretrained(clip, local_files_only=True).to(device).eval()
    # Upstream's text-only loader receives the combined OpenAI config.
    text_config = CLIPConfig.from_pretrained(clip, local_files_only=True).text_config
    original_loader = CLIPTextModel.from_pretrained

    def load_text_model(path):
        return original_loader(path, config=text_config, local_files_only=True)

    with patch.object(CLIPTextModel, "from_pretrained", side_effect=load_text_model):
        model = load_lago(source, clip).to(device)
    # The bundled upstream text wrapper reads this legacy Transformers flag
    # when preparing masks. Restore the flag for releases that removed it.
    text_transformer = model.clip_text_model.model.text_model
    if not hasattr(text_transformer, "_use_flash_attention_2"):
        text_transformer._use_flash_attention_2 = (
            text_transformer.config._attn_implementation == "flash_attention_2"
        )
    if "return_dict" not in signature(text_transformer.encoder.forward).parameters:
        # Newer CLIPEncoder versions always return the structured result.
        def drop_legacy_return_dict(_module, args, kwargs):
            kwargs.pop("return_dict", None)
            return args, kwargs

        text_transformer.encoder.register_forward_pre_hook(
            drop_legacy_return_dict, with_kwargs=True
        )
    return model, vision, processor


def read_video_features(path, vision, processor, device, batch_size):
    import torch

    features, images = [], []

    def encode():
        inputs = processor(images=images, return_tensors="pt",
                           size={"height": 224, "width": 224})
        output = vision.get_image_features(pixel_values=inputs.pixel_values.to(device))
        features.append(output if isinstance(output, torch.Tensor) else output.pooler_output)
        images.clear()

    with torch.inference_mode(), av.open(str(path)) as container:
        stream = container.streams.video[0]
        fps = float(stream.average_rate or stream.base_rate or 0)
        decoded = 0
        for index, frame in enumerate(container.decode(stream)):
            decoded = index + 1
            if index % FRAME_INTERVAL == 0:
                images.append(frame.to_image())
            if len(images) == batch_size:
                encode()
        if images:
            encode()
        if not decoded or not math.isfinite(fps) or fps <= 0:
            raise ValueError(f"{path}: video has no frames or valid frame rate")
        return {"path": path, "features": torch.cat(features), "frames": decoded, "fps": fps}


def caption_output(model, features, queries):
    import torch

    if len(features) > model.model_config.bert_config.max_position_embeddings:
        raise ValueError("Video is longer than the checkpoint's limit; try a shorter clip.")
    batch = {"v_feat": features[None],
             "v_feat_l": torch.tensor([len(features)], device=features.device)}
    with torch.inference_mode():
        return model(batch=batch, query_captions=queries)


def expand_scores(sample_scores, frame_count):
    if sample_scores.shape != ((frame_count + FRAME_INTERVAL - 1) // FRAME_INTERVAL,):
        raise ValueError(f"Unexpected score shape {sample_scores.shape} for {frame_count} frames")
    if not np.isfinite(sample_scores).all():
        raise ValueError("Nonfinite checkpoint output")
    return np.repeat(sample_scores, FRAME_INTERVAL)[:frame_count]


def video_scores(path, frame_count, model, vision, processor, device, batch_size):
    record = read_video_features(path, vision, processor, device, batch_size)
    if record["frames"] != frame_count:
        raise ValueError(f"{path}: decoded {record['frames']} frames after validating {frame_count}")
    output = caption_output(model, record["features"], [QUERY])
    return expand_scores(output["cap_bin_logits"][0].sigmoid().float().cpu().numpy(), frame_count)


def draw_curve(path, key, scores, fps, actual, predicted, *, title=None):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    times = np.arange(len(scores)) / fps
    ceiling = min(1.0, max(0.06, float(scores.max()) * 1.2))
    fig, ax = plt.subplots(figsize=(10, 3.2), layout="constrained")
    ax.plot(times, scores, color="#1d4ed8", linewidth=1.1, label="LaGoVAD")
    for i, (start, end) in enumerate(actual):
        ax.axvspan(start / fps, (end + 1) / fps, color="#f59e0b", alpha=0.28,
                   label="Ground truth" if i == 0 else None)
    for i, (start, end) in enumerate(predicted):
        ax.hlines(ceiling * 1.03, start / fps, (end + 1) / fps, color="#dc2626", linewidth=3,
                  label="Predicted interval" if i == 0 else None)
    if THRESHOLD <= ceiling:
        ax.axhline(THRESHOLD, linestyle="--", color="#64748b", linewidth=1,
                   label=f"Interval threshold {THRESHOLD:.2f}")
    else:
        ax.text(0.99, 0.96, f"Interval threshold {THRESHOLD:.2f} is above scale",
                transform=ax.transAxes, ha="right", va="top", fontsize=9, color="#475569")
    ax.set(title=title or f"CUHK Avenue · test video {key}", xlabel="Time (s)", ylabel="Anomaly score",
           xlim=(0, len(scores) / fps), ylim=(0, ceiling * 1.09))
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.29), ncol=4, frameon=False)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def run(dataset, out, reports, labels, threads, batch_size):
    import torch
    from torchmetrics.functional.classification import binary_average_precision, binary_auroc

    torch.set_num_threads(threads)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, vision, processor = load_models(device)
    print(f"Official checkpoint loaded on {device}", flush=True)
    plots = out / "curves"
    plots.mkdir(exist_ok=True)

    expected, predicted, all_scores, all_labels = {}, {}, [], []
    videos_in_test = reports["test"]["videos"]
    with (out / "frame_scores.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("video", "frame", "seconds", "score", "ground_truth"))
        for key, video in sorted(videos_in_test.items()):
            score = video_scores(dataset / video["path"], video["frames"], model, vision,
                                 processor, device, batch_size)
            mask, fps = labels[key], video["fps"]
            centers = range(len(mask))
            gt_spans = segments(mask, centers, len(mask), 0.5)
            pred_spans = segments(score, centers, len(score), THRESHOLD)
            expected[key, QUERY], predicted[key, QUERY] = gt_spans, pred_spans
            writer.writerows((key, i, round(i / fps, 6), format(float(value), ".8g"), int(mask[i]))
                             for i, value in enumerate(score))
            file.flush()
            draw_curve(plots / f"{key}.png", key, score, fps, gt_spans, pred_spans)
            all_scores.append(score)
            all_labels.append(mask)
            print(f"{key}: {len(score)} frames, {len(pred_spans)} predicted intervals",
                  flush=True)

    scores = torch.from_numpy(np.concatenate(all_scores))
    target = torch.from_numpy(np.concatenate(all_labels).astype(np.int64))
    interval_metrics = [evaluate(dict.fromkeys(videos_in_test, QUERY), expected, predicted, iou)
                        for iou in TEMPORAL_IOUS]
    write_json(out / "intervals.json", {
        "frame_convention": "zero-based inclusive",
        "videos": {key: {"fps": video["fps"], "ground_truth": expected[key, QUERY],
                         "predicted": predicted[key, QUERY]}
                   for key, video in sorted(videos_in_test.items())},
    })
    write_json(out / "metrics.json", {
        "videos": len(videos_in_test), "frames": len(scores),
        "anomalous_frames": int(target.sum()), "device": str(device), "query": QUERY,
        "sample_stride": FRAME_INTERVAL, "anomaly_threshold": THRESHOLD,
        "frame_roc_auc": binary_auroc(scores, target).item(),
        "frame_average_precision": binary_average_precision(scores, target).item(),
        "temporal_iou_mf1": sum(result["f1"] for result in interval_metrics) / len(interval_metrics),
        "temporal_metrics": interval_metrics,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=ROOT / "data_external/avenue")
    parser.add_argument("--output", type=Path, default=ROOT / "local_results/avenue")
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    if args.threads < 1 or args.batch_size < 1:
        parser.error("--threads and --batch-size must be positive")
    report, labels = validate_dataset(args.dataset)
    args.output.mkdir(parents=True, exist_ok=True)
    write_json(args.output / "dataset_check.json", report)
    print("Avenue validated: 16 training videos, 21 test videos, 21 aligned labels.", flush=True)
    if not args.validate_only:
        run(args.dataset, args.output, report, labels, args.threads, args.batch_size)


if __name__ == "__main__":
    main()