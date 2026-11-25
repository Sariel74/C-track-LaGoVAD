"""Profile canonical CUDA features for UCF pilot or competition development videos."""
import argparse

import json
import os
import subprocess
from pathlib import Path
import shutil
import sys
from time import perf_counter
from unittest.mock import patch
import warnings

from diagnostic_inputs import read_dev, pilot_records
from official_entry import ROOT, evaluate
from stage_ucf import ANNOTATION
from preflight import check_environment
from workspace import CLOUD_DIR, sha256, verify_author, verify_weights

sys.path[:0] = [str(ROOT / "src"), str(ROOT)]


def emit(name, **values):
    print(json.dumps({"stage": name, **values}, ensure_ascii=False), flush=True)


def timed_cuda(torch, function, *args, **kwargs):
    torch.cuda.synchronize()
    start = perf_counter()
    output = function(*args, **kwargs)
    torch.cuda.synchronize()
    return output, perf_counter() - start


def verify_tensor(tensor, shape):
    if tensor.device.type != "cuda" or tuple(tensor.shape) != shape or not tensor.isfinite().all().item():
        raise RuntimeError(f"Invalid CUDA tensor: {tensor.device}, {tensor.shape}, {tensor.dtype}")


def extract_video(video, vision, step_log):
    import decord
    import numpy as np
    import torch
    from src.utils.video_loader import VideoLoader

    decode_seconds = 0.0
    original = decord.VideoReader.get_batch

    def timed_decode(reader, indices):
        nonlocal decode_seconds
        start = perf_counter()
        value = original(reader, indices)
        decode_seconds += perf_counter() - start
        return value

    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    loader = VideoLoader(str(video), batch_size=256, interval=8, augmentation="no_center_crop")
    iterator = iter(loader)
    setup_seconds = perf_counter() - start
    effective_frames = min(loader._get_num_frames(str(video)), len(loader._vr))
    indices = loader._sampled_frms[0].tolist()
    blocks, clip_seconds = [], 0.0
    with patch.object(decord.VideoReader, "get_batch", timed_decode):
        while True:
            batch = next(iterator, None)
            if batch is None:
                break
            pixels = batch.to("cuda").squeeze(0)
            count = pixels.shape[0]
            if pixels.shape[1:] != (3, 224, 224):
                raise RuntimeError(f"Unexpected CLIP input: {pixels.shape}")
            features, elapsed = timed_cuda(torch, vision.encode_image, pixels)
            verify_tensor(features, (count, 512))
            if features.dtype != torch.float16:
                raise RuntimeError(f"Expected author JIT CLIP FP16, got {features.dtype}")
            blocks.append(features.cpu().numpy())
            clip_seconds += elapsed
    if not blocks:
        raise RuntimeError(f"No sampled frames: {video}")
    output = np.concatenate(blocks)
    assert len(output) == len(indices)
    # Read timestamps from the same decoder used for the sampled image tensors.
    pts = loader._vr.get_frame_timestamp(indices).tolist()
    step_log.update(decode_s=decode_seconds, probe_open_s=setup_seconds, clip_s=clip_seconds,
                    clip_total_s=perf_counter() - start, peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(),
                    peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved(), decord_frames=len(loader._vr),
                    average_fps=loader._vr.get_avg_fps(), author_effective_frames=effective_frames, sampled_frames=len(indices), video_bytes=video.stat().st_size)
    return output, indices, pts


def process(args):
    import numpy as np
    import torch
    from src.models import clip

    installed = check_environment()
    warnings.filterwarnings("error", message=r"(?i).*fall.*back.*cpu.*")
    run = args.run.resolve()
    source = args.data.resolve()
    if args.mode == "competition":
        queries, labels = read_dev(source)
        translations = json.loads(args.query_map.read_text(encoding="utf-8-sig"))
        for query in set(queries.values()):
            translated = translations.get(query)
            if not isinstance(translated, str) or not translated.strip() or any("\u4e00" <= ch <= "\u9fff" for ch in translated):
                raise ValueError(f"Missing English query translation: {query}")
        files = [(source / "videos" / f"{video}.mp4", video) for video in queries]
    else:
        annotation = source / ANNOTATION
        rows = json.loads(annotation.read_text(encoding="utf-8"))
        if rows != pilot_records():
            raise ValueError("Use the pinned pilot annotations in original order")
        files = [(source / row["video_path"], Path(row["path"]).stem) for row in rows]
    for video, _ in files:
        if not video.is_file() or video.stat().st_size == 0:
            raise FileNotFoundError(video)
    head = verify_author()
    verify_weights()
    run.mkdir(parents=True)
    emit("environment", cuda=torch.version.cuda, torch=torch.__version__, gpu=torch.cuda.get_device_name(),
         seed=7, free_bytes=shutil.disk_usage(run).free,
         official_head=head,
         weights_manifest_sha256=sha256(CLOUD_DIR / "weights.sha256"),
         versions=installed, python=sys.version,
         nvidia_smi=subprocess.check_output(["nvidia-smi"], text=True),
         ffprobe=subprocess.check_output(["ffprobe", "-version"], text=True).splitlines()[0])
    load_start = perf_counter()
    vision, _ = clip.load(str(ROOT / "ckpts/ViT-B-16.pt"), jit=True, device=torch.device("cuda:0"))
    if {p.device.type for p in vision.parameters()} != {"cuda"}:
        raise RuntimeError("CLIP parameters are not on CUDA")
    torch.cuda.synchronize()
    emit("clip_load", seconds=perf_counter() - load_start)
    inputs = {}
    work = run / "data"
    if args.mode == "pilot":
        (work / ANNOTATION).parent.mkdir(parents=True)
        shutil.copyfile(annotation, work / ANNOTATION)
        (work / "other_datasets/ucf_videos").symlink_to(source / "other_datasets/ucf_videos", target_is_directory=True)
    for video, name in files:
        details = {}
        features, indices, pts = extract_video(video, vision, details)
        if args.mode == "competition":
            if any(end >= details["decord_frames"] for _, end in labels.get(name, ())):
                raise ValueError(f"Label outside decoded frame range: {name}")
            if any(not (0 <= t0 < t1) for t0, t1 in pts) or any(b[0] < a[0] for a, b in zip(pts, pts[1:])):
                raise ValueError(f"Invalid sampled timestamps: {name}")
            target = run / "features" / f"{name}.npy"
        else:
            target = work / "other_datasets/ucf_features" / f"{name}.npy"
        target.parent.mkdir(parents=True, exist_ok=True)
        np.save(target, features)
        (target.with_suffix(".json")).write_text(json.dumps({"frame_indices": indices, "pts_seconds": pts,
            "video_sha256": sha256(video), **details}, indent=2), encoding="utf-8")
        inputs[name] = target
        emit("clip", video=name, feature_bytes=target.stat().st_size, **details)
    del vision
    torch.cuda.empty_cache()

    if args.mode == "pilot":
        os.chdir(ROOT)
        start = perf_counter()
        evaluate(work, profile=True)
        emit("ucf_evaluation_total", seconds=perf_counter() - start)
    else:
        from official_entry import load_released_model
        os.chdir(ROOT)
        model = load_released_model()
        for name, target in inputs.items():
            values = np.load(target, allow_pickle=False)
            curves = {"cap_bin_logits": [], "cap_sim_mat": []}
            duration = 0.0
            torch.cuda.reset_peak_memory_stats()
            query = translations[queries[name]].strip()
            for start in range(0, len(values), 512):
                block = torch.as_tensor(values[start:start + 512], device="cuda", dtype=torch.float32)
                batch = {"v_feat": block[None], "v_feat_l": torch.tensor([len(block)], device="cuda")}
                output, elapsed = timed_cuda(torch, model, batch=batch, query_captions=[query])
                duration += elapsed
                for key, shape in (("cap_bin_logits", (1, len(block))), ("cap_sim_mat", (1, len(block), 1))):
                    verify_tensor(output[key], shape)
                    curves[key].append(output[key][0].cpu().numpy())
            output = {key: np.concatenate(values) for key, values in curves.items()}
            target_dir = run / "scores"
            target_dir.mkdir(exist_ok=True)
            np.savez(target_dir / f"{name}.npz", **output)
            emit("competition", video=name, query=queries[name], model_query=query, has_target=name in labels,
                 forward_s=duration, peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(),
                 peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved())
    emit("finished", run_file_bytes=sum(p.stat().st_size for p in run.rglob("*") if p.is_file()),
         free_bytes=shutil.disk_usage(run).free)


def main():
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("pilot", "competition"))
    parser.add_argument("data", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("--query-map", type=Path)
    args = parser.parse_args()
    if args.mode == "competition" and args.query_map is None:
        parser.error("competition requires a frozen --query-map")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["MPLBACKEND"] = "Agg"
    from lightning import seed_everything
    seed_everything(7)
    with torch.inference_mode():
        process(args)


if __name__ == "__main__":
    main()
