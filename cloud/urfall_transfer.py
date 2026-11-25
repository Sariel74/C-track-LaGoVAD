"""Frozen video-level check on eight labeled UR Fall Detection RGB sequences."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
from time import perf_counter
from zipfile import ZipFile

import numpy as np
import torch
import torch.nn.functional as F
from torchmetrics.functional.classification import binary_auroc, binary_average_precision

from diagnostic_run import extract_video, timed_cuda, verify_tensor
from official_entry import ROOT, load_released_model
from preflight import check_environment
from src.datasets.UCFCrime import DEFAULT_CLASSES
from src.models import clip
from src.models.LaGoVAD.verbalizer import DatasetSpecVerbalizer
from workspace import verify_author, verify_weights


FALL = "A person suddenly falls onto the floor."
NORMAL = "A person performs ordinary daily activities indoors."
GENERIC = "An unusual activity is happening in the room."
IDS = [f"{group}-{n:02d}" for group in ("adl", "fall") for n in range(1, 5)]


def convert(source, video, sample):
    pattern = re.compile(rf"{sample}-cam0-rgb-(\d+)\.png")
    with ZipFile(source) as archive:
        members = []
        for item in archive.infolist():
            match = pattern.fullmatch(Path(item.filename).name)
            if match:
                members.append((int(match[1]), item))
        members.sort(key=lambda pair: pair[0])
        if [index for index, _ in members] != list(range(1, len(members) + 1)) or not members:
            raise ValueError(f"Noncontiguous image sequence: {source.name}")
        if len(members) > 2500 or any(not 0 < info.file_size <= 4_000_000 for _, info in members):
            raise ValueError(f"Unexpected image size: {source.name}")
        partial = video.with_name(video.stem + ".partial.mp4")
        cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "image2pipe", "-framerate", "30",
               "-c:v", "png", "-i", "pipe:0", "-an", "-c:v", "mpeg4", "-q:v", "2", str(partial)]
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as encoder:
            for _, info in members:
                encoder.stdin.write(archive.read(info))
            encoder.stdin.close()
            if encoder.wait() != 0:
                raise RuntimeError(f"Conversion failed: {source.name}")
        partial.replace(video)
    return len(members)


def scores(model, classes, text_vectors, visual):
    streams = {name: [] for name in ("ucf_class_binary", "generic_binary", "fall_binary",
                                     "fall_similarity", "fall_vs_normal", "clip_fall_vs_normal")}
    seconds = 0.0
    for start in range(0, len(visual), 512):
        visual_block = torch.as_tensor(visual[start:start + 512], device="cuda:0", dtype=torch.float32)
        batch = {"v_feat": visual_block[None], "v_feat_l": torch.tensor([len(visual_block)], device="cuda:0")}
        generic, s0 = timed_cuda(torch, model, batch=batch, class_names=classes, query_captions=[GENERIC])
        fall, s1 = timed_cuda(torch, model, batch=batch, query_captions=[FALL])
        pair, s2 = timed_cuda(torch, model, batch=batch, query_captions=[FALL, NORMAL])
        clip_sim, s3 = timed_cuda(torch, lambda x: F.normalize(x, dim=-1) @ text_vectors.T, visual_block)
        seconds += s0 + s1 + s2 + s3
        for name, result in (
            ("ucf_class_binary", generic["cls_bin_logits"].sigmoid()[0]),
            ("generic_binary", generic["cap_bin_logits"].sigmoid()[0]),
            ("fall_binary", fall["cap_bin_logits"].sigmoid()[0]),
            ("fall_similarity", pair["cap_sim_mat"][0, :, 0]),
            ("fall_vs_normal", pair["cap_sim_mat"][0, :, 0] - pair["cap_sim_mat"][0, :, 1]),
            ("clip_fall_vs_normal", clip_sim[:, 0] - clip_sim[:, 1]),
        ):
            verify_tensor(result, (len(visual_block),))
            streams[name].append(result.float().cpu().numpy())
    return {name: np.concatenate(parts) for name, parts in streams.items()}, seconds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archives", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if any(not (args.archives / f"{sample}.zip").is_file() for sample in IDS):
        raise FileNotFoundError("All eight fixed RGB archives must exist before evaluation")
    args.output.mkdir(parents=True, exist_ok=False)
    with torch.no_grad():
        check_environment()
        author = verify_author()
        verify_weights()
        vision, _ = clip.load(str(ROOT / "ckpts/ViT-B-16.pt"), device=torch.device("cuda:0"), jit=True)
        text_vectors = F.normalize(vision.encode_text(clip.tokenize([FALL, NORMAL]).cuda()).float(), dim=-1)
        model = load_released_model()
        verbalizer = DatasetSpecVerbalizer()
        verbalizer.set_dataset("ucf")
        classes = verbalizer(DEFAULT_CLASSES)
        records = []
        for sample in IDS:
            start = perf_counter()
            source = args.archives / f"{sample}.zip"
            video = args.output / f"{sample}.mp4"
            frames = convert(source, video, sample)
            convert_seconds = perf_counter() - start
            torch.cuda.reset_peak_memory_stats()
            timing = {}
            visual, frame_ids, pts = extract_video(video, vision, timing)
            if timings_wrong(timing, frames, frame_ids, pts):
                raise ValueError(f"Frame mismatch: {sample}")
            curves, forward = scores(model, classes, text_vectors, visual)
            np.savez_compressed(args.output / f"{sample}.npz", clip_fp16=visual,
                                frame_indices=np.asarray(frame_ids), timestamps=np.asarray(pts), **curves)
            item = {"id": sample, "label": int(sample.startswith("fall-")), "frames": frames,
                    "timing": timing, "convert_seconds": convert_seconds, "forward_seconds": forward,
                    "total_seconds": perf_counter() - start,
                    "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
                    "archive_sha256": file_hash(source),
                    "scores": {name: float(curve.max()) for name, curve in curves.items()}}
            records.append(item)
            print(json.dumps(item), flush=True)
        labels = torch.tensor([item["label"] for item in records])
        methods = {}
        for name in records[0]["scores"]:
            pred = torch.tensor([item["scores"][name] for item in records], dtype=torch.float64)
            methods[name] = {"roc_auc": float(binary_auroc(pred, labels)),
                             "ap": float(binary_average_precision(pred, labels))}
        summary = {"author": author, "aggregation": "sequence maximum", "prompts": [GENERIC, FALL, NORMAL],
                   "synthetic_container_fps": 30, "metrics": methods, "per_video": records}
        (args.output / "summary.json").write_text(json.dumps(summary, allow_nan=False, indent=2) + "\n")
        print(json.dumps(methods), flush=True)


def timings_wrong(timing, frames, indices, pts):
    return (timing["decord_frames"] != frames or len(pts) != len(indices)
            or indices != list(range(4, timing["author_effective_frames"], 8)))


def file_hash(path):
    with path.open("rb") as stream:
        return sha256_stream(stream)


def sha256_stream(stream):
    digest = sha256()
    while block := stream.read(1024 * 1024):
        digest.update(block)
    return digest.hexdigest()


if __name__ == "__main__":
    main()
