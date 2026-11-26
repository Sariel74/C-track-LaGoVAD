"""Extract frozen high-dimensional video and language features for phase 3."""
import argparse
import json
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F
import transformers
from transformers import AutoModel, AutoProcessor, XCLIPModel, XCLIPProcessor

from extract_scores import VARIANTS, WINDOW, clock, digest, feature_tensor, read_frames

NORMAL = {"en": "A scene with ordinary activity and no unusual event.",
          "zh": "场景中进行着日常活动，没有发生异常事件。"}


def peak_rss_mib():
    if __import__("os").name == "nt":
        import ctypes
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD)] + [
                (key, ctypes.c_size_t) for key in
                ("peak_working", "working", "peak_paged", "paged", "peak_nonpaged", "nonpaged", "pagefile", "peak_pagefile")
            ]

        stats = Counters()
        stats.cb = ctypes.sizeof(stats)
        api = ctypes.WinDLL("kernel32", use_last_error=True)
        api.GetCurrentProcess.restype = wintypes.HANDLE
        api.K32GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
        if not api.K32GetProcessMemoryInfo(api.GetCurrentProcess(), ctypes.byref(stats), stats.cb):
            raise ctypes.WinError(ctypes.get_last_error())
        return stats.peak_working / 2**20
    import resource
    import sys
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (2**20 if sys.platform == "darwin" else 1024)


class Encoder:
    def __init__(self, xclip, siglip, device):
        self.device = device
        self.xproc = XCLIPProcessor.from_pretrained(xclip, local_files_only=True)
        self.xmodel = XCLIPModel.from_pretrained(xclip, local_files_only=True, use_safetensors=True).to(device).eval()
        self.sproc = AutoProcessor.from_pretrained(siglip, local_files_only=True)
        self.smodel = AutoModel.from_pretrained(siglip, local_files_only=True, use_safetensors=True).to(device).eval()
        if self.xmodel.config.vision_config.num_frames != len(WINDOW):
            raise ValueError("Expected the frozen eight-frame X-CLIP checkpoint")

    @torch.inference_mode()
    def encode(self, frames, centers, queries):
        device = self.device
        start = clock(device)
        xt = self.xproc(text=queries, padding=True, truncation=True, max_length=77, return_tensors="pt")
        st = self.sproc(text=[q.lower() for q in queries], padding="max_length", max_length=64,
                        truncation=True, return_tensors="pt")
        xtext = feature_tensor(self.xmodel.get_text_features(**xt.to(device)))
        stext = feature_tensor(self.smodel.get_text_features(**st.to(device)))
        indices = np.clip(centers[:, None] + WINDOW, 0, len(frames)-1)
        xframes, clips = [], []
        order_probe = None
        for group in np.array_split(indices, (len(indices)+1)//2):
            pixels = self.xproc.image_processor([[frames[i] for i in window] for window in group],
                                               return_tensors="pt")["pixel_values"].to(device)
            mit = self.video_features(pixels)
            xframes.append(mit.last_hidden_state)
            clips.append(mit.pooler_output)
            if order_probe is None:
                reversed_clips = self.video_features(pixels.flip(1)).pooler_output
                order_probe = float((1-F.cosine_similarity(mit.pooler_output, reversed_clips)).mean())
        x_seconds = clock(device)-start
        start = clock(device)
        sframes = []
        for group in np.array_split(centers, (len(centers)+15)//16):
            image = self.sproc(images=[frames[i] for i in group], return_tensors="pt").to(device)
            sframes.append(feature_tensor(self.smodel.get_image_features(**image)))
        features = dict(xframes=torch.cat(xframes), xclips=torch.cat(clips), sframes=torch.cat(sframes),
                        xtext=xtext, stext=stext)
        if any(not torch.isfinite(x).all() for x in features.values()):
            raise RuntimeError("Non-finite backbone embedding")
        timings = dict(xclip_seconds=x_seconds, siglip_seconds=clock(device)-start, reversal_cosine_distance=order_probe)
        return {k: F.normalize(v.float(), dim=-1).cpu().numpy() for k,v in features.items()}, timings

    def video_features(self, pixels):
        vision = self.xmodel.vision_model(pixel_values=pixels.flatten(0, 1), return_dict=True).pooler_output
        tokens = self.xmodel.visual_projection(vision).reshape(len(pixels), len(WINDOW), -1)
        return self.xmodel.mit(tokens, return_dict=True)


def identity(xclip, siglip):
    return dict(xclip=digest(xclip/"model.safetensors"), siglip2=digest(siglip/"model.safetensors"),
                xclip_config=digest(xclip/"config.json"), siglip_config=digest(siglip/"config.json"),
                extractor=digest(Path(__file__)), torch=str(torch.__version__),
                transformers=transformers.__version__, window=WINDOW.tolist(), frame_step=8, first_center=4)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "manifest", "xclip", "siglip", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--only")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    raw = args.manifest.read_bytes()
    videos = [v for v in json.loads(raw)["videos"] if args.only is None or v["id"] == args.only]
    if not videos:
        raise ValueError("No videos selected")
    settings = dict(**identity(args.xclip, args.siglip), manifest=sha256(raw).hexdigest(), device=str(device), threads=args.threads)
    args.output.mkdir(parents=True, exist_ok=True)
    meta = args.output/"settings.json"
    if meta.exists() and json.loads(meta.read_bytes()) != settings:
        raise ValueError("Cache identity changed")
    meta.write_text(json.dumps(settings, indent=2)+"\n", encoding="utf-8")
    pending = [v for v in videos if not (args.output/f"{v['id']}.npz").exists()]
    if not pending:
        return
    encoder = Encoder(args.xclip, args.siglip, device)
    for video in pending:
        start = perf_counter()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        path = args.root/video["file"]
        if digest(path) != video["sha256"]:
            raise ValueError(f"Media SHA mismatch for {video['id']}")
        frames = read_frames(path, video["frame_count"], video["fps"])
        decode = perf_counter()-start
        centers = np.arange(4, len(frames), 8)
        variants = VARIANTS if video["split"] == "holdout" else ("en",)
        keys = [(q["category"], lang) for q in video["queries"] for lang in variants]
        queries = [q["text"][lang] for q in video["queries"] for lang in variants]
        features, timings = encoder.encode(frames, centers, [*queries, *NORMAL.values()])
        timing = dict(id=video["id"], frames=len(frames), centers=len(centers), elapsed_seconds=perf_counter()-start,
                      decode_seconds=decode, cumulative_peak_rss_mib=peak_rss_mib(),
                      peak_device_mib=torch.cuda.max_memory_allocated(device)/2**20 if device.type == "cuda" else None,
                      **timings)
        target = args.output/f"{video['id']}.npz"
        partial = target.with_suffix(".partial.npz")
        np.savez_compressed(partial, **features, query_keys=keys, centers=centers, timing=json.dumps(timing))
        partial.replace(target)
        print(json.dumps(timing), flush=True)


if __name__ == "__main__":
    main()
