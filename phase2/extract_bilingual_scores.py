"""Cache frozen CLIP, released LaGoVAD and X-CLIP scores on Phase 2 video queries."""
import argparse
from hashlib import file_digest, sha256
import json
from pathlib import Path
from time import perf_counter

import av
import numpy as np
import torch
from torch.nn import functional as F
from transformers import AutoModel, AutoProcessor, CLIPTokenizerFast, XCLIPModel, XCLIPProcessor

from avenue_baseline import caption_output, load_models

NORMAL_QUERY = "Ordinary activity on a street or sidewalk."
GENERIC_QUERY = "An unusual event or unusual behavior in a surveillance video."
STREAMS = ("lagovad", "clip", "xclip", "clip_normal_margin", "anomaly_prior", "motion", "siglip2")
WINDOW = np.arange(-9, 13, 3)
VARIANTS = ("en", "zh", "alt_en", "alt_zh")


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def feature_tensor(result):
    # Transformers versions vary in whether get_*_features returns a structured result.
    return result if isinstance(result, torch.Tensor) else result.pooler_output


def checked(result, shape):
    if result.shape != shape or not torch.isfinite(result).all():
        raise RuntimeError(f"Expected finite tensor {shape}, got {tuple(result.shape)}")
    return result


def clock(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    if device.type == "xpu":
        torch.xpu.synchronize(device)
    return perf_counter()


def read_frames(path, expected_length, fps):
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        if float(stream.average_rate) != fps:
            raise ValueError(f"Unexpected FPS in {path.name}")
        frames = [f.to_ndarray(format="rgb24") for f in container.decode(stream)]
    if len(frames) != expected_length:
        raise ValueError(f"Decoding length changed in {path.name}")
    return frames


class Scorer:
    def __init__(self, device, xclip_path, siglip_path):
        from avenue_baseline import ROOT
        self.device = device
        self.lago, self.clip, self.image_processor = load_models(device)
        self.clip_tokenizer = CLIPTokenizerFast.from_pretrained(ROOT/"clip16", local_files_only=True)
        self.xclip_proc = XCLIPProcessor.from_pretrained(xclip_path, local_files_only=True)
        self.xclip = XCLIPModel.from_pretrained(xclip_path, local_files_only=True, use_safetensors=True).to(device).eval()
        self.siglip_proc = AutoProcessor.from_pretrained(siglip_path, local_files_only=True)
        self.siglip = AutoModel.from_pretrained(siglip_path, local_files_only=True, use_safetensors=True).to(device).eval()
        if self.xclip.config.vision_config.num_frames != len(WINDOW):
            raise ValueError("X-CLIP does not match the 8-frame pretrained model")

    @torch.inference_mode()
    def run(self, frames, centers, queries):
        device = self.device
        starts = clock(device)
        visual = []
        for batch in np.array_split(centers, max(1, -(-len(centers)//32))):
            p = self.image_processor(images=[frames[i] for i in batch], return_tensors="pt",
                                    size={"height":224,"width":224}, do_center_crop=False)
            z = feature_tensor(self.clip.get_image_features(pixel_values=p.pixel_values.to(device)))
            visual.append(checked(z, (len(batch),512)).float())
        visual = torch.cat(visual)
        prompt = [*queries, NORMAL_QUERY]
        tokens = self.clip_tokenizer(prompt, return_tensors="pt", padding=True, truncation=True, max_length=77).to(device)
        text = feature_tensor(self.clip.get_text_features(**tokens))
        norms = F.normalize(visual, dim=-1)
        cosine = (norms @ F.normalize(text, dim=-1).T).T
        motion = 1 - (norms[1:]*norms[:-1]).sum(dim=-1)
        motion = torch.cat([torch.zeros(1, device=device), motion])
        clip_s = clock(device)-starts

        starts = clock(device)
        prior = []
        lagoon = []
        for block in visual.split(512):
            g = caption_output(self.lago, block, [GENERIC_QUERY])["cap_bin_logits"]
            prior.append(checked(g, (1,len(block)))[0])
            scores = [caption_output(self.lago, block, [q])["cap_bin_logits"] for q in queries]
            lagoon.append(torch.cat([checked(s, (1,len(block))) for s in scores]))
        prior = torch.cat(prior)
        lagoon = torch.cat(lagoon, dim=1)
        lagoon_s = clock(device)-starts

        starts = clock(device)
        x_text = self.xclip_proc(text=queries, padding=True, truncation=True, max_length=77, return_tensors="pt").to(device)
        windows = np.clip(centers[:,None] + WINDOW, 0, len(frames)-1)
        out = []
        for begin in range(0, len(windows), 2):
            group = windows[begin:begin+2]
            pixels = self.xclip_proc.image_processor(
                [[frames[k] for k in window] for window in group], return_tensors="pt"
            )["pixel_values"].to(device)
            value = self.xclip(pixel_values=pixels, **x_text).logits_per_video
            out.append(checked(value, (len(group),len(queries))).T)
        x_logits = torch.cat(out, dim=1)
        xclip_s = clock(device)-starts
        starts = clock(device)
        siglip_tokens = self.siglip_proc(text=[q.lower() for q in queries], padding="max_length", max_length=64,
                                         truncation=True, return_tensors="pt").to(device)
        siglip_text = F.normalize(feature_tensor(self.siglip.get_text_features(**siglip_tokens)).float(), dim=-1)
        siglip_out = []
        for batch in np.array_split(centers, max(1, -(-len(centers)//32))):
            image = self.siglip_proc(images=[frames[i] for i in batch], return_tensors="pt").to(device)
            image_features = F.normalize(feature_tensor(self.siglip.get_image_features(**image)).float(),dim=-1)
            siglip_out.append(checked(image_features @ siglip_text.T,(len(batch),len(queries))).T)
        siglip_scores = torch.cat(siglip_out,dim=1)
        siglip_s = clock(device)-starts
        result = torch.stack((lagoon,cosine[:-1],x_logits,cosine[:-1]-cosine[-1],
                              prior.expand(len(queries),-1),motion.expand(len(queries),-1),siglip_scores), dim=-1)
        return result.float().cpu().numpy(), {"clip":clip_s, "lagovad":lagoon_s, "xclip":xclip_s,"siglip2":siglip_s}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("xclip", type=Path)
    parser.add_argument("siglip", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", choices=("cpu","xpu","cuda"), required=True)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--bilingual-fit", action="store_true", help="Score canonical English and Chinese on fit/dev")
    parser.add_argument("--only", help="Smoke test on one manifest video ID")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    if device.type != "cpu" and not getattr(torch, device.type).is_available():
        raise RuntimeError(f"Requested {device} is unavailable")
    raw = args.manifest.read_bytes()
    rows = json.loads(raw)["videos"]
    selected = [r for r in rows if args.only is None or r["id"] == args.only]
    if not selected:
        raise ValueError("Empty manifest selection")
    args.output.mkdir(parents=True, exist_ok=True)
    identity = {"manifest":sha256(raw).hexdigest(), "score_code":digest(Path(__file__)),
                "xclip":digest(args.xclip/"model.safetensors"), "siglip2":digest(args.siglip/"model.safetensors"),
                "device":str(device),
                "torch":torch.__version__, "streams":list(STREAMS), "variants":list(VARIANTS),
                "bilingual_fit":args.bilingual_fit}
    settings = args.output / "settings.json"
    if settings.exists() and json.loads(settings.read_bytes()) != identity:
        raise ValueError("Cache settings differ, choose an independent directory")
    settings.write_text(json.dumps(identity,indent=2)+"\n",encoding="utf-8")
    if all((args.output/f"{row['id']}.npz").exists() for row in selected):
        return
    scorer = Scorer(device,args.xclip,args.siglip)
    for row in selected:
        target = args.output / f"{row['id']}.npz"
        if target.exists():
            continue
        if device.type != "cpu":
            getattr(torch,device.type).reset_peak_memory_stats(device)
        start = clock(device)
        media = args.root / row["file"]
        if digest(media) != row["sha256"]:
            raise ValueError(f"Media SHA mismatch {row['id']}")
        frames = read_frames(media,row["frame_count"],row["fps"])
        decoded_s = clock(device)-start
        centers = np.arange(4,len(frames),8)
        # Non-English and alternate phrasing are held-out checks, never fitting inputs.
        variants = VARIANTS if row["split"] == "holdout" else (("en", "zh") if args.bilingual_fit else ("en",))
        query_keys = [(query["category"],variant) for query in row["queries"] for variant in variants]
        prompts = [q["text"][lang] for q in row["queries"] for lang in variants]
        score,timing = scorer.run(frames,centers,prompts)
        elapsed = clock(device)-start
        peak = getattr(torch,device.type).max_memory_allocated(device)/2**20 if device.type != "cpu" else None
        summary = dict(id=row["id"], frames=len(frames), centers=len(centers), elapsed_s=elapsed,
                       decode_s=decoded_s, model_seconds=timing, peak_device_mib=peak)
        tmp = target.with_suffix(".partial.npz")
        np.savez_compressed(tmp, centers=centers, scores=score, query_keys=query_keys,
                            timing=json.dumps(summary,allow_nan=False))
        tmp.replace(target)
        print(json.dumps(summary,allow_nan=False),flush=True)


if __name__ == "__main__":
    main()
