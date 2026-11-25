"""Evaluate frozen CLIP prompt contrast on verified cached Avenue features."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from avenue_transfer import ALL_IDS, NORMAL, QUERY, metrics, sha256, write_json
from official_entry import ROOT
from src.models import clip
from workspace import verify_author, verify_weights


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    spec = json.loads((args.cache / "specification.json").read_text())
    if spec["author"] != verify_author() or (spec["query"], spec["normal"]) != (QUERY, NORMAL):
        raise RuntimeError("Unexpected cached author or prompt configuration")
    verify_weights()
    with torch.no_grad():
        model, _ = clip.load(str(ROOT / "ckpts/ViT-B-16.pt"), device=torch.device("cuda:0"), jit=True)
        text = F.normalize(model.encode_text(clip.tokenize([QUERY, NORMAL]).to("cuda:0")).float(), dim=-1)
        all_labels = []
        all_scores = {}
        records = []
        for index in ALL_IDS:
            path = args.cache / f"{index:02d}.npz"
            metadata = json.loads(path.with_suffix(".json").read_text())
            if sha256(path) != metadata["tensor_sha256"]:
                raise RuntimeError(f"Feature cache checksum changed for {index:02d}")
            with np.load(path, allow_pickle=False) as item:
                labels = item["labels"]
                steps = item["frame_indices"]
                features = torch.as_tensor(item["clip_fp16"], dtype=torch.float32, device="cuda:0")
                similarities = (F.normalize(features, dim=-1) @ text.T).cpu().numpy()
            if similarities.shape != (len(steps), 2) or not np.isfinite(similarities).all():
                raise ValueError(f"Invalid similarity output for {index:02d}")
            mapping = np.searchsorted((steps[1:] + steps[:-1]) / 2, np.arange(len(labels)), side="right")
            scores = {"clip_anomaly_cosine": similarities[mapping, 0],
                      "clip_prompt_contrast": similarities[mapping, 0] - similarities[mapping, 1]}
            all_labels.append(labels)
            for name, curve in scores.items():
                all_scores.setdefault(name, []).append(curve)
            records.append({"id": index, "frames": len(labels), "positives": int(labels.sum()),
                            "metrics": {name: metrics(curve, labels) for name, curve in scores.items()}})
        labels = np.concatenate(all_labels)
        summary = {}
        for name, curves in all_scores.items():
            summary[name] = metrics(np.concatenate(curves), labels)
            available = [row["metrics"][name]["roc_auc"] for row in records
                         if row["metrics"][name]["roc_auc"] is not None]
            summary[name]["macro_video_roc_auc"] = float(np.mean(available))
        write_json(args.output, {"cache_spec_sha256": sha256(args.cache / "specification.json"),
                                 "frames": len(labels), "peak_mib": torch.cuda.max_memory_allocated() / 2**20,
                                 "metrics": summary, "per_video": records})
        print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
