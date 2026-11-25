"""Check the AutoDL RTX 3090 environment, optionally load pinned weights, and exit."""
import argparse
from importlib.metadata import version
import json
import os
import re
import subprocess
import sys

from workspace import ROOT, verify_author, verify_weights

REQUIRED = {
    "torch": "2.6.0+cu124", "torchvision": "0.21.0+cu124", "transformers": "4.56.0",
    "lightning": "2.3.3", "torchmetrics": "1.4.0.post0", "decord": "0.6.0",
}


def check_environment():
    import torch

    installed = {name: version(name) for name in REQUIRED}
    if installed != REQUIRED or sys.version_info[:3] != (3, 11, 9) or torch.version.cuda != "12.4":
        raise RuntimeError(f"Unexpected environment: {installed}, {sys.version}, CUDA {torch.version.cuda}")
    import decord  # Verify native dependencies are loadable.
    import torchvision
    import lightning

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Expected exactly one visible CUDA GPU")
    gpu = torch.cuda.get_device_name(0)
    if not re.search(r"\bRTX 3090\b(?!\s*Ti\b)", gpu) or torch.cuda.get_device_capability(0) != (8, 6):
        raise RuntimeError(f"Expected RTX 3090 (SM 8.6), got {gpu}")
    for executable in ("ffmpeg", "ffprobe"):
        banner = subprocess.check_output([executable, "-version"], text=True).splitlines()[0]
        if not re.search(r"\bversion 4\.3(?:\s|[.-])", banner):
            raise RuntimeError(f"Unexpected {executable} build: {banner}")
    matrix = torch.ones((8, 8), device="cuda:0")
    if not bool(((matrix @ matrix) == 8).all()):
        raise RuntimeError("CUDA matrix check failed")
    return installed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--load-models", action="store_true", help="Load CLIP and LaGoVAD without video inference")
    args = parser.parse_args()
    head = verify_author()
    installed = check_environment()
    verify_weights()
    print(json.dumps({"author_commit": head, "author_root": str(ROOT), "python": sys.version,
                      "packages": installed, "weights": "SHA-256 verified"}, indent=2), flush=True)
    if not args.load_models:
        return

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["MPLBACKEND"] = "Agg"
    sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
    import torch
    from official_entry import load_released_model
    from src.models import clip

    torch.cuda.reset_peak_memory_stats()
    model = load_released_model()
    vision, _ = clip.load(str(ROOT / "ckpts/ViT-B-16.pt"), device=torch.device("cuda:0"), jit=True)
    for name, module in (("LaGoVAD", model), ("CLIP", vision)):
        if {tensor.device.type for tensor in (*module.parameters(), *module.buffers())} != {"cuda"}:
            raise RuntimeError(f"{name} has parameters or buffers outside CUDA")
    print(f"CLIP and LaGoVAD loaded on CUDA, peak allocated {torch.cuda.max_memory_allocated()} bytes.",
          flush=True)


if __name__ == "__main__":
    main()
