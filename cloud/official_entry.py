"""Launch pinned author entry points with cloud paths and CLIP API compatibility."""
import argparse
from contextlib import contextmanager, ExitStack
import json
from time import perf_counter
from inspect import signature
import os
from pathlib import Path
import runpy
import sys
from unittest.mock import patch

from workspace import ROOT


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise RuntimeError(f"Pinned extractor no longer matches: {old!r}")
    return source.replace(old, new, 1)


def extract(data_root):
    entry = ROOT / "tools" / "extract_feat_clip.py"
    source = entry.read_text(encoding="utf-8")
    source = replace_once(source, "    'data/train_videos',\n    'data/test_videos',",
                          "    str(DATA_ROOT / 'other_datasets' / 'ucf_videos'),")
    source = replace_once(source, "Path('ViT-B-16-features')",
                          "DATA_ROOT / 'other_datasets' / 'ucf_features'")
    source = replace_once(source, "torch.device('cuda:1')", "torch.device('cuda:0')")
    source = replace_once(source, "clip.load('ViT-B/16',", "clip.load(str(CLIP_VISION),")
    source = replace_once(source, "    wait(futures)", "    for future in futures:\n        future.result()")
    exec(compile(source, str(entry), "exec"), {
        "__name__": "__main__", "__file__": str(entry), "DATA_ROOT": data_root,
        "CLIP_VISION": ROOT / "ckpts" / "ViT-B-16.pt",
    })


@contextmanager
def model_compatibility(profile=False, prediction_stream=None):
    from transformers import AutoTokenizer, CLIPConfig, CLIPTextModel

    clip_text = ROOT / 'ckpts' / 'clip16'
    original_tokenizer = AutoTokenizer.from_pretrained

    def load_tokenizer(path, *args, **kwargs):
        if path != 'openai/clip-vit-base-patch16':
            raise RuntimeError(f'Unexpected tokenizer source: {path}')
        return original_tokenizer(clip_text, *args, local_files_only=True, **kwargs)

    original_load = CLIPTextModel.from_pretrained

    def drop_removed_kwarg(_module, args, kwargs):
        kwargs.pop("return_dict", None)
        return args, kwargs

    def load_text(path, *args, **kwargs):
        if path != 'openai/clip-vit-base-patch16':
            raise RuntimeError(f'Unexpected CLIP source: {path}')
        config = CLIPConfig.from_pretrained(clip_text, local_files_only=True).text_config
        model, info = original_load(clip_text, *args, config=config, local_files_only=True, output_loading_info=True, **kwargs)
        if info["missing_keys"] or info["mismatched_keys"] or info["error_msgs"]:
            raise RuntimeError(f"CLIP text initialization mismatch: {info}")
        encoder = model.text_model.encoder
        if "return_dict" not in signature(encoder.forward).parameters:
            encoder.register_forward_pre_hook(drop_removed_kwarg, with_kwargs=True)
        return model

    from src.models.LaGoVAD import LaGoVADLightModel
    original_state_load = LaGoVADLightModel.load_state_dict

    def load_and_check(self, state_dict, *args, **kwargs):
        result = original_state_load(self, state_dict, *args, **kwargs)
        other_missing = [key for key in result.missing_keys if not key.startswith("clip_text_model.model.")]
        print(f"Checkpoint keys={len(state_dict)} CLIP text keys external={len(result.missing_keys)} "
              f"unexpected={len(result.unexpected_keys)}", flush=True)
        if other_missing or result.unexpected_keys:
            raise RuntimeError(f"Checkpoint mismatch: missing={other_missing}, unexpected={result.unexpected_keys}")
        return result

    from models.LaGoVAD import LaGoVADLightModel as ConfigModel

    current_video = None
    feature_start = 0

    def profile_forward(original):
        def forward(self, *args, **kwargs):
            nonlocal feature_start
            import torch

            feat = kwargs["batch"]["v_feat"]
            assert feat.device.type == "cuda"
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = perf_counter()
            output = original(self, *args, **kwargs)
            torch.cuda.synchronize()
            seconds = perf_counter() - start
            for name in ("cls_bin_logits", "cls_sim_mat"):
                scores = output[name]
                if scores.device.type != "cuda" or not scores.isfinite().all().item():
                    raise RuntimeError(f"Invalid evaluation tensor: {name}, {scores.device}")
            peak_allocated = torch.cuda.max_memory_allocated()
            peak_reserved = torch.cuda.max_memory_reserved()
            scores = output["cls_bin_logits"][0].detach().sigmoid().cpu().tolist()
            if current_video is None or len(scores) != feat.shape[1]:
                raise RuntimeError("Missing video ID or unexpected score count")
            record = {
                "stage": "ucf_forward_block",
                "video": current_video,
                "feature_start": feature_start,
                "steps": len(scores),
                "anomaly_scores": scores,
                "forward_s": seconds,
                "peak_cuda_allocated_bytes": peak_allocated,
                "peak_cuda_reserved_bytes": peak_reserved,
            }
            print(json.dumps(record, allow_nan=False), file=prediction_stream, flush=True)
            feature_start += len(scores)
            return output
        return forward

    with ExitStack() as stack:
        if profile:
            from src.datasets.UCFCrime import UCFCrimeDataset
            get_full_item = UCFCrimeDataset.get_full_item

            def remember_video(dataset, index):
                nonlocal current_video, feature_start
                item = get_full_item(dataset, index)
                current_video = Path(item["video_path"]).stem
                feature_start = 0
                return item

            stack.enter_context(patch.object(UCFCrimeDataset, "get_full_item", remember_video))
        stack.enter_context(patch.object(CLIPTextModel, 'from_pretrained', side_effect=load_text))
        stack.enter_context(patch.object(AutoTokenizer, 'from_pretrained', side_effect=load_tokenizer))
        for cls in {ConfigModel, LaGoVADLightModel}:
            stack.enter_context(patch.object(cls, "load_state_dict", load_and_check))
            if profile:
                stack.enter_context(patch.object(cls, "forward", profile_forward(cls.forward)))
        yield


def evaluate(data_root, profile=False, prediction_stream=None):
    entry = ROOT / "src" / "full_length_eval.py"
    sys.argv = [str(entry), "--config", "ckpts/config.yaml", "--ckpt", "ckpts/best.ckpt",
                "--dataset", "ucf", "--data_root", str(data_root)]
    with model_compatibility(profile, prediction_stream):
        runpy.run_path(str(entry), run_name="__main__")


def load_released_model():
    import yaml
    from src.full_length_eval import build_model

    with model_compatibility():
        config = yaml.safe_load((ROOT / "ckpts/config.yaml").read_text(encoding="utf-8"))
        model = build_model(config, str(ROOT / "ckpts/best.ckpt"))
    if {p.device.type for p in model.parameters()} != {"cuda"}:
        raise RuntimeError("Released model parameters are not on CUDA")
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["extract", "evaluate"])
    parser.add_argument("data_root", type=Path)
    parser.add_argument("--predictions", type=Path, help="Save evaluated UCF score blocks as JSON lines")
    args = parser.parse_args()
    if args.predictions and args.stage != "evaluate":
        parser.error("--predictions requires evaluate")
    predictions = args.predictions.resolve() if args.predictions else None
    data_root = args.data_root.resolve()
    os.chdir(ROOT)
    sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
    import torch
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise SystemExit("Expose exactly one CUDA GPU with CUDA_VISIBLE_DEVICES")
    if args.stage == "extract":
        extract(data_root)
    elif predictions:
        with predictions.open("x", encoding="utf-8") as stream:
            evaluate(data_root, profile=True, prediction_stream=stream)
    else:
        evaluate(data_root)


if __name__ == "__main__":
    main()
