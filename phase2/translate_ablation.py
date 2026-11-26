"""Compare raw Chinese, offline machine translation and reference English with a frozen head."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from transformers import MarianMTModel, MarianTokenizer

from competition_metrics import decoder, evaluate
from extract_scores import STREAMS, Scorer, digest, read_frames
from fit_compare import PROTOCOLS, curve, read_splits, save_predictions

REVISION = "cf109095479db38d6df799875e34039d4938aaa6"
WEIGHT = "9d8ceb91d103ef89400c9d9d62328b4858743cf8924878aee3b8afc594242ce0"
PAIRS = (("zh", "en"), ("alt_zh", "alt_en"))
PROBES = (
    "检测骑滑板车但没有佩戴头盔的人",
    "检测行人进入车道后又回到人行道",
)


@torch.inference_mode()
def translate(path, texts):
    if digest(path / "pytorch_model.bin") != WEIGHT:
        raise ValueError("Expected the pinned publisher translation checkpoint")
    tokenizer = MarianTokenizer.from_pretrained(path, local_files_only=True)
    model = MarianMTModel.from_pretrained(path, local_files_only=True).eval()
    batch = tokenizer(texts, padding=True, return_tensors="pt")
    if batch.input_ids.shape[-1] > model.config.max_position_embeddings:
        raise ValueError("Query exceeds the translation model context")
    tokens = model.generate(**batch, num_beams=4, do_sample=False, max_new_tokens=96)
    translated = tokenizer.batch_decode(tokens, skip_special_tokens=True)
    if any(not s.strip() for s in translated):
        raise ValueError("Translator returned an empty prompt")
    return dict(zip(texts, translated, strict=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("locked", "root", "manifest", "cache", "xclip", "siglip", "translation", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    groups, _, settings = read_splits(args.manifest, args.cache, required=("holdout",))
    rows = groups["holdout"]
    lock = json.loads(args.locked.read_bytes())
    if any(settings[k] != lock["cache"][k] for k in ("score_code", "xclip", "siglip2", "streams", "torch", "device")):
        raise ValueError("Frozen policy does not match the baseline score pipeline")
    if (settings["torch"] != torch.__version__ or settings["device"] != "cpu"
            or settings["xclip"] != digest(args.xclip / "model.safetensors")
            or settings["siglip2"] != digest(args.siglip / "model.safetensors")):
        raise ValueError("Current hardware or model weights differ from the frozen CPU controls")
    metadata = {r["id"]: r for r in json.loads(args.manifest.read_bytes())["videos"]}
    args.output.mkdir(parents=True, exist_ok=False)
    start = perf_counter()
    translated = translate(args.translation, sorted({r["text"] for r in rows if r["variant"].endswith("zh")} | set(PROBES)))
    elapsed = perf_counter() - start
    (args.output / "translations.json").write_text(json.dumps(translated, ensure_ascii=False, indent=2) + "\n",
                                                   encoding="utf-8")
    scorer = Scorer(torch.device("cpu"), args.xclip, args.siglip)
    scored = {}
    times = {}
    for name in sorted({r["id"] for r in rows}):
        sample = metadata[name]
        entries = [r for r in rows if r["id"] == name and r["variant"].endswith("zh")]
        prompts = list(dict.fromkeys(translated[r["text"]] for r in entries))
        media = args.root / sample["file"]
        if digest(media) != sample["sha256"]:
            raise ValueError(f"Media hash differs for {name}")
        frames = read_frames(media, sample["frame_count"], sample["fps"])
        matrix, times[name] = scorer.run(frames, entries[0]["centers"], prompts)
        for row in entries:
            signal = matrix[prompts.index(translated[row["text"]])].T.astype(np.float64)
            scored[(name, row["category"], row["variant"])] = dict(row, signals=dict(zip(STREAMS, signal, strict=True)))
        print(name, times[name], flush=True)
    model = lock["score_source"]
    policy = lock["policies"][lock["dev_selected"]]
    output = {}
    for zh, en in PAIRS:
        output[zh] = {}
        expected = [r for r in rows if r["variant"] == zh]
        reference = {(r["id"], r["category"]): r for r in rows if r["variant"] == en}
        for method, subset in (
            ("raw_chinese", expected),
            ("translation", [scored[(r["id"], r["category"], zh)] for r in expected]),
            ("reference_english", [reference[(r["id"], r["category"])] for r in expected]),
        ):
            scores = [curve(r, model, lock["adapters"]) for r in subset]
            guessed = [decoder(c, policy["threshold"], *PROTOCOLS[policy["decoder"]]) for c in scores]
            output[zh][method] = evaluate(expected, scores, guessed)
            folder = args.output / f"{zh}-{method}"
            folder.mkdir()
            save_predictions(folder, expected, scores, guessed)
    stats = dict(revision=REVISION, translation_checkpoint_sha256=WEIGHT, translations=translated,
                 chosen=lock["dev_selected"], threshold=policy["threshold"], translation_seconds=elapsed,
                 videos=len(times), model_timings=times, manifest_sha256=settings["manifest"], results=output)
    (args.output / "summary.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                                              encoding="utf-8")
    print(json.dumps({lang: {k: v["score"] for k, v in values.items()} for lang, values in output.items()}))


if __name__ == "__main__":
    main()
