"""Run a locked phase 3 research head on a video and a single query."""
import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import av
import numpy as np
import torch

from competition_metrics import decoder, frame_index
from extract_features import Encoder, NORMAL, identity, peak_rss_mib
from extract_scores import digest
from fit_compare import PROTOCOLS
from train_matcher import Matcher, inputs, predict


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("video", "config", "weights", "xclip", "siglip", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--model", required=True)
    parser.add_argument("--query", required=True)
    parser.add_argument("--lang", choices=("en", "zh"), required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    if not args.query.strip() or args.threads < 1:
        parser.error("Provide nonempty query and positive thread count")
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    configuration = json.loads(args.config.read_bytes())
    meta = configuration["heads"][args.model]
    if meta["sha256"] != digest(args.weights):
        raise ValueError("Weights do not match locked configuration")
    actual = identity(args.xclip, args.siglip)
    if any(configuration["feature_identity"][k] != v for k,v in actual.items() if k not in ("torch","extractor")):
        raise ValueError("Encoder weights or settings differ from training")
    matcher = Matcher(meta["dims"], args.model).eval()
    matcher.load_state_dict(torch.load(args.weights, weights_only=True, map_location="cpu"))
    encoder = Encoder(args.xclip,args.siglip,device)
    start = perf_counter()
    frames, timestamps = [], []
    with av.open(str(args.video)) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        for frame in container.decode(stream):
            frames.append(frame.to_ndarray(format="rgb24"))
            timestamps.append(float(frame.time))
    if len(frames) < 5 or not np.isfinite(timestamps).all() or np.any(np.diff(timestamps) <= 0):
        raise ValueError("Expected five or more frames with strictly increasing timestamps")
    centers = np.arange(4,len(frames),8)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    embeddings, timings = encoder.encode(frames,centers,[args.query,*NORMAL.values()])
    scores = predict(matcher, dict(features=inputs(embeddings,0,args.lang),index=frame_index(centers,len(frames))))
    policy = configuration["policies"][args.model]
    intervals = decoder(scores,policy["threshold"],*PROTOCOLS[policy["decoder"]])
    args.output.mkdir(parents=True,exist_ok=False)
    with (args.output/"scores.csv").open("w",encoding="utf-8",newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["zero_based_frame","timestamp_s","score"])
        writer.writerows(zip(range(len(frames)),timestamps,scores,strict=True))
    summary = dict(intervals=intervals, model=args.model, device=str(device),
                   weights_sha256=meta["sha256"], elapsed_seconds=perf_counter()-start, **timings,
                   cumulative_peak_rss_mib=peak_rss_mib(),
                   peak_device_mib=torch.cuda.max_memory_allocated(device)/2**20 if device.type=="cuda" else None)
    (args.output/"intervals.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
