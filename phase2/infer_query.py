"""Run the development-selected C-track candidate on a video and free-text query."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path

import av
import numpy as np
import torch

from competition_metrics import decoder, frame_index
from extract_scores import STREAMS, Scorer, digest
from fit_compare import PROTOCOLS, curve


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("locked", type=Path)
    parser.add_argument("xclip", type=Path)
    parser.add_argument("siglip", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--query", required=True)
    parser.add_argument("--head-config", type=Path, help="Optional temporal-head locked.json")
    parser.add_argument("--device", choices=("cpu","cuda","xpu"), required=True)
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    if not args.query.strip() or args.threads < 1:
        parser.error("A nonempty query and positive thread count are required")
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    if device.type != "cpu" and not getattr(torch,device.type).is_available():
        raise RuntimeError(f"Requested backend is unavailable: {device}")
    policy = json.loads(args.locked.read_bytes())
    for name, directory in (("xclip",args.xclip),("siglip2",args.siglip)):
        if digest(directory/"model.safetensors") != policy["cache"][name]:
            raise ValueError(f"{name} checkpoint hash differs from the selected configuration")
    with av.open(str(args.video)) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        if not stream.average_rate:
            raise ValueError("Missing average FPS")
        rate = float(stream.average_rate)
        rgb, times = [], []
        for frame in container.decode(stream):
            rgb.append(frame.to_ndarray(format="rgb24"))
            times.append(float(frame.time))
    if len(rgb) < 5 or not np.isfinite(times).all() or any(a>=b for a,b in zip(times,times[1:])):
        raise ValueError("Expected at least five frames with increasing presentation timestamps")
    centers = np.arange(4,len(rgb),8)
    features, timings = Scorer(device,args.xclip,args.siglip).run(rgb,centers,[args.query])
    series = dict(zip(STREAMS,features[0].T.astype(np.float64),strict=True))
    record = {"signals":series,"index":frame_index(centers,len(rgb))}
    source = policy["score_source"]
    chosen = policy["dev_selected"]
    options = policy["policies"][chosen]
    result = curve(record,source,policy["adapters"])
    head_sha = None
    if args.head_config:
        from temporal_head import Head

        raw = args.head_config.read_bytes()
        head_policy = json.loads(raw)
        if head_policy["baseline_lock_sha256"] != sha256(args.locked.read_bytes()).hexdigest():
            raise ValueError("Temporal head and frozen scoring policy differ")
        head_sha = sha256(raw).hexdigest()
        if head_policy["selected"] != "frozen":
            chosen = head_policy["selected"]
            options = head_policy["policies"][chosen]
            result = Head(policy,head_policy["heads"][chosen]).predict(record)
    spans = decoder(result,options["threshold"],*PROTOCOLS[options["decoder"]])
    args.output.mkdir(parents=True,exist_ok=False)
    with (args.output/"scores.csv").open("w",newline="",encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["zero_based_frame","timestamp_s","anomaly_score"])
        writer.writerows(zip(range(len(rgb)),times,result))
    summary = dict(query=args.query, frames=len(rgb), fps=rate, selected=chosen, score_source=source,
                   threshold=options["threshold"], intervals_0based_half_open=spans, device=args.device,
                   policy_sha256=sha256(args.locked.read_bytes()).hexdigest(), temporal_head_sha256=head_sha, model_seconds=timings)
    text = json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False)+"\n"
    (args.output/"intervals.json").write_text(text,encoding="utf-8")
    print(text,end="")


if __name__ == "__main__":
    main()
