"""Apply the frozen round-0 decoder and scorer to the new development curves."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

from diagnostic_inputs import read_dev


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--competition-code", required=True, type=Path)
    parser.add_argument("--development", required=True, type=Path)
    parser.add_argument("--run", required=True, type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(args.competition_code.resolve()))
    from data import evaluate, read_intervals
    from metrics import decode

    queries, labels = read_dev(args.development)
    config = json.loads((args.competition_code / "results/selection.json").read_text(encoding="utf-8"))
    policy = next(row["policy"] for row in config["trials"] if row["id"] == 0)
    existing = read_intervals(args.competition_code / "results/round_0_40.txt")
    scores = {}
    for video, query in queries.items():
        raw = args.run / "scores" / f"{video}.npz"
        trace = args.run / "features" / f"{video}.json"
        sample = json.loads(trace.read_text(encoding="utf-8"))
        with np.load(raw, allow_pickle=False) as arrays:
            logits = arrays["cap_bin_logits"]
        centers = sample["frame_indices"]
        if len(logits) != len(centers) or centers != list(range(4, sample["author_effective_frames"], 8)):
            raise RuntimeError(f"Feature alignment failed for {video}")
        scores[(video, query)] = decode(logits, {"centers": centers,
                                                  "frame_count": sample["decord_frames"],
                                                  "fps": 0.0}, policy)
    expected_intervals = {(video, queries[video]): spans for video, spans in labels.items()}
    baseline = evaluate(queries, expected_intervals, existing)
    expected = next(row["development"] for row in config["trials"] if row["id"] == 0)
    compatible = all(baseline[key] == expected[key] for key in ("tp", "fp", "fn", "negative_queries"))
    result = {"round0_predictions_match_historical_counts": compatible,
              "historical_predictions_on_current_labels": baseline,
              "official_inputs_with_frozen_round0_decoder": evaluate(queries, expected_intervals, scores),
              "policy": policy}
    with (args.run / "development-metrics.json").open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if not compatible:
        raise SystemExit("Dev labels do not reproduce historical round-0 counts. Interpret the comparison as unverified.")


if __name__ == "__main__":
    main()
