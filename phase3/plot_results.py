"""Plot locked phase 3 results without selecting a model from holdout scores."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    results = json.loads(args.results.read_bytes())["results"]
    fig, axes = plt.subplots(len(results), 2, figsize=(12, 3*len(results)), layout="constrained", squeeze=False)
    for (split, languages), pair in zip(results.items(), axes, strict=True):
        for lang, ax in zip(("en", "zh"), pair, strict=True):
            models = list(languages[lang])
            metrics = languages[lang]
            position = np.arange(len(models))
            ax.bar(position-.18, [metrics[m]["score"] for m in models], .36, label="S", color="#15677c")
            ax.bar(position+.18, [metrics[m]["false_alarm_rate"] or 0 for m in models],
                   .36, label="Absent-query false alarm rate", color="#de8654")
            ax.set(ylim=(0,1.05), title=f"{split.replace('_',' ')} / {lang.upper()}")
            ax.set_xticks(position, models, rotation=34, ha="right")
            ax.grid(axis="y", alpha=.2)
    axes[0,0].legend(fontsize=8)
    fig.savefig(args.output,dpi=145)


if __name__ == "__main__":
    main()
