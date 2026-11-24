"""在 PyCharm 的运行窗口中输入视频路径和异常描述，试用原版 LaGoVAD。"""

from pathlib import Path
import argparse
import csv
import re
import sys
import tempfile

import numpy as np

from avenue_baseline import (
    ROOT, THRESHOLD, caption_output, draw_curve, expand_scores, frame_labels,
    indexed_files, load_models, read_video_features, videos, write_json,
)
from data import segments


DATASET = ROOT / "data_external/avenue"
PRESETS = {
    "有人在跑步": "a person running",
    "有人在走路": "a person walking",
    "有人把包抛向空中": "a person throwing a bag into the air",
}


def ask_video(samples):
    print("Avenue 04：约 15–17 秒有人跑过画面；Avenue 12：约 21–23 秒有人把包抛向空中。")
    while True:
        entry = input("输入测试视频编号 01–21，或粘贴本地视频路径（回车=04）：").strip()
        video = samples.get(int(entry or "04")) if (entry or "04").isdigit() else None
        if video is None:
            video = Path(entry.strip('"')).expanduser()
        if video.is_file():
            return video.resolve()
        print("找不到这个视频，请再输入一次。")


def ask_query(first):
    print("\n可试：" + " / ".join(PRESETS))
    entry = input("输入异常描述（回车=有人在跑步）：" if first else
                  "输入下一条异常描述（回车=结束）：").strip()
    if not entry:
        if not first:
            return None
        entry = "有人在跑步"
    model_query = PRESETS.get(entry, entry)
    if entry not in PRESETS and re.search(r"[\u3400-\u9fff]", entry):
        translation = input("可输入对应的英文描述（回车=直接试原中文）：").strip()
        model_query = translation or entry
    return entry, model_query


def results_for_query(output, query, binary, similarity, record, target):
    true_spans = segments(target, range(len(target)), len(target), 0.5) if target is not None else []
    predicted = segments(binary, range(len(binary)), len(binary), THRESHOLD)
    fps = record["fps"]
    with (output / "frame_scores.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("frame", "seconds", "anomaly_score", "text_match_score", "avenue_label"))
        writer.writerows(
            (i, i / fps, float(score), float(similarity[i]), "" if target is None else int(target[i]))
            for i, score in enumerate(binary)
        )
    strongest = int(np.argmax(binary))
    match_peak = int(np.argmax(similarity))
    write_json(output / "result.json", {
        "query_entered": query[0], "query_used_by_model": query[1],
        "frame_convention": "zero-based inclusive", "frames": len(binary), "fps": fps,
        "threshold": THRESHOLD, "anomaly_peak": float(binary[strongest]),
        "anomaly_peak_seconds": strongest / fps, "text_match_peak": float(similarity[match_peak]),
        "text_match_peak_seconds": match_peak / fps, "predicted_intervals": predicted,
        "avenue_ground_truth": true_spans if target is not None else None,
    })
    draw_curve(output / "anomaly_curve.png", record["path"].stem, binary, fps, true_spans,
               predicted, title=f"LaGoVAD demo · {record['path'].stem}")
    print(f"\n传给模型的文本：{query[1]}")
    print(f"最高异常分 {binary[strongest]:.4f}（{strongest / fps:.2f} 秒）")
    print(f"文本匹配峰值 {similarity[match_peak]:.4f}（{match_peak / fps:.2f} 秒）")
    if predicted:
        print("检出时段：" + "、".join(f"{a/fps:.2f}–{(b+1)/fps:.2f} 秒" for a, b in predicted))
    else:
        print(f"固定阈值 {THRESHOLD:.2f} 下无检出。")
    print(f"分数曲线：{output / 'anomaly_curve.png'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, help="本机视频路径")
    parser.add_argument("--query", help="直接输入英文、原中文或示例中文")
    args = parser.parse_args()
    if (args.video is None) != (args.query is None):
        parser.error("--video 和 --query 需要一起指定")
    if args.query is not None and not args.query.strip():
        parser.error("--query 不能为空")

    import torch

    samples = videos(DATASET, "testing", 21)
    path = args.video.resolve() if args.video else ask_video(samples)
    if not path.is_file():
        parser.error(f"找不到视频：{path}")
    selected = next((key for key, video in samples.items() if video.resolve() == path), None)
    target = None
    if selected is not None:
        path_by_id = indexed_files(DATASET, "*_label.mat", "_label.mat", 21)
        target = frame_labels(path_by_id[selected])

    first_query = (args.query, PRESETS.get(args.query, args.query)) if args.query else ask_query(True)
    torch.set_num_threads(8)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n正在用 {device} 读取视频和提取特征。之后换文本无需重新读视频。", flush=True)
    model, vision, processor = load_models(device)
    record = read_video_features(path, vision, processor, device, batch_size=16)
    if target is not None and len(target) != record["frames"]:
        raise ValueError("测试视频的帧数与官方标注不符。")
    base = ROOT / "local_results/avenue_demo"
    base.mkdir(parents=True, exist_ok=True)
    session = Path(tempfile.mkdtemp(prefix=f"{path.stem}_", dir=base))
    query, index = first_query, 1
    while query is not None:
        scored = caption_output(model, record["features"], [query[1]])
        binary = expand_scores(scored["cap_bin_logits"][0].sigmoid().cpu().numpy(), record["frames"])
        similarity = expand_scores(scored["cap_sim_mat"][0, :, 0].sigmoid().cpu().numpy(),
                                   record["frames"])
        output = session / f"query_{index:02d}"
        output.mkdir()
        results_for_query(output, query, binary, similarity, record, target)
        if args.query:
            break
        index += 1
        query = ask_query(False)


if __name__ == "__main__":
    try:
        main()
    except (EOFError, KeyboardInterrupt):
        sys.exit("\n体验已结束。")