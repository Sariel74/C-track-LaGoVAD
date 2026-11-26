"""Append measured tables from the locked evaluation to the research report."""
import argparse
import json
from pathlib import Path
from statistics import median


def row(name,m):
    metric=(m["roc_auc"],m["ap"],m["mf1"],m["score"],m["best_iou_mean"])
    values=["—" if x is None else f"{x:.4f}" for x in metric]
    short=m["durations"]["<=1s"]
    boundaries=m["boundaries_mae_s"]
    endpoints="/".join(f"{x:.3f}" for x in boundaries) if boundaries else "—"
    return "| "+" | ".join((name,*values,f'{short["hits"]}/{short["total"]}',
                             f'{m["normal_videos_alarm"]}/{m["normal_videos"]}',
                             f'{m["false_alarm_queries"]}/{m["negative_queries"]}',endpoints))+" |"


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("prose","run","output"):
        parser.add_argument(name,type=Path)
    args=parser.parse_args()
    run=args.run
    report=json.loads((run/"report.json").read_bytes())
    config=json.loads((run/"lock.json").read_bytes())
    fields=["\n## 锁定实测\n",f'本轮开发选出 `{config["selected"]}`。'
            "每个表的 FP 分开列出纯正常视频和所有无目标查询。"
            "短事件命中及边界均按 IoU ≥ 0.5。边界单位为秒。\n"]
    for split,languages in report["results"].items():
        for lang in ("en","zh"):
            fields.extend((f"\n### {split} / {lang}\n",
                "| 方案 | ROC-AUC | AP | IoU-mF1 | S | 平均最好 IoU | 短事件命中 | 正常视频误报 | 无目标查询误报 | 起／止 MAE |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"))
            fields.extend(row(name,m) for name,m in languages[lang].items())
    fields.extend(("\n## 资源实测\n","| 中心步长 | 每视频特征耗时中位数（秒） | 进程累计峰值（MiB） |",
                   "| --- | ---: | ---: |"))
    for stride,times in report["avenue_extraction"].items():
        fields.append(f'| {stride} | {median(x["seconds"] for x in times.values()):.2f} | '
                      f'{max(x["peak_rss_mib"] for x in times.values()):.1f} |')
    fields.append(f'\n训练进程累计峰值 {report["peak_train_rss_mib"]:.1f} MiB。'
                  "特征计时包含解码、两种主干的特征和额外反序探针，部分运行重叠。"
                  "内存为进程累计峰值。设备为 CPU。")
    fields.append("\n[完整指标](evidence/results.json) · [预测分数与区间](evidence/predictions.jsonl)"
                  " · [模型配置](evidence/lock.json) · [对比图](evidence/comparison.png) · [复跑](README.md)\n")
    args.output.write_text(args.prose.read_text(encoding="utf-8")+"\n".join(fields),encoding="utf-8")


if __name__=="__main__":
    main()
