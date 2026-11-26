# 电信杯 C 题最终交付

## 本地 CPU 快速运行

从 GitHub 切到 `exp/c-track-final-20261127`，在仓库根目录运行。Windows 现有验证环境为 Python 3.14.7 和 PyTorch 2.15.0+cpu。采用可获得兼容轮子的 Python 虚拟环境，先从 PyTorch CPU 源安装 PyTorch，再安装仓库依赖及 SciPy。Python 3.14 上若 `decord` 没有可用轮子，可根据现有环境先确认；统一入口实际视频解码使用 PyAV。

~~~powershell
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install "transformers==4.57.6" "lightning>=2.5,<3" torchmetrics einops PyYAML numpy scipy av Pillow tqdm
$env:PYTHONPATH="$PWD;$PWD/phase2;$PWD/phase3;$PWD/phase5;$PWD/phase45"
~~~

将官方 LaGoVAD 的 `best.ckpt` 和 `config.yaml` 放到 `upstream/ckpts/`，将 HF CLIP B/16 的权重、配置和分词文件放到 `clip16/`。另在仓库外保存 X-CLIP 和 SigLIP 2 的完整本地模型目录。设置以下示例变量为你实际的目录或文件。每次运行使用新的输出目录。完整来源、SHA-256 和相对存储约定见 [权重清单](evidence/model_manifest.json)。

~~~powershell
python final_delivery/infer.py "$VIDEO" "$XCLIP" "$SIGLIP2" "$OUTPUT" --query "检测有人跌倒在地并且没有立刻起身" --category "摔倒"
~~~

默认支持直接输入中文或英文。使用 `--mode direct` 或 `--mode dual` 时增加 `--translator "$MARIAN"` 并安装 `sentencepiece`。双路为原句与规范化后英译，直接英译与双路在同批视频对照见报告。

## 可选的四模型组合

复用 [第六阶段第三方环境](../phase6/README.md) 和 [第五阶段兼容依赖](../phase5/README.md)。把 `phase6`、`phase3`、本地 Lighthouse、OpenAI CLIP 和 UniVTG 源码目录加入 `PYTHONPATH`。三份仓库提交见权重清单。使用原 UniVTG 的 `opt.json`。现有依赖以 CPU 为准。

~~~powershell
python final_delivery/infer.py "$VIDEO" "$XCLIP" "$SIGLIP2" "$OUTPUT" --query "检测有人跌倒" --category "摔倒" --strategy final_union --clip-b32 "$CLIP_B32" --qd "$QD" --uni "$UNI" --uni-config "$UNI_OPT"
~~~

可以用 `lago_qd`、`lago_uni` 或 `lago_qd_uni` 重现对应对照。也可以保留默认策略并提供外部定位权重，此时输出包含各头判断，最终区间仍使用冻结融合。

## 输出与复核

- `result.json` 含 `found`、原查询、类别、最终区间、各运行模型的区间和置信分、实际耗时。类别来自 `--category`，省略时以原查询作类别描述。程序按用户句子检索。
- `events` 中 `frames` 为零基半开区间，`start_seconds` 和 `end_seconds` 相对首帧。置信度注明打分来源，属于排序分。没有事件时 `found=false`、`events=[]`。可选模型的分数尺度各异。
- `scores.csv` 含原帧号、时间、冻结分、LaGoVAD 查询分、固定异常先验以及已运行外部头的显著性。基础版本输出 frozen 和 LaGoVAD 两个判断。
- 入口会解码整段视频到内存。超长、高分辨率输入需要切片管理，并保存时长和偏移。比赛导出前复核主办方要求的帧号基准与提交字段。

复跑八组对照时，先按前期说明恢复第五阶段的原曲线缓存和第六阶段原中英文候选。新增英译候选和评估命令如下。加入 `phase4` 后可复用离线评估环境，绘图需要 `matplotlib`。

~~~powershell
python final_delivery/translated.py . "$COMPLEX_MEDIA" "$URFALL_MEDIA" "$PHASE5_CACHE" "$CLIP_B32" "$QD" "$UNI" "$UNI_OPT" "$TRANSLATED_OUT"
python final_delivery/benchmark.py . "$STREET_CACHE" "$PHASE5_CACHE" "$QD_JSON" "$UNI_JSON" "$TRANSLATED_OUT" "$BENCH_OUT"
~~~

[实测报告](REPORT.md) · [完整指标](evidence/results.json) · [逐条预测](evidence/predictions.jsonl) · [交接](../reports/HANDOFF.md)

现有模型优化分支的运行命令与可选策略见 [优化交付说明](../optimization/README.md)。
