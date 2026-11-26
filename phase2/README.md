# C 题第二阶段复跑

实验输入遵循赛题原件。自动评价以同一视频和同一查询为键，对全视频有效帧汇总 AUC。逐 GT 取最大预测 IoU 并按 0.1 到 0.5 汇总 F1。不存在目标的查询包含完整的负帧与预测误报。内部区间零基半开。原件示例使用帧号，最终提交的闭区间与帧编号基准仍需按实际发放格式确认。

环境采用项目已有 Python 3.14.7、Torch 2.15.0+cpu、Transformers 4.57.6、PyAV 19.0.2、NumPy 2.5.5、SciPy 1.18.1。推理可显式选择已配置的 CUDA 设备。已验证 CPU。CPU 不产生新 GPU 实验费用。项目原 `upstream`、`clip16` 包含已验证权重及配置。另将下列原模型目录放在仓库外。

- [X-CLIP ViT-B/32](https://huggingface.co/microsoft/xclip-base-patch32/tree/a2e27a78a2b5d802e894b8a1ef14f3a8ce490963)
- [SigLIP 2 ViT-B/16](https://huggingface.co/google/siglip2-base-patch16-224/tree/75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2)

`XCLIP` 和 `SIGLIP` 分别为上述模型目录，`ROOT`、`MANIFEST`、`RUN` 用仓库外的绝对路径。输入准备见两个发布数据页，视频和原标签不得提交。PowerShell 可先令 `$env:PYTHONPATH=(Get-Location).Path`，Bash 可使用 `export PYTHONPATH="$PWD"`。

~~~bash
python phase2/stage_urfall.py "$ROOT" "$MANIFEST"
python -m phase2.extract_scores "$ROOT" "$MANIFEST" "$XCLIP" "$SIGLIP" "$CACHE" --device cpu
python phase2/fit_compare.py "$MANIFEST" "$CACHE" "$RUN" --closed-category-control
python phase2/competition_metrics.py "$RUN/predictions.jsonl" "$RUN/frame-scores.npz"
~~~

对陌生视频运行已有锁定模型，生成逐帧 CSV 和带帧编号的预测区间。

~~~bash
python phase2/infer_query.py "$VIDEO" "$LOCKED" "$XCLIP" "$SIGLIP" "$OUTPUT" \
  --device cpu --query "A person falls onto the floor and remains down."
~~~

数据来源和许可见 [数据核查](../reports/DATASET_RESEARCH.md)。 [已测模型](../reports/MODEL_COMPARISON.md)

## 可训练时序残差

`$STREET_CACHE`、`$INDOOR_CACHE` 使用 `extract_scores.py` 生成，复用同一组主干。两组均可统一以 `--device cpu` 生成。已配置 CUDA 环境时可以生成一对新 GPU 缓存，原 GPU 未启动。不同设备的运行性能应分别报告。

~~~bash
python phase2/temporal_head.py models/phase2/complex-control.json "$STREET_MANIFEST" "$STREET_CACHE" "$RUN" \
  --external-manifest "$INDOOR_MANIFEST" --external-cache "$INDOOR_CACHE" --bounded
python phase2/infer_query.py "$VIDEO" models/phase2/complex-control.json "$XCLIP" "$SIGLIP" "$OUTPUT" \
  --device cpu --query "A person falls onto the floor and remains down." \
  --head-config models/phase2/temporal-bounded-research.json
~~~

运行前确认锁定文件匹配缓存环境。日常推理沿用原命令，省略 `--head-config`。 [实测和部署选择](../reports/TEMPORAL_HEAD_EXPERIMENT.md)
