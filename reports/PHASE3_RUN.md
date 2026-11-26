# 第三阶段复跑

默认推理仍使用第二阶段冻结融合。第三阶段研究入口独立运行，读取本地 X-CLIP 和 SigLIP 2 权重。沿用 [第二阶段环境和模型目录](../phase2/README.md)，本轮在 Windows CPU 验证。

## 数据和特征

使用 [ComplexVAD 清单](evidence/phase2-complex-manifest.json) 和两批 UR Fall 对照清单 [八段](evidence/phase2-temporal-holdout-v2-manifest.json) [七段](evidence/phase2-temporal-holdout-v1-manifest.json)。[新增留出清单](evidence/phase3-final-manifest.json) 来自 UR Fall 发布页。原始文件及校验值见清单，所有原始视频放在仓库外。街景缓存应使用与冻结模型一致的原始清单字节。

从项目根目录运行。Bash 用 `export PYTHONPATH="$PWD:$PWD/phase2:$PWD/phase3"`，PowerShell 用 `$env:PYTHONPATH="$PWD;$PWD/phase2;$PWD/phase3"`。以下为 Bash 示例。

~~~bash
python phase3/extract_features.py "$STREET_MEDIA" "$STREET_MANIFEST" "$XCLIP" "$SIGLIP" "$STREET_FEATURES" --device cpu --threads 8
python phase3/extract_features.py "$URFALL" "$INDOOR_MANIFEST" "$XCLIP" "$SIGLIP" "$INDOOR_FEATURES" --device cpu --threads 8
python phase3/extract_features.py "$URFALL" "$EXTRA_MANIFEST" "$XCLIP" "$SIGLIP" "$EXTRA_FEATURES" --device cpu --threads 8
python phase3/extract_features.py "$URFALL" "$FINAL_MANIFEST" "$XCLIP" "$SIGLIP" "$FINAL_FEATURES" --device cpu --threads 8
~~~

优先复用对应的第二阶段分数缓存。需重建时用 `python phase2/extract_scores.py ROOT MANIFEST XCLIP SIGLIP SCORE_CACHE --device cpu` 对每组清单各执行一次。本地已有历史缓存的额外空行与换行形式经过确认，第三阶段接受等价的换行版本。

~~~bash
python phase3/train_matcher.py models/phase2/complex-control.json models/phase2/temporal-bounded-research.json \
  "$STREET_MANIFEST" "$STREET_SCORES" "$STREET_FEATURES" \
  "$INDOOR_MANIFEST" "$INDOOR_SCORES" "$INDOOR_FEATURES" "$RUN" \
  --extra-indoor "$EXTRA_MANIFEST" "$EXTRA_SCORES" "$EXTRA_FEATURES" \
  --final-indoor "$FINAL_MANIFEST" "$FINAL_SCORES" "$FINAL_FEATURES"
python phase3/plot_results.py "$RUN/results.json" "$RUN/summary.png"
~~~

`locked.json` 保存开发选择、权重哈希和训练损失，`results.json` 保存各语言完整指标、逐视频指标、耗时与内存。每个方法还生成逐帧预测和区间。所有训练文件保存在指定独立结果目录。

## 单视频推理

将 `METHOD` 设为 `locked.json` 内的 `new_winner` 可以运行开发集选出的第三阶段候选。房间或道路误报要求优先沿用第二阶段默认入口。

~~~bash
python phase3/infer_matcher.py "$VIDEO" "$RUN/locked.json" "$RUN/$METHOD.pt" "$XCLIP" "$SIGLIP" "$OUTPUT" \
  --device cpu --model "$METHOD" --lang zh --query "检测有人跌倒在地并且没有立刻起身"
~~~
