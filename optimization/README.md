# 优化版运行说明

切到 `exp/c-track-optimization-20261127`。在 PyCharm 打开仓库，用项目虚拟环境运行。基础 CPU 依赖和目录布局沿用 [最终交付 README](../final_delivery/README.md)。按 [模型清单](../final_delivery/evidence/model_manifest.json) 下载并校验已有四套必需权重。直接中文、英文均可用。PowerShell 示例中的路径变量需替换成实际视频和模型目录。

~~~powershell
$env:PYTHONPATH="$PWD;$PWD/phase2;$PWD/phase3;$PWD/phase5;$PWD/phase45;$PWD/optimization"
python final_delivery/infer.py "$VIDEO" "$XCLIP" "$SIGLIP2" "$OUT" --query "检测有人跌倒在地并且没有立刻起身" --category "摔倒"
~~~

模型和输出协议与最终交付一致。每个输出目录使用新路径。若要比较译文，追加 `--mode direct`、`--mode normalized` 或 `--mode dual`，同时提供 `--translator "$MARIAN"` 和 SentencePiece。直接中文保持原句。译文不由视频内容改写。

## 可选优化策略

`--strategy weighted` 使用归一化的异常先验、查询相对正常活动的匹配优势和冻结分；`rerank` 或 `cascade` 同时需要 QD-DETR 与 UniVTG 的候选，附加第三方源码和权重设置见 [可选定位器环境](../final_delivery/README.md)。

~~~powershell
python final_delivery/infer.py "$VIDEO" "$XCLIP" "$SIGLIP2" "$OUT" --query "检测有人跌倒" --strategy cascade --clip-b32 "$CLIP_B32" --qd "$QD" --uni "$UNI" --uni-config "$UNI_OPT"
~~~

优化策略在 CSV 增加 `optimized_ranking` 和三路原始余弦／logit 差的均值 `query_minus_normal`。不同模型分值的尺度本来不同，该字段只供检查，实际决策使用开发集标准化各项。排名置信度没有做概率校准。

## 复跑对照

不需要重新下载任何权重或视频。复用原特征缓存和最终交付的译文候选。Bash 使用冒号连接 PYTHONPATH，并加入 `final_delivery`，绘图需 Matplotlib。

~~~bash
python optimization/normal_cache.py . "$COMPLEX_MEDIA" "$URFALL_MEDIA" "$XCLIP" "$SIGLIP2" "$NORMAL_CACHE"
python optimization/replay_opt.py . "$STREET_CACHE" "$PHASE5_CACHE" "$NORMAL_CACHE" "$QD_JSON" "$UNI_JSON" "$TRANSLATED_OUT" "$OUT"
~~~
