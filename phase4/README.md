# 第四阶段复跑

本目录是独立研究入口。环境沿用 [第二阶段环境](../phase2/README.md) 与 [第三阶段复跑](../reports/PHASE3_RUN.md)。本轮使用本机 CPU，重用 X-CLIP B/32、SigLIP 2 B/16、原 CLIP 和 LaGoVAD 文件。权重与原视频由各自发布方提供。

在仓库根目录设置 Python 导入路径。Bash 使用 `export PYTHONPATH="$PWD:$PWD/phase2:$PWD/phase3:$PWD/phase4"`，PowerShell 使用 `$env:PYTHONPATH="$PWD;$PWD/phase2;$PWD/phase3;$PWD/phase4"`。

## 缓存和锁定评估

变量均指向本地绝对路径。 `$STREET` 使用原 ComplexVAD 清单，`$INDOOR` 使用原 UR Fall 8 段清单。复用它们的第三阶段高维缓存和第二阶段标量缓存。第四阶段为这两组补 SigLIP 2 token。Avenue 的三个采样档位各自提取真实视频特征。整段输出用零基半开帧区间表示。

~~~bash
python phase4/extract_phase4.py "$COMPLEXVAD" "$STREET" "$XCLIP" "$SIGLIP" "$ST_TOKENS"
python phase4/extract_phase4.py "$URFALL" "$INDOOR" "$XCLIP" "$SIGLIP" "$IN_TOKENS"
python phase4/extract_phase4.py "$URFALL" phase4/evidence/extra-normal.json "$XCLIP" "$SIGLIP" "$NORMAL_CACHE" --stride 8 --threads 4
for stride in 8 4 2; do
  python phase4/extract_phase4.py "$AVENUE" phase4/evidence/avenue.json "$XCLIP" "$SIGLIP" "$CACHE/avenue-$stride" --stride "$stride"
done
python phase2/extract_scores.py "$AVENUE" phase4/evidence/avenue.json "$XCLIP" "$SIGLIP" "$AVENUE_SCORES" --device cpu --threads 4
python phase4/train_phase4.py \
  --street "$STREET" "$ST_TOKENS" "$ST_FEATURES" "$ST_SCORES" \
  --indoor "$INDOOR" "$IN_TOKENS" "$IN_FEATURES" "$IN_SCORES" \
  --avenue phase4/evidence/avenue.json "$CACHE/avenue-8" "$CACHE/avenue-4" "$CACHE/avenue-2" "$AVENUE_SCORES" \
  --normal-fit phase4/evidence/extra-normal.json "$NORMAL_CACHE" \
  --base models/phase2/complex-control.json --bounded models/phase2/temporal-bounded-research.json \
  --phase3 "$PHASE3_RUN" --out "$RUN"
python phase4/publish_results.py "$RUN" "$REVIEW"
~~~

`$PHASE3_RUN` 指向包含第三阶段五个轻量权重及锁定配置的结果目录。第四阶段先写 `lock.json`，随后在统一划分运行评估。仅重做开发筛选可追加 `--development-only`。运行记录包含权重、源码及数据哈希。

## 单视频入口

~~~bash
python phase4/infer_phase4.py "$VIDEO" "$XCLIP" "$SIGLIP" "$RUN/lock.json" "$RUN/margin.pt" "$OUTPUT" \
  --lang en --query "An unusual action occurs in the scene." --adaptive
~~~

通过 `--stride 8`、`--stride 4` 或 `--stride 2` 指定密度。 `--adaptive` 先计算步长 8 的分数，再提取被选局部窗口的额外视觉特征。 `scores.csv` 保存每帧时间戳。 [研究报告](REPORT.md)
