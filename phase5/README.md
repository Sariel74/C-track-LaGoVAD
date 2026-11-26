# C 题第五阶段运行说明

使用项目现有 CPU 环境。先设置 `$env:PYTHONPATH="$PWD;$PWD/phase2;$PWD/phase3;$PWD/phase4;$PWD/phase45"`。运行以下 Bash 形式的命令时改用 `export PYTHONPATH="$PWD:$PWD/phase2:$PWD/phase3:$PWD/phase4:$PWD/phase45"`。需提供第二阶段的 X-CLIP、SigLIP 2 本地目录，以及原项目的 LaGoVAD 和 CLIP 权重。 [前置环境](../phase2/README.md)

~~~bash
python phase5/infer.py "$VIDEO" phase5/evidence/lock.json "$XCLIP" "$SIGLIP" "$OUTPUT" \
  --query "检测有人跌倒在地并且没有立刻起身"
~~~

默认按用户原句执行，以冻结融合加滞回给出每帧分数和检索区间。英文可直接输入同一入口。 `result.json` 包含零基半开帧区间、秒区间、峰值及是否找到目标，`scores.csv` 保留逐帧时间。每次选择新的输出目录。可以用 `--mode direct|normalized|dual --translator "$MARIAN"` 显式请求离线翻译模式。翻译依赖 SentencePiece，沿用之前缓存，分数默认仍使用冻结头。模型参数 `--model dual_branch|three_branch` 用于研究对照。

~~~bash
python phase5/query_experiment.py . "$COMPLEX_MEDIA" "$URFALL" "$XCLIP" "$SIGLIP" "$MARIAN" "$CACHE"
python phase5/evaluate_queries.py models/phase2/complex-control.json \
  reports/evidence/phase2-complex-manifest.json "$STREET_SCORE_CACHE" "$CACHE" "$EVALUATION"
~~~

Lighthouse 诊断在相同 Avenue 视频上使用本地 PyAV、OpenAI CLIP ViT-B/32 与原检测头。 `LIGHTHOUSE` 固定 `9b04316efe436d0cd4082e565e22b75f5f8bdb98`，`OPENAI_CLIP` 固定 `d05afc436d78f1c48dc0dbf8e5980a9d471f35f6`，加入 Python 导入路径。本机补充 `easydict==1.14`、`ftfy==6.3.1`、`torchvision==0.29.2`、`wcwidth==0.9.5`，复用已有其余依赖。以发布者 MD5、SHA-256 验证权重。 [定位器权重](https://zenodo.org/records/13960580)

~~~bash
python phase5/grounding.py data_external/avenue phase4/evidence/avenue.json \
  "$CLIP_B32" "$MOMENT_CKPT" "$RUN/moment.json" --model moment
~~~
