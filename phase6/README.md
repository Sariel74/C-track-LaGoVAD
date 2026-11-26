# 第六阶段复跑

从仓库根目录使用第五阶段 CPU 环境。把根目录、phase2、phase3、phase4、phase5 和本地 OpenAI CLIP、Lighthouse、UniVTG 源码目录加入 Python 导入路径。第三方提交、权重来源和 SHA-256 见 [模型清单](evidence/model_manifest.json)。UniVTG 同时需要作者发布的 opt.json。依赖沿用第五阶段，使用 PyAV 媒体解码。

以下使用 Bash 变量。三个媒体根目录与前期实验一致。每条命令输出到仓库外目录。

~~~bash
python phase6/ground.py "$CLIP_B32" "$QD" "$RUN/qd.json" --model qd \
  --data data_external/avenue phase4/evidence/avenue.json \
  --data "$COMPLEX_MEDIA" reports/evidence/phase2-complex-manifest.json \
  --data "$URFALL_MEDIA" reports/evidence/phase3-final-manifest.json
python phase6/ground.py "$CLIP_B32" "$UNI" "$RUN/uni-official-anchor.json" --model uni --config "$UNI_OPT" \
  --data data_external/avenue phase4/evidence/avenue.json \
  --data "$COMPLEX_MEDIA" reports/evidence/phase2-complex-manifest.json \
  --data "$URFALL_MEDIA" reports/evidence/phase3-final-manifest.json
python phase6/evaluate.py . "$PHASE2_STREET_CACHE" "$PHASE5_QUERY_CACHE" "$RUN/evaluation-final" \
  --native "$RUN/qd.json" "$RUN/uni-official-anchor.json"
~~~

模型维持第五阶段默认，可直接在本机以原中文或英文查询运行。 [实际比赛基线入口](../phase5/README.md) · [第六阶段结果](REPORT.md)
