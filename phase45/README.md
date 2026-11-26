# 第四阶段半复跑

在仓库根目录运行。PowerShell 使用项目现有 CPU 虚拟环境，设置 `$env:PYTHONPATH="$PWD;$PWD/phase2;$PWD/phase3;$PWD/phase4"`。以下命令行采用 Bash 变量形式。模型和视频路径沿用第四阶段。 `P3` 指第三阶段 `experiment-final`，`P4` 指第四阶段本机工作目录，`ST_SCORES` 指第二阶段 ComplexVAD 缓存，`RUN` 为新目录。

~~~bash
export PYTHONPATH="$PWD:$PWD/phase2:$PWD/phase3:$PWD/phase4"
python phase45/probe.py "$AVENUE" phase4/evidence/avenue.json "$XCLIP" "$SIGLIP" "$RUN/fresh"
python phase45/audit.py . "$P3" "$P4" "$RUN/fresh" "$RUN/evidence"
python phase45/query_heads.py phase4/evidence/avenue.json "$SIGLIP" "$P4" "$RUN/evidence/head-queries.json"
python phase45/decoder_check.py models/phase2/complex-control.json reports/evidence/phase2-complex-manifest.json "$ST_SCORES" phase4/evidence/avenue.json "$P4/avenue-baseline" "$RUN/evidence/decoder.json"
~~~

紧凑原始分数 JSON 按中心保存。 `centers` 及 `fps` 给出完整帧映射，`terms` 与 `streams` 决定分数轴。初次复核时可直接对照随仓库保留的结果，不需要模型权重。 [诊断报告](REPORT.md)
