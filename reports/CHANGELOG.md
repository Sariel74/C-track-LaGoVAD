# 项目变更日志

新增条目按时间追加到文末。

## 导入时 · 初始版本

- `1009ed2` 导入竞赛 C 题适配、原版模型源码、运行文档及已有实验记录。主要目录为 `upstream/` 和 `results/`。

## 2026-11-24 · Avenue 基线与体验

- 新增 `avenue_baseline.py`，支持数据完整性检查、预训练检查点加载、原版查询分支推理、时间区间、逐帧图及指标。将当前 Transformers 所需的 CLIP 接口兼容集中在基线脚本。
- 新增 `avenue_demo.py`，支持在 PyCharm 输入测试视频与文本、复用单视频视觉特征、显示分数并生成独立体验结果。
- `.gitignore` 添加 `/data_external/`，使下载数据与标注保持在本地。
- 推理诊断及 A/B 由本地临时脚本运行，既有上游模型文件未改动。

## 2026-11-24 · 建立团队协作规范

- 新增 `AGENTS.md` 与 `reports/{HANDOFF,EXPERIMENT_LOG,CHANGELOG}.md`，持久记录分工、实验、交接和提交规则。
- 扩展 `.gitignore` 的本地权重、视频、密钥和代理配置规则；保留原规则。
- 将已有 `avenue_baseline.py` 与 `avenue_demo.py` 纳入跟踪。没有删除旧代码或结果。
- 记录已发现的结果目录一致性问题。此次未修改实验写入实现，复跑先使用独立 `--output` 目录。

## 2026-11-25 · 首次同步至 GitHub

- 创建私有仓库 Sariel74/C-track-LaGoVAD，并用 origin 跟踪远程 main。
- 验证首次 Push 和远程提交。更新三个交接文件，保留现有实验记录及源码。

## 2026-11-25 · 记录 UCF-Crime 原论文复现预检

- 更新 `reports/HANDOFF.md`，记录 NVIDIA CUDA 检测、现存权重哈希、官方复现参数和停止位置。
- 追加 `reports/EXPERIMENT_LOG.md`，区分论文参考成绩和本次未运行的实测项目。项目代码及权重未修改。

## 2026-11-25 · 记录 Intel XPU 兼容性测试

- 新增 `reports/XPU_TEST.md`，更新交接与实验日志。独立环境、测试脚本及适配副本存于项目外。

## 2026-11-25 · 准备 AutoDL 官方复现

- 项目外独立克隆作者仓库，提供 `CLOUD_SETUP.md`、`REPRODUCTION_CHECKLIST.md` 和 `cloud/`。
- 更新三份交接文档。比赛项目源码、PyCharm 环境和实验结果保留。

## 2026-11-25 · 整理 Intel XPU 报告以同步 GitHub

- 核对 `99878f6` 中的 `reports/XPU_TEST.md`。更新交接、实验日志和本变更日志，记录 CPU 历史环境与已验证的独立 XPU 环境。

## 2026-11-25 · 核查云端与比赛基线

- 新增整体方案、官方状态、比赛基线、预算、后续实验五份报告，更新交接。
- 在独立官方目录的部署层增加 8 段计时、40 段开发输入及历史第 0 轮对照入口。官方模型与比赛源码保留。

## 2026-11-25 · 同步 AutoDL RTX 3090 部署

- 新增 `CLOUD_HANDOFF.md`、`docs/cloud/` 和 `cloud/`。部署入口支持独立作者克隆、锁定 CUDA 环境及无视频验证。
- 更新两份项目日志和交接，扩充本地数据与环境忽略项。未变更模型源码。

## 2026-11-25 · 记录 AutoDL SSH 排查

- 新增 `reports/AUTODL_SSH_STATUS.md` 并更新交接。无代码变更。

## 2026-11-25 · 补齐 UCF 试跑分数日志

- 小规模试跑按视频和特征偏移记录 `cls_bin_logits.sigmoid()`、耗时和峰值显存。
- 更新 AutoDL SSH 排查和交接，记录用户已在终端完成认证、远端实测待回传。

## 2026-11-25 · 记录 AutoDL 实测环境

- 更新云端 SSH 状态及三份交接文档。无模型或脚本改动。

## 2026-11-26 · 记录 JupyterLab 传输和云端预检

更新 `CLOUD_HANDOFF.md`、`reports/AUTODL_SSH_STATUS.md`、`reports/HANDOFF.md`、`reports/EXPERIMENT_LOG.md` 和本文件。补录上传失败位置、成功传输、权重校验、CUDA 实测与独立环境安装恢复命令。代码和模型无修改。

## 2026-11-26 · 记录 RTX 3090 安装完成与 CUDA 推理

更新 `CLOUD_HANDOFF.md`、`reports/AUTODL_SSH_STATUS.md`、`reports/HANDOFF.md`、`reports/EXPERIMENT_LOG.md` 和本文件。记录缓存续装、软件包校验、Decord 包装修正、模型权重加载与合成视频实测。未修改共享代码或模型结构。


## 2026-11-26 · 增加 Avenue 真实视频诊断

新增 `cloud/avenue_transfer.py` 与 `reports/REAL_VIDEO_EVALUATION.md`。脚本复用作者特征提取和模型，校验原帧标签对齐，缓存带输入和输出哈希的逐段结果，分别报告跨视频汇总和单视频 AUC。更新交接和实验日志，保留历史结果。


## 2026-11-26 · 增加独立真实视频与缓存消融对照

新增 `cloud/urfall_transfer.py`、`cloud/avenue_clip_control.py`，与云端实测脚本的 SHA-256 一致。记录 UR Fall 8 段的序列评分和 Avenue 同特征的纯 CLIP 对照，更新交接、实验日志并标明比赛历史数据的当前可核验状态。


## 2026-11-26 · 记录 UCF-Crime 正式复现前检查

新增 `reports/UCF_OFFICIAL_RESUME.md`，更新 `reports/HANDOFF.md` 和 `reports/EXPERIMENT_LOG.md`。无代码、权重或环境变更。

## 2026-11-26 · 归档 UCF 正式复现和 KTH 查询对照

- 补录 UCF 下载、评估及逐段审计证据。此前 `794d1bb` 增加了可续的 ZIP64 Range 下载、原作者评估包装、PTS 对齐和独立指标复算；`dbc9291` 记录首份完整报告。
- 新增 `cloud/kth_stage.py`、`cloud/kth_query_control.py` 和 `reports/C_TRACK_MODEL_RESEARCH.md`。把实测方法、人员划分、阈值和摘要交接给队友。
- 更新 `reports/HANDOFF.md`、`reports/EXPERIMENT_LOG.md`、`reports/UCF_OFFICIAL_RESUME.md` 和 `reports/UCF_OFFICIAL_RESULTS.md`。更新采用的阶段标识，保留历史记录。

## 2026-11-26 · 核对 UCF 跨视频排序与比赛查询模型

- 新增 `cloud/ucf_rank_diagnostic.py` 和 `cloud/audit_vadclip_split.py`，附独立指标摘要、同视频与跨视频配对分解、两套标签口径及可复跑命令。
- 新增 `cloud/kth_xclip.py`，提供八帧及中心帧重复实验。原 KTH 对照复用抽出的 `cloud/kth_query_metrics.py`，评价逻辑保持一致。
- 新增 `cloud/audit_competition_split.py`，验证来源分组、文件哈希、解码长度与明示的查询标签。更新现有比赛、论文、云端和交接报告。已归档结果、作者模型及权重保留。

## 2026-11-26 · 建立第二阶段研发分支与统一评分

新增 `phase2/`，包括真实数据校验、四种预训练主干、训练融合、阈值搜索、单视频推理和精确 C 题评分。新增第二阶段数据、对照及证据报告，保留原代码与模型。

## 2026-11-26 · 双语实验与账号交接

增加双语打分、固定头对照和跨数据冻结推理工具。补充真实视频清单、中英文对照摘要与当前实验恢复步骤。

## 2026-11-26 · 补齐街景测量与接续文件

新增两份街景评估摘要和锁定模型配置，更新交接结果。代码和官方基线未改。

## 2026-11-26 · 新增离线译文对照

新增 phase2/translate_ablation.py、两组实测 JSON 与复跑说明。冻结分数融合和定位策略，日常推理入口沿用原设置。

## 2026-11-26 · 增加可训练时序头与严格指标对照

增加可选残差推理入口、时序与口径交叉消融、独立 UR Fall 视频清单、PR-AUC、旧预测核验和结果图表。冻结模型和原有实验保留。

复跑校验已核对。冻结配置与两份室内清单保留归档原始字节，Git 检出后仍可通过配置和缓存的 SHA-256 检查。

## 2026-11-26 · 第三阶段

- 新增 `phase3/` 的高维特征缓存、跨模态头训练、单视频入口和绘图。
- 保留历史街景清单原始字节，便于复用第二阶段缓存。新增独立留出清单、锁定记录、完整指标、日志和图。
- 更新运行说明、实验日志和交接。

## 2026-11-26 · 第四阶段

- 新增 phase4 交叉注意力、正常和困难负查询训练、自适应提取、预测归档及报告。

## 2026-11-26 · 第四阶段半

- 新增逐事件诊断、双语查询分数、独立指标复核及开发集解码对照。

## 2026-11-26 · 第五阶段

- 新增 phase5 查询实验、统一评估、检索推理及事件定位对照。

## 2026-11-27 · 第六阶段

- 新增 phase6 的官方模型 CPU 适配、比较、运行验证和错误归档。

## 2026-11-27 · 最终交付

- 新增统一入口、区间并集、候选重排、三语句模式对照及队友交接。

## 2026-11-27 · 现有模型优化

- 新增普通活动参照、多尺度候选和三种融合策略，并接入统一入口。

## 2026-12-05 · 队友交接文档

- 新增 [项目总体说明](../docs/team_handoff/PROJECT_OVERVIEW.md)、[实验沿革](../docs/team_handoff/EXPERIMENT_HISTORY.md)、[下一步任务](../docs/team_handoff/NEXT_STEPS.md) 和 [运行指南](../docs/team_handoff/REPRODUCTION_GUIDE.md)。
- 更新维护者交接与实验日志。模型、配置和实验结果文件保持原样。
