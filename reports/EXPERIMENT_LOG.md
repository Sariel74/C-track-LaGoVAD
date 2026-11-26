# 实验日志

时间采用 Asia/Shanghai。新增实验追加到文末。历史条目来自已保存的记录，缺失的信息明确标注。

## 导入前记录 · 竞赛 C 题迭代，确切运行日期未记录

随首次导入保存了 `RESULTS.md`、`RUN.md` 及 `results/` 的第 0–16 轮记录。原记录使用 40 段开发数据与 75 段测试数据，CPU BF16、2 帧/秒、128 像素。原记录基线测试 F1 为 0.120，开发集所选第 14 轮测试 F1 为 0.248，测试 Precision 0.237、Recall 0.260。每轮指标、匹配标准和执行命令见对应文件。当前会话未复跑这批数据，不能将这些指标与后续校园数据集 AUC 直接比较。

## 2026-11-24 · Avenue 原版基线

- 数据为官方 21 段测试 AVI，15,324 帧，3,712 正帧。25 FPS，640×360。每 8 帧采样，224×224 输入。
- 使用原版 LaGoVAD 与 CLIP ViT-B/16，CPU float32。通用英文查询、环境和权重位置见 [HANDOFF.md](HANDOFF.md)。
- 实测全帧 ROC-AUC 0.507119，AP 0.295511，最大分数 0.050709。固定 0.50 阈值下 0 预测区间，对 74 个标注区间的时间 IoU-mF1 为 0。
- 历史结果在本地 `local_results/avenue/`。逐帧表曾被重复运行部分覆盖，见下一条。复跑应使用独立目录。

~~~powershell
& .\.venv\Scripts\python.exe .\avenue_baseline.py --threads 8 --batch-size 16
~~~

## 2026-11-24 · 单视频体验与推理诊断

- 交互输入已验证能进入 `query_captions`。视频 04 中，输入“有人在跑步”传给模型 `a person running`，峰分 0.0069，峰位 15.36 秒，固定阈值下无区间。
- 独立完整复跑得 AUC 0.507119，采用作者 FFmpeg JPEG 流程并保留同一查询得 0.509085。权重、标签、分支、激活和帧对齐检查通过。旧基线 CSV 检查时只有前 9 段、8,626 行，旧指标却记录了 21 段。完整诊断证据另存于本机 Codex 输出 `LaGoVAD_diagnosis/`。
- 历史诊断使用一次性脚本，真实运行参数已记录于报告。该诊断入口未加入本仓库。

~~~powershell
& .\.venv\Scripts\python.exe .\avenue_demo.py
~~~

## 2026-11-24 · 实验 B，Avenue 六条固定查询

- 测试 21 段、15,324 帧，使用同一套原版权重、固定采样和二分类异常分。按下列固定查询分别运行。AUC 的标签为普通异常掩码。
- 通用异常 `0.507119`，摔倒 `0.506991`，打斗 `0.512275`，逆向行走 `0.507773`，奔跑 `0.507411`，抛包 `0.506994`。数值均为实测全帧 ROC-AUC。
- 正常帧分数的逐视频中位数约 0.002239–0.021532。通用查询同视频帧对 AUC 为 0.501441，跨视频帧对为 0.507423。另五条查询的时间排序中位 Spearman 均超过 0.998。
- 结果目录 `local_results/experiment_B_avenue_queries_20261124_204418_326083/`，含 21 张对照曲线、逐视频 AUC、行为片段对照和逐帧分数。

## 2026-11-24 · 实验 A，ShanghaiTech 固定通用查询

- 107 段、40,791 帧、17,326 正帧。使用经独立标注校验的测试划分，采样 5,192 张 856×480 JPEG。预处理、模型与通用查询同上，25 FPS 只适用于 Avenue。
- 实测全帧 ROC-AUC 0.470248，106 段可计算视频平均 AUC 0.498786。同视频帧对 AUC 0.497866，跨视频帧对 0.470021。正常帧分数的逐视频中位数约 0.002567–0.020621。
- 结果目录 `local_results/experiment_A_shanghaitech_20261124_205353_478859/`。对照报告另存于本机 Codex 输出 `LaGoVAD_AB/`。
- 官方下载入口返回 403 后从公开测试镜像提取样本；107 份标签与独立公开副本逐字节一致。数据来源见 [ShanghaiTech 官方页](https://svip-lab.github.io/dataset/campus_dataset.html)、[测试镜像](https://www.kaggle.com/datasets/mohammedabyan/shanghaitech-testing-dataset) 和 [标注交叉校验来源](https://github.com/fjchange/MIST_VAD/tree/master/data/test_frame_mask)。

### A/B 历史运行命令

当时的运行器仍在本机临时目录，复现需同时保留该脚本、已验证的数据目录、标注清单和本仓库源码。它不随这次交接提交同步。两个入口默认写入带时间戳的独立目录。

~~~powershell
$runner = Join-Path $env:TEMP 'codex-lagovad-two-experiments-20261124\run_fixed_experiments.py'
& .\.venv\Scripts\python.exe -u $runner (Get-Location).Path avenue
& .\.venv\Scripts\python.exe -u $runner (Get-Location).Path shanghaitech
~~~

## 2026-11-24 · 建立协作与交接规则

本次未运行新实验。核验前述 A/B 已保存指标及当前环境，建立交接文档并检查 Git 上传范围。历史结果保留原位置。

## 2026-11-25 · 首次同步至私有 GitHub

本次未运行新实验。按用户授权创建 Sariel74/C-track-LaGoVAD，配置远程 origin。首次 Push 后核验远程 main 对应本地提交 8042493。数据、权重、视频、缓存和本地的实验明细在项目忽略范围内。

## 2026-11-25 · LaGoVAD 论文 UCF-Crime 复现预检

- 本次未运行新实验。Windows 只检测到 Intel Arc 140T，无 NVIDIA CUDA 设备。项目 `.venv` 为 Python 3.14.7、PyTorch 2.15.0+cpu、Transformers 4.57.6，`torch.cuda.is_available()` 返回 `False`，CUDA 设备数为 0。按约定在正式复现前停止。
- 本机现存发行权重与配置已计算 SHA-256，见 [交接报告](HANDOFF.md)。未创建官方 checkout，未准备 290 段 UCF-Crime 视频，未提取特征，未执行评估。
- 论文表 2 参考 ROC-AUC 为 81.12%。本次评估视频 0 个，AUC、AP 和与论文的差距均未测。

## 2026-11-25 · Intel Arc 140T 的 LaGoVAD XPU 兼容性

- Windows 11，驱动 32.0.101.7026，独立 Python 3.11.18、PyTorch 2.8.0+xpu 和 Transformers 4.56.0。XPU 识别到一台 Intel Arc 140T。随机 256×256 矩阵乘法与 GELU 通过。
- 现有 Avenue 测试视频 01.avi 的 8 张采样帧跑通了官方 CLIP ViT-B/16 和 LaGoVAD 权重。8×512 特征与 1×8 异常分数均为有限值且位于 XPU。CLIP／LaGoVAD 单次前向分别为 0.708／2.076 秒，XPU 峰值分配约 723 MiB。
- 运行命令、权重哈希与副本改动见 [XPU 兼容性报告](XPU_TEST.md)。本次未计算 AUC。

## 2026-11-25 · AutoDL RTX 4090 正式复现准备

- 本次未运行新实验。独立克隆作者提交 `e2b93f8`，核对发行权重和 OpenAI CLIP 哈希。对官方 ZIP 只查目录索引，匹配 290 个测试文件，无视频载荷下载。
- 准备单卡 CUDA 12.4 环境、数据筛选、评估入口和存档脚本。本机验证 Bash/Python 语法、合成数据筛选和权重加载，未做模型前向。
- 云端尚未创建。UCF-Crime ROC-AUC 和 AP 未测，81.12% 为论文参考。

## 2026-11-25 · Intel XPU 报告同步核对

- 本次未运行新实验。核对 `99878f6` 保存的完整 [XPU 测试报告](XPU_TEST.md)，沿用原测量。
- 项目 CPU 环境的 `torch.xpu.is_available()` 为 `False`。独立 XPU 环境的该项为 `True`，实测识别一张 Intel Arc 140T 并完成 8 帧推理。环境与指标见 [交接报告](HANDOFF.md)。之前的 CPU 基线、XPU 实测和 AutoDL 准备记录均保留。

## 2026-11-25 · 云端诊断与 C 题基线审查

本次未运行新实验。复核 0–16 轮，发现改进最清楚的是第 9 轮的区间去碎片，复查第 15–16 轮未提供新增结果。按字节范围读 UCF 官方 ZIP 的目录与测试清单，290 项与 LaGoVAD 标注完全匹配，未下载视频内容。固定 8 段预检和 40 段独立入口已准备。费用实际为 0 元。 [整体诊断方案](CLOUD_DIAGNOSTIC_PLAN.md)

## 2026-11-25 · AutoDL RTX 3090 迁移准备

本次未运行新实验。按实际 3090／CUDA 12.4 实例规格更新共享部署脚本。核对权重哈希、作者固定提交、8 段清单与模拟设备检查。云端尚待执行环境安装及无视频预检。 [云端交接](../CLOUD_HANDOFF.md)

## 2026-11-25 · AutoDL SSH 排查

本次未运行新实验。终端握手及主机密钥验证通过，等待交互认证。 [连接排查](AUTODL_SSH_STATUS.md)

## 2026-11-25 · 确认 AutoDL 终端认证

用户确认已通过终端完成 SSH 登录。现有会话尚无可复用的连接，远端环境结果待回传，本次未运行新实验。UCF 小规模运行包装已通过合成分数日志检查。 [连接排查](AUTODL_SSH_STATUS.md)

## 2026-11-25 · 核验 AutoDL 基础镜像

已确认 SSH、RTX 3090 与 PyTorch CUDA 12.4 可用。仅核验环境，未跑模型实验。详见 [连接排查](AUTODL_SSH_STATUS.md)。

## 2026-11-26 · AutoDL JupyterLab 传输与 CUDA 实测

SCP 在密码提示后断开，通过已租实例的 JupyterLab 完成私有上传。整包及 11 个模型与配置文件 SHA-256 校验通过，两个云端仓库独立保存。RTX 3090 的基础镜像矩阵乘法通过。独立 Python 3.11.9 与 FFmpeg 4.3 启动通过，合成 MPEG-4 样本读取 48 帧。cuDNN 下载缓慢，已停止安装。模型加载和 UCF 推理未运行，无 AUC 或 AP。 [部署进度](AUTODL_SSH_STATUS.md)

## 2026-11-26 · AutoDL RTX 3090 官方权重与合成视频推理

独立环境 PyTorch 2.6.0+cu124 和 Python 3.11.9，通过 `pip check`。CLIP 和 LaGoVAD 原版权重在 RTX 3090 加载成功，88 个 checkpoint 键、196 个独立 CLIP 文本键、0 个意外键。2 秒合成灰色视频 48 帧抽取 6 帧，输出 6 个有限分数，均为 0.0676774234。解码 0.017878 秒、CLIP 前向 0.433414 秒、LaGoVAD 前向 0.241956 秒。显存峰值分配 691.752 MiB。无正式 AUC、AP 或 IoU-mF1。 [逐步日志和复现命令](AUTODL_SSH_STATUS.md)


## 2026-11-26 · RTX 3090 Avenue 真实视频迁移诊断

原版权重、CLIP ViT-B/16 和作者推理入口。固定 4 段预检后扩至 21 段，复用原四段缓存。共 15,324 帧 / 3,712 阳性帧，CUDA 峰值已分配 1,446.473 MiB。原类别头 ROC-AUC / AP 为 0.4906 / 0.2669，开放查询为 0.4802 / 0.2612。相似度减正常描述的预检 AUC 0.7055，全划分降为 0.4787。三步均值全划分 AUC 0.4790。没有训练、修改权重或根据标签调参。UCF-Crime 和比赛指标本轮未测。 [设置、逐段产物与队友命令](REAL_VIDEO_EVALUATION.md)


## 2026-11-26 · UR Fall 正常／跌倒预检与 Avenue CLIP 零训练对照

UR Fall 固定前四段 ADL 和前四段跌倒共 1,241 帧、155 采样点。以序列最大值计分，六种方法视频级 AUC/AP 都是 1.0000，样本仅 8 个，不能据此排定模型优劣。运行 26 秒，峰值分配显存 763.458 MiB。随后复用同一批 Avenue 缓存，纯 CLIP 单异常相似度帧级 AUC/AP 为 0.6245/0.4306，异常减正常为 0.5419/0.3825。LaGoVAD 类别头为 0.4906/0.2669，开放查询头为 0.4802/0.2612。没有训练、重新下载权重、修改模型或使用比赛数据。 [对照设置和逐段摘要](REAL_VIDEO_EVALUATION.md)


## 2026-11-26 · 恢复 UCF-Crime 官方复现并核验数据

本次未运行新实验。三方核对 290 段清单及 156 个时间区间，实测 AutoDL Range 206，本地选取官方 ZIP 内部名单并通过 CRC。原视频私有云使用条款未落实，首段视频、后续评估和 VadCLIP 均暂停。 [接续报告](UCF_OFFICIAL_RESUME.md)

## 2026-11-26 · RTX 3090 正式 UCF-Crime 290 段复现

固定作者提交及原版权重。按官方 ZIP Range 验证并完整解码 290 段。首段、批次和全量使用同协议。共 138,953 特征步、10,523 个阳性步、447 块。官方 ROC-AUC/AP 0.8083/0.2641，独立重算 0.8083433509/0.2641060650，比 81.12% 低 0.285665 个百分点。保存逐块、采样 PTS、分阶段日志、媒体及权重哈希。 [评估与独立复跑](UCF_OFFICIAL_RESULTS.md)

## 2026-11-26 · KTH 原始场景的人员留出查询对照

51 段原 KTH d1，24 开发、27 留出，walking/running 查询，jogging 难负例，开发组选阈值。留出 LaGoVAD 帧 ROC-AUC/AP 0.6056/0.3722，区间 F1 0.5097，无目标误报 30/36。单帧 CLIP 0.4528/0.3733，F1 0.5017。固定竞争文本和三步均值未稳定改善。五路查询选择率均 50%。RTX 3090 端到端 19.64 秒，Torch 峰值 1,062.94 MiB。没有比赛官方指标。 [实验、证据、命令](C_TRACK_MODEL_RESEARCH.md)

## 2026-11-26 · UCF 排序诊断与 VadCLIP 对照前核验

在已归档的精确预测上离线重算。UCF 同视频配对 AUC 0.6488，跨视频 0.8090。512 步以内和更长组分别为 0.7739 和 0.8325。按视频分层重采样 400 次，ROC-AUC 95% 区间 0.7335–0.8644。VadCLIP 官方名单 290 个视频及二值标签一致，只有 58 个同位置条目。VadCLIP 官方帧标签数量 1,109,888，与按段向下取 16 倍数后的 1,109,824 存在差额。未新增 UCF GPU 推理或使用未确认权重。 [审计报告](UCF_OFFICIAL_RESULTS.md)

## 2026-11-26 · X-CLIP 同视频查询与时序输入消融

本机 CPU、同 51 段 KTH 和相同文本。冻结 X-CLIP ViT-B/32，真实八帧窗口与八份中心帧各跑一次。留出八帧原 logit AUC/AP/F1 0.4641/0.3276/0.4746，重复帧 0.4709/0.3315/0.5000。竞争文本分别为 0.5201/0.3523/0.5035 和 0.5319/0.3763/0.5017，四路误报均 36/36。端到端 426.79 秒和 425.15 秒。按开发分数选择阈值，暂无稳定提升。 [运行与摘要](C_TRACK_MODEL_RESEARCH.md)

## 2026-11-26 · 第二阶段 C 题指标及真实 UR Fall 查询实验

按题面实现每段 GT 的最大 IoU、五阈值 mF1 和合计 S。对 05–10 的原始预览及帧标签核对后使用 10 段，冻结 LaGoVAD、CLIP、X-CLIP 与 SigLIP 2，训练有／无多尺度的融合头。留出 4 段，原 LaGoVAD S 0.9933，开发锁定多尺度融合 S 0.9983。另在 11–14 的 7 段全新留出检验固定的视频内分数基线差值，只改善英文改写，中文定位仍失败。 [实验对照](MODEL_COMPARISON.md)

## 2026-11-26 · 中英文融合校准及街景接续

8 个全新 UR Fall 源序列用于固定的双语优化比较。中文主句 mF1 从 0 提升至 0.08，S 从 0.4558 至 0.4984，中文改写 mF1 仍为 0。英文改写 S 从 0.4643 降至 0.4477，4 个无目标查询均无误报。同期完成 ComplexVAD 十个原视频成员与 13 个片段的固定清单，推理现场见 [交接](C_TRACK_HANDOFF.md)。
