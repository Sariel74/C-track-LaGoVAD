# UCF-Crime 官方复现接续记录

2026-11-26，Asia/Shanghai。当前复现仅使用 LaGoVAD 作者的 UCF-Crime 划分、原模型和原评估。按规定停在第一段视频下载前，等待确认原始视频可在现有私有 AutoDL 实例处理。此轮没有下载 UCF 视频，没有运行推理或 VadCLIP，无可报告的 ROC-AUC、AP 或论文差距。

## 数据来源及标注

- 作者仓库在本机及 AutoDL 均为 `e2b93f859ff3077e8ce35e4ce7abae52dfe6a49b`，云端作者跟踪文件无改动。作者 `data/other_datasets/ucf_test_anno.json` 的提交原始字节 SHA-256 为 `64b8886b94897c681c4b21fdb46072e1ca4901a1157a3d2fe5077afd304ae1fe`，Windows 工作副本换行规范化后相同。 [作者 290 段清单](https://github.com/Kamino666/LaGoVAD-PreVAD/blob/e2b93f859ff3077e8ce35e4ce7abae52dfe6a49b/data/other_datasets/ucf_test_anno.json)
- 以发布 ZIP 的 `Anomaly_Test.txt`、发布方时序标注 TXT 和作者 JSON 三方比对。290 个视频名一一对应，150 段正常和 140 段异常，作者 JSON 的特征路径也全部唯一。按发布清单的完整类别目录挑出 ZIP 成员，避开动作识别中的重名视频。发布时序标注与作者 JSON 均含 156 个有效区间。类别和正负方向完全一致；把原始帧边界除以每段相容的整数帧数可以回推出所有作者边界。需等真实视频到位后核对该帧数与解码结果。
- 作者标注的 5 个区间上界略大于 1，最大约 1.001168，与发布帧标注归一化一致。保留发布的 JSON，由作者的舍入和切片逻辑处理，不更改标签。两套标签中的发布帧坐标与作者归一化坐标分别保留。 [UCF 发布页面及说明](https://www.crcv.ucf.edu/projects/real-world/)
- 发布站的 Dropbox 分包是作者认可的另一路线。尚未证实存在只包含 290 个原始测试文件的官方独立包。UCF 说明文件直连下载成功，内容列出目录和数据划分，未写第三方云存储、处理或再分发条款。UCF 项目页列出的联系作者为 Waqas Sultani。需获得发布方的明确答复、许可条款，或用户已有的适用授权。公开下载链接不提供该确认。 [下载及联系页](https://www.crcv.ucf.edu/research/real-world-anomaly-detection-in-surveillance-videos/) · [作者 ZIP 与镜像](https://www.crcv.ucf.edu/chenchen/datasets/)

## 实测 Range、校验和日志

| 证据 | 实测 |
| --- | --- |
| 官方 ZIP 总大小 | 102,957,372,377 字节 |
| 本地及 AutoDL 尾部 `102957306841-102957372376` | 两端均 `206 Partial Content`，正确 `Content-Range`，均返回 65,536 字节，SHA-256 `db9521cce3aa88d3a722bea832a202444501c371c2159138484cba458d7ad3a2` |
| 本地 ZIP64 中央目录 `102957067479-102957372278` | `206 Partial Content`，304,800 字节，1,981 项。SHA-256 `8413164c77f1176c7ecd565edc4fe4ca1cc92193bda6e0f5d5fdff5d22e0fa12` |
| 本地读取 ZIP 内部 `Anomaly_Test.txt`，`9235-10329` | 仅请求 1,095 字节，解压后 13,056 字节，CRC32 `99f59d40`，SHA-256 `afcb2a6bffe7286607e08c864425964d8784cbd5b1f263e03b76025e11548de7` |
| 发布时序标注 ZIP | 177,408 字节，全部成员 CRC 校验通过。SHA-256 `3b11863138b766351ed8893159ca94d8f7465abf1278f2b63c7058463abdfa79` |
| 290 段按目录选中 | 压缩 7,840,882,678 字节，解压 7,988,909,023 字节 |
| 首段预检候选 | 最小正常视频 `Normal_Videos_881_x264.mp4`；ZIP 本地头偏移 26,101,630,725，压缩 465,358 字节，解压 533,316 字节，预期 CRC32 `5196b867`。视频本身尚未请求。 |

AutoDL 的第一次命令报 `curl: option --range=-65536: is unknown`，随后 `grep: /root/autodl-tmp/lagovad-ucf-precheck-20261126.19uMzT/range-headers.txt: No such file or directory`，curl 退出码 2。改用 `-r 102957306841-102957372376` 后正常返回 206，退出码 0。Windows 经本地代理读取发行说明时曾报 `curl: (28) Connection timed out after 18006 milliseconds`，直接访问取得原说明，SHA-256 `2c686046a9248bf7ff81aa03b2b44166519b0f31f8c6cf8c7a3eaf76c418320c`。ZIP 内部文本已验证可单独取出，视频传输速度及完整成员的实际校验仍待第一段预检。

云端 `/root/autodl-tmp/lagovad-ucf-precheck-20261126.19uMzT/` 保存 `inventory.log`、`range.log`、响应头及尾部索引。Windows 本轮目录 `C:/Users/13288/Documents/Codex/LaGoVAD-AutoDL-session/ucf-official-20261126/` 中的 `ucf-test-inventory.csv` 是生成的完整 290 段索引，含官方路径、标注、成员偏移、大小和 CRC。SHA-256 为 `53302f9dcec491a8227f0f9de6c58fd19e3749d6ac190ebcfe95be667e78ae50`。原始标注和索引留在本机。

## 云端资源和已验证环境

09:00 CST，`/root/autodl-tmp` 总量 53,687,091,200 字节，剩余 38,075,625,472 字节（35.46 GiB）。现有 50 GiB 盘可存选择提取的 290 段、特征和日志，完整 103 GB ZIP 放不下。RTX 3090 可见，24,576 MiB，空闲 24,126 MiB。Python 3.11.9、PyTorch 2.6.0+cu124、CUDA 12.4、cuDNN 9.1.0.70、Transformers 4.56.0、Lightning 2.3.3、TorchMetrics 1.4.0.post0、Decord 0.6.0、FFmpeg 4.3。依赖和模型沿用既有实例。[11 个权重／配置校验](../cloud/weights.sha256)。之前的模型加载实测与日志见 [部署状态](AUTODL_SSH_STATUS.md)。

既有实例账单中已结算支出约 ¥17.44，按 ¥50 项目上限账面尚约 ¥32.56，未包含未结算用量。项目预算与 AutoDL 账户可用余额分别核对。当前费率 ¥1.48/小时，未申请额外收费资源或充值，保持现有实例运行。实际下载吞吐、模型用时和整轮费用等到单段及 10–20 段实测后估算。

## 队友复跑顺序

1. 确认发布方允许在指定私有云执行实验，并按许可存储。第一段用上表中的正常成员，从其 ZIP 本地头读取文件名和 extra 长度，按实际 ZIP 头算出压缩正文区间。只接受精确的 206/Content-Range 和匹配的大小及 CRC，记录原视频 SHA-256。不触发整包回退。
2. 将该视频放入一个独立数据根的 `other_datasets/ucf_videos/`，写一份只含该行的作者 JSON 子集供预检，既不动作者工作树也不写入完整评估根。用下面的官方入口提取特征，再用 `cloud/diagnostic_run.py` 的 `extract_video` 和 `cloud/official_entry.py` 的官方评估观察钩子检查实际采样帧、PTS、特征形状、CUDA 分数与耗时。已有 `diagnostic_run.py pilot` 的固定 8 段入口留作历史参考，本次 10–20 段需明确选定且按作者 JSON 次序构建子集。正常单段无法定义有意义的 AUC。
3. 单段成功后预先冻结 10–20 段的名单，含正常与多种异常，保留类别和帧间标注。核对每段下载、解码、特征和能否运行作者指标，再估算剩余预算。通过后才获取剩余测试视频。
4. 正式根放原样 290 条 JSON。用作者提取器与 `src/full_length_eval.py`。沿用从零基第 4 帧起每 8 帧、224×224、官方归一化、CLIP batch 256、种子 7、512 步分块、类别 verbalizer、`cls_bin_logits.sigmoid()`、特征步 ROC-AUC 和 AP。官方分数输出只保留四位小数，提交结果时还需开启只读观测钩子保存逐视频预测，以便复核更高精度。官方论文 UCF-Crime 的对照基准是 81.12%。 [论文 Table 2](https://arxiv.org/html/2503.13160v3#S6.T2)
5. 完整 LaGoVAD 基线完成后再开始 VadCLIP。复用同一批视频以及同一套原始标签和划分，分别保留原作者评估，并解释训练监督和计分时间轴的差别。

以下是现有环境的正式入口，须在完整且合规的数据准备好后使用。包装层复用已验证的本地 CLIP 加载与 Transformers 兼容处理。

```bash
base=/root/autodl-tmp
project=$base/C-track-LaGoVAD
export LAGOVAD_OFFICIAL_ROOT="$base/LaGoVAD-official-reproduction"
export PATH="$base/envs/lagovad-cu124/bin:$PATH"
export CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1
bash "$project/cloud/run_ucf.sh" "$FULL_DATA_ROOT" "$NEW_RUN_DIR"
```
