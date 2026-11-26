# UCF-Crime 官方复现结果

2026-11-26，Asia/Shanghai。使用作者提交 `e2b93f859ff3077e8ce35e4ce7abae52dfe6a49b`、发布的 `best.ckpt`、`config.yaml` 和 CLIP ViT-B/16 JIT，独立作者工作树无修改。完成 290 段官方测试，复现结果与论文相差不到 0.3 个百分点。 [论文 Table 2](https://arxiv.org/html/2503.13160v3#S6.T2) · [作者评估源码](https://github.com/Kamino666/LaGoVAD-PreVAD/blob/e2b93f859ff3077e8ce35e4ce7abae52dfe6a49b/src/full_length_eval.py)

| 指标 | 作者程序本轮输出 | 保存分数重算 | 论文 Table 2 |
| --- | ---: | ---: | ---: |
| ROC-AUC | 80.83% | 80.834335% | 81.12% |
| AP | 26.41% | 26.410607% | — |
| AUC 差距 | −0.29 个百分点 | −0.285665 个百分点 | — |

## 数据与运行

- 150 段正常、140 段异常、156 个原时间区间。290 段全数通过 HTTP 206 / Content-Range、长度、CRC32、SHA-256 记录和 FFmpeg 完整解码。共 1,111,808 解码帧。ZIP 中选中成员的压缩数据量 7,840,882,678 字节，最终原视频 7,988,909,023 字节。没有下载完整 ZIP。单个大成员首轮超过本地 350 MB 单请求限额，旧任务停止为 143。采用最多 96 MB 的连续请求后通过整成员 CRC，已下载文件未重新下载。账面有 1 次恢复事件，最终失败视频 0。 [官方来源与前置核对](UCF_OFFICIAL_RESUME.md)
- 测试清单 `ucf_test_anno.json` 保持作者 SHA-256 `64b8886b94897c681c4b21fdb46072e1ca4901a1157a3d2fe5077afd304ae1fe`。沿用第 4 帧起每 8 帧采样、224×224、作者 CLIP 归一化和 batch 256。290 个特征数组均为有限的 `[T,512]` FP16，输入检测模型前按作者代码转 FP32。完整核对每段采样帧和解码 PTS。
- 种子 7，512 时间步不重叠，UCF 类别 verbalizer 和 `cls_bin_logits.sigmoid()`。共 138,953 步、10,523 个阳性步和 447 个模型前向块，62 段超过 512 步。预测范围 0.00059738–0.99093610。用作者舍入区间重算 ROC-AUC/AP，匹配官方程序四位小数。AP 是平均精确率。
- AutoDL RTX 3090 24 GiB，Python 3.11.9、Torch 2.6.0+cu124、TorchVision 0.21.0+cu124、Transformers 4.56.0、Lightning 2.3.3、TorchMetrics 1.4.0.post0、Decord 0.6.0、FFmpeg 4.3。沿用原环境和 11 文件哈希核验。作者模型推理 Torch 峰值分配 353.77 MiB、保留 376 MiB。全流程设备显存采样峰值 4,032 MiB，含 CLIP。模型同步前向累计 7.95 秒，约 17,482 特征步/秒，不含解码、特征提取和磁盘。最后一次正式脚本 10:31:33–10:35:28，共 3 分 55 秒，复用前置批次的 286 段特征。首个 Range 09:31:56，正式结果 10:35:28，按 ¥1.48/小时估算该时段约 ¥1.57，账单按实际开机时间计算。 [权重哈希](../cloud/weights.sha256)

## 复核与差异

完整 290 段身份、媒体 SHA-256、特征步数、采样时间戳、分块和正负方向全数通过审计。差异可能来自已记录的 PyTorch 2.4.0 到 2.6.0 的部署兼容性差异、CLIP/Decord 运行栈及作者发布权重与论文运行产物的细节。没有隔离实验支持把 0.29 个百分点归给某项。保留原分数和标签作为后续对照，未调整阈值、提示、模型结构和权重。

云端主目录 `/root/autodl-tmp/lagovad-ucf-official-20261126.rpvrXQ/`。完整预测在 `official-results/predictions.jsonl`，配套 `alignment.jsonl`、`video-summary.csv`、两份输入清单、环境和分阶段日志。已复制到本机实验归档。本机证据包的 SHA-256 为 `a7c8eb16dbe18ba1ca721cb12016da82a4e0e3994a5ed573096f0e6517f4cfc3`。共享仓库提供 [审计汇总](evidence/ucf-official-20261126-summary.json) 和 [290 段预测摘要及文件哈希](evidence/ucf-official-20261126-video-summary.csv)。

- 分数 SHA-256 `5e7271614a3fd1480c6188ae25d24481479213f331e36a0b43782aa30e9eb8da`
- 特征清单 SHA-256 `756759268324a3a990695aa5d8a71904d0ad957c0c94d80b23d034eb11673d1a`
- 帧对齐清单 SHA-256 `7048174bd87330a37155015469f9923563685117c319daf754bebe7d9af73828`
- 11 项模型、CLIP 和配置哈希列于仓库，按作者原样保留。
- 数据处理基于用户确认的许可和私有实例。原视频、缓存和模型文件均保存在各自独立存储。

## 复跑

安装环境的既有步骤见 [云端交接](../CLOUD_HANDOFF.md)。以下命令假定作者工作树及模型文件已经准备好，`UCF_RUN` 是云端数据盘的独立实验目录，已获官方数据处理权限。评估时会创建 `official-results`，恢复时使用新的结果名以保留历史。

```bash
base=/root/autodl-tmp
project=$base/C-track-LaGoVAD
export LAGOVAD_OFFICIAL_ROOT="$base/LaGoVAD-official-reproduction"
export PATH="$base/envs/lagovad-cu124/bin:$PATH"
export CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1
mkdir -p "$UCF_RUN/data/other_datasets"
python -u "$project/cloud/stage_ucf_ranges.py" "$UCF_RUN" \
  "$LAGOVAD_OFFICIAL_ROOT/data/other_datasets/ucf_test_anno.json"
bash "$project/cloud/run_ucf.sh" "$UCF_RUN/data" "$UCF_RUN/official-results"
python "$project/cloud/ucf_audit.py" "$UCF_RUN"
python "$project/cloud/ucf_alignment.py" "$UCF_RUN/data" "$UCF_RUN/official-results/alignment.jsonl"
```
