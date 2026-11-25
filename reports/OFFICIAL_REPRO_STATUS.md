# 官方复现核查

## 仓库与权重

独立完整克隆的 HEAD 为 `e2b93f859ff3077e8ce35e4ce7abae52dfe6a49b`。比赛仓库 `upstream/` 中 51 个跟踪文件的 Git blob 均与对应作者文件一致。部分 Windows 工作副本存在 CRLF/LF 差别。作者大仓还包含特征提取和官方标注等比赛副本未纳入的文件。官方跟踪源码无变更。

| 文件 | 两份本地副本比对 |
|---|---|
| `best.ckpt` | SHA-256 一致，`1b650e0886562fba04280ce2d198b939a6f477693e3ce7d5d6e2bc88b7948708` |
| 配套 `config.yaml` | 一致，`e2267215dff074e8485b22648939c30acb20b4ceb0c3a81aab1385127f728b39` |
| Hugging Face CLIP `pytorch_model.bin` | 一致，`ec89c7b09c749a60aae3c9cd910516f24b58214a7df060b48962d14c469cfbf0` |
| 作者提取器用的 OpenAI CLIP JIT `ViT-B-16.pt` | 官方克隆中已核验原链接指纹 `5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f`。与 HF 格式不同，不能由文件哈希断言跨格式的张量或数值完全相同。 |

独立目录的部署指南为 `CLOUD_SETUP.md`。作者环境 Python 3.11.9／Torch 2.4.0／CUDA 12.4／Transformers 4.56.0。本云端环境只在框架及依赖上做必要调整，使用 Torch 2.6.0+cu124、TorchVision 0.21.0+cu124，以满足 Transformers 对 CLIP `.bin` 的加载限制。云端未安装，数值差异未测。 [作者仓库](https://github.com/Kamino666/LaGoVAD-PreVAD) · [Transformers 加载检查](https://raw.githubusercontent.com/huggingface/transformers/v4.56.0/src/transformers/utils/import_utils.py)

## 官方数据与 HTTP Range

官方站点提供完整 ZIP 及 Dropbox 分包。未找到数据作者发布、且经验证只含这 290 个原始视频的独立包。第三方同名测试包没有完成来源、逐文件校验或许可核对。 [UCF 发布页](https://www.crcv.ucf.edu/research/real-world-anomaly-detection-in-surveillance-videos/) · [原数据作者仓库](https://github.com/WaqasSultani/AnomalyDetectionCVPR2018)

实测 ZIP 大小 **102,957,372,377 字节**。对官方 URL 的末尾约 1 MiB 和 ZIP 内部 `Anomaly_Test.txt` 的字节范围实际返回了正确的 Content-Range。读取名单时 ZIP CRC 验证通过。官方名单 290 个唯一文件名，与固定提交作者 JSON 的 290 个唯一视频和 290 个唯一特征路径完全对应。按官方名单中的类别目录匹配仍正好 290 个，排除 50 个动作识别目录的重名副本。150 个正常、140 个异常。索引中选中的压缩成员总计 **7,840,882,678 字节**，提取后 **7,988,909,023 字节**。

经过验证的是服务器的尾部和任意内部字节读取，以及小文件 CRC。视频范围传输、批量吞吐、AutoDL 到源站的连接、视频解码以及标注边界的内容核查仍待执行。本轮请求中无视频载荷。确认许可后，应从一个实际测试视频验证 Range、CRC 和媒体属性，再批量获取 8 段。分段工具须严格检查 206、完整 Content-Range、单次上限和 ZIP CRC。源站返回 200/403/429、归档改变或 CRC 失败时停止。本地完整 ZIP 路径已有 `stage_ucf.py`，可只解出测试成员。当前部署目录未提供已验收的视频 Range 下载器。

公开资料里的下载入口不要求申请表，资料未明确授权把这些视频放在第三方云端，也未找到允许公开再分发的许可。取得匹配用途的条款或作者确认，再把视频放入私有实例。若页面要求权限，通过公开联系方式说明团队、研究用途、私有云处理时间及不公开分发。比赛数据另核对赛方条款。 [发布者主页](https://www.crcv.ucf.edu/person/chen-chen/)

## 协议与部署核对

- 原作者采样每 8 帧，零基 4、12、20…，以 Decord 帧数与 `int(duration × avg_frame_rate)` 较小值为上界。224×224 直接缩放、OpenAI CLIP 归一化、batch 256，作者 TorchScript FP16 特征。
- 作者 eval 随机种子 7，使用 `class_names=verbalizer(classes)` 和 512 步块，`sigmoid(cls_bin_logits)`。归一化标注按特征长度换算并取整，聚合二分类 ROC-AUC/AP。论文 81.12% 是 UCF-Crime ROC-AUC，74.25% 属于 XD-Violence 的 AP。 [论文表 2](https://arxiv.org/html/2503.13160v3#S6.T2)
- `install.sh`、环境、权重哈希、`stage_ucf.py`、`run_ucf.sh`、SCP 备份与控制台关机流程已审查。新 `diagnostic_inputs.py` 固定 4 个正常＋4 个异常文件，原标注顺序保留。新 `diagnostic_run.py pilot` 使用作者同款 VideoLoader、CLIP 和官方评估入口，记录解码帧数、实际采样、解码和 CLIP 耗时、每视频每块 LaGoVAD 耗时、显存峰值、磁盘，以及设备与非有限值检查。解码和预处理在 CPU 是作者流程的一部分。模型要求 CUDA。
- `run_ucf.sh` 继续要求完整 290 条和全新输出，保留原作者模型与指标。若 OOM，先记录 GPU 峰值和 CPU 内存，再单列兼容性调整，请勿把降低 batch 后的结果与原计划日志混合。
- 本地通过 Python/Bash 语法、权重指纹、8 条固定名单及合成开发输入校验。未在 Linux RTX 4090 验证环境安装、真实解码、前向或运行时间。历史 XPU 的 8 **帧**能验证 Intel 设备的小样本推理，输入从帧 0 开始，协议不同于本次 8 **段** CUDA 预检。

数据与时间预算见 [CLOUD_COST_ESTIMATE.md](CLOUD_COST_ESTIMATE.md)。
