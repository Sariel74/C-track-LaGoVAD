# C-track-LaGoVAD 最新交接

更新于 2026-11-25，Asia/Shanghai。

### 1. 本次任务

在项目外建立独立 `xpu_test` 环境，验证 Intel Arc 140T 能运行官方 CLIP ViT-B/16 和官方 LaGoVAD 发布权重。1 个短窗口的完整推理通过。 [XPU 验证报告](XPU_TEST.md)

### 2. 修改的代码

- 新增 `reports/XPU_TEST.md`，记录源码审查、实测数据、权重哈希和命令。
- 更新 `reports/HANDOFF.md`，追加 `reports/EXPERIMENT_LOG.md` 与 `reports/CHANGELOG.md`。
- 项目外 `C:/Users/13288/Documents/Codex/LaGoVAD_XPU_20261125/` 新增两个测试入口和独立环境。源代码副本只适配 `src/models/LaGoVAD/modeling_clip.py` 的 Transformers 接口和本地文本权重加载。项目原环境与原始源码保留。

### 3. 实验环境

Windows 11 家庭版中文版 25H2（26200.9974），Core Ultra 7 255H、Intel Arc 140T，Windows 显卡驱动 32.0.101.7026。测试用 Python 3.11.18、PyTorch 2.8.0+xpu、TorchVision 0.23.0+xpu、Transformers 4.56.0、Lightning 2.3.3、PyAV 16.1.0、NumPy 1.26.4。XPU 检测到 1 台设备。CUDA 不可用。

### 4. 实验设置

作者发布的 `best.ckpt` 和 `config.yaml`，OpenAI CLIP ViT-B/16 TorchScript 视觉编码及同型号本地文本权重。使用现有 Avenue 测试视频 `01.avi`，640×360、25 FPS，取 0 到 56 帧内每 8 帧一张，输入 224×224。分类提示来自作者 UCF 类别与 verbalizer，随机种子 7，使用 `sigmoid(cls_bin_logits)`。执行命令与哈希见 [XPU 验证报告](XPU_TEST.md)。

### 5. 实验结果

- 随机矩阵乘法与 GELU 在 `xpu:0` 输出有限的 256×256 张量。
- CLIP 特征 8×512，LaGoVAD 异常分数 1×8，全部有限且位于 `xpu:0`。分数 0.0027238–0.0030915。
- 单次计时，模型加载 2.968 秒、CLIP 0.708 秒、LaGoVAD 2.076 秒。PyTorch XPU 峰值分配约 723 MiB，峰值保留 746 MiB。
- 没有训练、没有测量新的 AUC。论文表 2 的 UCF-Crime 81.12% 官方 CUDA 复现仍停在本机缺 NVIDIA CUDA 的预检阶段。原 Avenue、ShanghaiTech 实测见 [实验日志](EXPERIMENT_LOG.md)。

### 6. 问题与分析

首次导入旧版 Lightning 时缺少 `pkg_resources`，在独立环境固定 Setuptools 80.9.0 后通过。测试中的模型参数、缓冲区及前向结果均在 XPU，日志无 CPU 自动回退警告。解码、预处理与权重反序列化明确在 CPU。VadCLIP 可选路径和长序列未测。

### 7. 下一步建议

ChatGPT 可审查同样本 CPU／XPU 数值对照的容差和长序列测试方案。可以复用这套独立环境验证多个视频长度的数值与显存。若继续按论文作者 CUDA 环境复现，仍需要 NVIDIA CUDA 主机。

### 8. Git 信息

- 当前分支 `main`，跟踪 `origin/main`。本次开始时基准提交 `49c1ac6`，工作区干净。
- 交接报告与实验记录单独本地提交，最新提交用 `git log -1 --oneline` 查看。没有推送 GitHub。
