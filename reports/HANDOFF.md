# C-track-LaGoVAD 最新交接

更新于 2026-11-25，Asia/Shanghai。

### 1. 本次任务

对 LaGoVAD 论文表 2 的 UCF-Crime 复现做了开跑预检。Windows 只检测到 Intel Arc 140T，CUDA 可用性为 False。按用户指定的停止条件，正式复现未启动。

### 2. 修改的代码

- `reports/HANDOFF.md` 更新预检、论文对照及续跑信息。
- `reports/EXPERIMENT_LOG.md` 追加此次预检，保留历次实测结果。
- `reports/CHANGELOG.md` 追加此次实验记录变更。

模型、权重、比赛适配代码和既有实验结果均保持原状。独立预检日志 `LaGoVAD_UCF_preflight_20261125.txt` 保存在 Codex 本机输出目录。

### 3. 实验环境

| 项目 | 本机预检实测 | 正式复现目标 |
|---|---|---|
| 系统与 GPU | Windows，Intel Arc 140T（16 GB），显示驱动 32.0.101.7026 | Linux x86-64，支持 CUDA 12.4 的 NVIDIA GPU 和驱动 |
| Python | 3.14.7 | 3.11.9 |
| PyTorch | 2.15.0+cpu | 2.4.0 |
| CUDA | `torch.version.cuda=None`，`torch.cuda.is_available()=False`，设备数为 0 | 12.4，PyTorch 检测到至少一张可用 GPU |
| Transformers | 4.57.6 | 4.56.0 |

Windows CIM 与即插即用设备列表只返回 Intel。这次也未找到 `nvidia-smi`、`nvcc`、NVIDIA 显示驱动服务 `nvlddmkm` 或 `CUDA_PATH`。正式环境尚未创建。目标版本来自上次交付的复现指引，并由固定提交的作者环境文件定义。

### 4. 实验设置

比赛项目内缺少 `reports/NEXT_STEP.md`。预检依据上次审查文件包随附的 `NEXT_STEP.md`。正式参数以下列计划为准。

- 在比赛项目外的 `official_reproduction/` 中检出完整作者仓库，固定提交 `e2b93f859ff3077e8ce35e4ce7abae52dfe6a49b`。在该目录用作者 `environment.yaml` 建环境。
- 使用作者发行的 `ckpts/best.ckpt` 与 `ckpts/config.yaml`。这次只计算比赛项目现存副本的 SHA-256，未加载权重。正式运行时重新记录实际所用文件的哈希。
  - `upstream/ckpts/best.ckpt`：`1b650e0886562fba04280ce2d198b939a6f477693e3ce7d5d6e2bc88b7948708`
  - `upstream/ckpts/config.yaml`：`e2267215dff074e8485b22648939c30acb20b4ceb0c3a81aab1385127f728b39`
- 测试划分以作者 `data/other_datasets/ucf_test_anno.json` 的 290 条记录为准。按标注路径一一核对原始视频与特征并保存正式清单。实际评估视频 0 个，视频 FPS 和分辨率未测。
- 使用 `tools/extract_feat_clip.py` 和 OpenAI CLIP ViT-B/16，每 8 个原始帧取一帧，直接缩放至 224×224，保留作者预处理。协议按帧采样，不对原视频指定统一 FPS。
- 使用 `src/full_length_eval.py`，保留 `class_names=verbalizer(classes)`、512 时间步分块、对 `cls_bin_logits` 施加一次 sigmoid，以及官方特征时间轴上的 AUC/AP。

本次只执行环境和哈希检查。下列为 CUDA 环境就绪后的正式命令，尚未执行。提取器中的输入、输出路径和 GPU 编号按复现指引指向独立目录。

~~~bash
git clone https://github.com/Kamino666/LaGoVAD-PreVAD.git official_reproduction
cd official_reproduction
git checkout --detach e2b93f859ff3077e8ce35e4ce7abae52dfe6a49b
conda env create -f environment.yaml --name lagovad
conda activate lagovad
export PYTHONPATH="$PWD:$PYTHONPATH"
python tools/extract_feat_clip.py
python src/full_length_eval.py --config ckpts/config.yaml --ckpt ckpts/best.ckpt --dataset ucf --data_root "$PWD/data"
~~~

来源见 [作者环境](https://github.com/Kamino666/LaGoVAD-PreVAD/blob/e2b93f859ff3077e8ce35e4ce7abae52dfe6a49b/environment.yaml)、[作者特征提取器](https://github.com/Kamino666/LaGoVAD-PreVAD/blob/e2b93f859ff3077e8ce35e4ce7abae52dfe6a49b/tools/extract_feat_clip.py) 和 [作者评估脚本](https://github.com/Kamino666/LaGoVAD-PreVAD/blob/e2b93f859ff3077e8ce35e4ce7abae52dfe6a49b/src/full_length_eval.py)。

### 5. 实验结果

| 指标 | 论文参考 | 本次实测 | 差距 |
|---|---:|---|---|
| UCF-Crime ROC-AUC | 81.12% | 未运行，暂无数值 | 无法计算 |
| UCF-Crime AP | 表 2 未报告 | 未运行，暂无数值 | 不适用 |

81.12% 是论文 Protocol 1 中 PreVAD 预训练的 LaGoVAD 在 UCF-Crime 上的结果。此次没有估计值，也没有生成评估运行日志、实际测试视频清单或预测结果。早先的 Avenue、ShanghaiTech 实测记录见 [实验日志](EXPERIMENT_LOG.md)。[论文表 2](https://arxiv.org/html/2503.13160v3#S6.T2)

### 6. 问题与分析

本机缺少可用的 NVIDIA CUDA 设备，所以任务停在硬件预检。没有创建独立 checkout、下载数据、运行特征提取或启动评估。未训练，未使用比赛适配推理或切换 CPU/Intel 协议。此次预检无法判断正式复现的数值是否会接近论文。

### 7. 下一步建议

在 Linux x86-64 的 NVIDIA CUDA 主机上，从 `nvidia-smi` 和作者环境中的 `torch.cuda.is_available()` 验证 GPU 后，执行第 4 节。运行前核对 290 条文件与标注，结束后保存环境版本、权重及配置哈希、文件清单、标准输出和 AUC/AP，并用实测 AUC 减去 81.12% 报告百分点差值。ChatGPT 审查重点为测试视频与标注匹配、采样与文中 Protocol 1 的对应关系。

### 8. Git 信息

- 当前分支 `main`，跟踪 `origin/main`。开始时工作区干净，基准提交 `0095960`。
- 本任务仅提交这三份交接文档。最新提交可用 `git log -1 --oneline` 查询。
- 此次文档提交保存在本地。没有推送 GitHub。
