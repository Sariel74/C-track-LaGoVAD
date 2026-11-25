# 在已租用的 AutoDL RTX 3090 上部署

实际硬件为 3090 24 GB、14 vCPU、90 GB 内存、30 GB 系统盘和免费 50 GB 数据盘。登录 AutoDL 控制台已租实例，复制 SSH 指令。在 Windows PowerShell 或 VS Code Remote-SSH 中连接，远程系统选 Linux。本地 PyCharm 和比赛项目照常使用。密码、私钥和令牌仅留在自己的登录工具中。 [AutoDL SSH](https://www.autodl.com/docs/vscode/)

## 1. 检查基础镜像并获取代码

在远程终端执行。私有比赛仓库使用本人受限凭据登录 GitHub，凭据由 Git 工具管理。若云端没有访问权限，从已同步的本地比赛仓库打包 Git bundle 或通过 SCP 传部署脚本。

~~~bash
nvidia-smi
python -c 'import torch; print(torch.__version__, torch.version.cuda); print(torch.cuda.is_available())'
df -h / /root/autodl-tmp
cd /root/autodl-tmp
git clone https://github.com/Sariel74/C-track-LaGoVAD.git
cd C-track-LaGoVAD
git status --short --branch
git rev-parse HEAD
bash cloud/clone_official.sh
~~~

作者仓库已经存在时先核对 HEAD 为 `e2b93f859ff3077e8ce35e4ce7abae52dfe6a49b` 且跟踪文件干净。脚本默认读取比赛仓库同级的作者克隆。作者仓库若放在其他位置，可设置 `LAGOVAD_OFFICIAL_ROOT` 为绝对路径。

## 2. 安装独立环境

~~~bash
export REPRO_ENV=/root/autodl-tmp/envs/lagovad-cu124
export CONDA_PKGS_DIRS=/root/autodl-tmp/cache/conda
export PIP_CACHE_DIR=/root/autodl-tmp/cache/pip
export HF_HOME=/root/autodl-tmp/cache/huggingface
export CUDA_VISIBLE_DEVICES=0
export PYTHONDONTWRITEBYTECODE=1
bash cloud/install.sh "$REPRO_ENV"
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$REPRO_ENV"
python -m pip check
~~~

新建 tmux 会话后重新激活同一环境。依赖解析、实际驱动和显存均以预检输出为准。

## 3. 通过私有通道准备权重

作者发布的 ZIP 中包含 `best.ckpt` 与 `config.yaml`。还需 OpenAI 原始 CLIP TorchScript `ViT-B-16.pt` 和 HF 转存的 CLIP 模型、分词器文件。现有本地独立复现目录已备齐。可从可信本地副本经私有 SCP 传输。 [作者发布权重](https://drive.google.com/file/d/161T7EkR64Px1cveP7_dG1xupT8IEICbM/view?usp=sharing) · [OpenAI 原始 CLIP](https://github.com/openai/CLIP) · [OpenAI HF CLIP 文件](https://huggingface.co/openai/clip-vit-base-patch16/tree/main)

以下例子在本机 PowerShell 执行。把占位符替换成实例面板给的值，当前目录设为本机独立作者仓库。

~~~powershell
$sshPort = 12345
$server = 'root@YOUR_AUTODL_HOST'
$target = "${server}:/root/autodl-tmp/LaGoVAD-official-reproduction/ckpts"
ssh -p $sshPort $server 'mkdir -p /root/autodl-tmp/LaGoVAD-official-reproduction/ckpts'
scp -P $sshPort -r .\ckpts\best.ckpt .\ckpts\config.yaml .\ckpts\ViT-B-16.pt .\ckpts\clip16 $target
~~~

`cloud/weights.sha256` 给出本地核验过的哈希。同时检查模型加载时的意外参数和 CLIP 文本参数。作者检查点省略的 CLIP 文本参数由原 OpenAI 文本模型提供。

## 4. 最小验证，无需视频

在远程比赛仓库内执行。预检核验作者提交、全部本地模型指纹、框架、FFmpeg、SM 8.6，并做一个小 CUDA 矩阵乘法。`--load-models` 只加载 CLIP 与 LaGoVAD 并检查设备。它不会扫描数据或计算 AUC。

~~~bash
set -o pipefail
mkdir -p /root/autodl-tmp/lagovad-runs
nvidia-smi
python -u cloud/preflight.py --load-models 2>&1 | tee /root/autodl-tmp/lagovad-runs/preflight-3090.log
~~~

首轮到此即可结束。拿到允许使用的 8 段视频后，先用 `python cloud/diagnostic_inputs.py pilot-list` 查固定名单，再运行：

~~~bash
python cloud/diagnostic_inputs.py pilot-stage /root/autodl-tmp/datasets/ucf-pilot --source /root/autodl-tmp/datasets/pilot-mp4
RUN="/root/autodl-tmp/lagovad-runs/pilot-$(date -u +%Y%m%dT%H%M%SZ)"
python -u cloud/diagnostic_run.py pilot /root/autodl-tmp/datasets/ucf-pilot "$RUN" 2>&1 | tee "$RUN.log"
~~~

完整 `cloud/run_ucf.sh` 入口保留，须在预检及预算确认后另行启动。比赛开发集入口在 [比赛基线报告](../../reports/COMPETITION_BASELINE.md)。备份日志与指标可用 `scp -P 端口 -r 用户@主机:远程路径 本地路径`，核对已下载后在 AutoDL 控制台关机并确认状态。额外存储的费用与保留周期以实例面板为准。 [AutoDL 结果下载](https://www.autodl.com/docs/down/) · [数据保留](https://www.autodl.com/docs/instance_data/)
