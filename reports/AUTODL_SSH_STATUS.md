# AutoDL SSH 连接排查

2026-11-25（北京时间）。

- 本机终端单次直连通过 TCP、SSH 握手和已知主机密钥校验。非交互测试没有可用凭据。用户随后确认已在本机终端完成密码登录。
- VS Code Remote-SSH 的历史连接已建立隧道。约 244 MB 的 VS Code Server 下载到约 10% 后连接重置。另一次终端登录使用现有 SSH 配置并绕过了这个安装环节。
- 用户已通过普通交互会话完成只读检查，基础镜像实测见下节。
- 现有云端部署脚本继续使用官方固定提交和已校验的本地权重。小规模预检的试验包装已加逐块保存异常分数、视频标识、特征偏移、耗时和显存。作者源码、模型与指标未修改，记录逻辑通过模拟测试。
- 接手时先读取远端硬件、环境与现有目录。之后需验证独立环境、模型加载和少量视频。完整数据集和长时实验尚未启动。

## 已验证的远端环境

2026-11-25（北京时间）用户从已认证 SSH 会话返回实测：NVIDIA GeForce RTX 3090，24,576 MiB 显存，截屏时使用 1 MiB。驱动为 595.91.07，nvidia-smi 标注驱动支持 CUDA 13.2。基础镜像 Python 3.12.3、torch 2.5.1+cu124，torch.version.cuda=12.4，torch.cuda.is_available()=True。nproc 为 14，系统盘与数据盘分别约 30 GiB、50 GiB 可用。free -h 显示总量 755 GiB，不能据此确认容器可用配额，实例约定为 90 GB。数据盘列出的可见目录为空。

当前可用终端直连。独立环境安装、权重加载和网速尚未验证。素材集没有下载。

## JupyterLab 私有传输与 CUDA 预检

- SCP 的两次诊断分别覆盖默认 SFTP 和传统 SCP。两者均通过握手并出现密码提示，随后连接关闭。日志没有认证成功的记录。已停止重试，未更改 SSH 认证、主机密钥或本机网络设置。
- 通过运行中实例的 JupyterLab 上传本地部署包到 `/root/autodl-tmp`，实际文件 1,185,424,896 字节。整包 SHA-256 为 `59661429de2d8ef59cd27a7685178c7618d423e4c4f6cb41326cabbb3e4208c6`。作者 `best.ckpt`、`config.yaml`、OpenAI CLIP ViT-B/16 JIT 与 Hugging Face CLIP 文本所需文件，共 11 个文件，逐个通过本地权重清单的 SHA-256 校验。两个项目在云端分别克隆，比赛仓库 HEAD 为 `8273cec`，作者 HEAD 为 `e2b93f8`。 [AutoDL 上传说明](https://api.autodl.com/docs/scp/)
- 云端基础镜像 Python 3.12.3、torch 2.5.1+cu124 在 RTX 3090 (SM 8.6, 驱动 595.91.07) 的 `cuda:0` 实际通过 8×8 矩阵乘法。Cgroup 内存限制 `96636764160` 字节（90 GiB），Conda 24.4.0。PyTorch cu124 索引 HTTP 200。已确认数据盘 50 G。
- 首次安装在继承镜像的多个软件源中读取元数据，约 5 分钟没有进入解析或创建环境。保留原日志，仅结束该安装进程。恢复时用 `conda create -y --override-channels -c conda-forge -c pytorch --prefix /root/autodl-tmp/envs/lagovad-cu124 python=3.11.9 pip pytorch::ffmpeg=4.3=hf484d3e_0`，随后继续同一版本的安装脚本。无视频模型预检安排在依赖安装结束后。基础镜像与原作者代码无变更。
- 安装已创建独立 Python 3.11.9 和 PyTorch 渠道的 FFmpeg 4.3（`hf484d3e_0`）。pip 在 664.8 MB 的 `nvidia-cudnn-cu12==9.1.0.70` 缓慢下载。实测首选 CDN 的 Torch wheel 范围试读约 40,000 B/s，10 秒内传了 399,989 字节。备用 PyTorch CDN 对 Torch 和 cuDNN 各 8 MiB 的试读返回 206，速度分别为 1,010,012 和 1,307,498 B/s。这些只反映小样本吞吐。为避免无效计费时间，结束本次安装进程并核实已退出。模型未在独立环境加载。
- FFmpeg 启动报缺少 `libopenh264.so.5`。Conda Forge 选中的 `openh264=2.1.1=h780b84a_0` 只提供 `.so.6`。向独立前缀安装作者的 `openh264=2.1.1=h4ff587b_0` 后，`ffmpeg -version` 与 `ffprobe -version` 均显示 4.3。使用 `-nostdin` 的合成 MPEG-4 样本实测 48 帧、320×180、24 FPS，OpenH264 编码仍报 `Incorrect library version loaded`。作者流程后续仍需验证 Decord 对实际输入的解码。 [作者环境](https://github.com/Kamino666/LaGoVAD-PreVAD/blob/e2b93f859ff3077e8ce35e4ce7abae52dfe6a49b/environment.yaml) · [Anaconda 固定构建](https://anaconda.org/main/openh264/files)
- 从 AutoDL 对 UCF 官方 ZIP 执行 `curl --range -65536 --max-filesize 65536 --max-time 15`，返回 206 与 `Content-Range: bytes 102957306841-102957372376/102957372377`，实际 65,536 字节并丢弃响应体。仅读取尾部索引，未保存或下载 UCF 视频。官方发布页的云处理使用条件仍未确认。 [UCF 官方发布页](https://www.crcv.ucf.edu/research/real-world-anomaly-detection-in-surveillance-videos/)
- 云端日志保存在数据盘的 `preflight-3090.log`、`preflight-3090-resume.log` 和 `preflight-3090-ffmpeg.log`。最后核对数据盘可用约 47 G，实例仍运行。下次从现有独立前缀补齐 CUDA wheels，避免重复上传源码和权重。

FFmpeg 库修复和合成样本检测的关键命令如下。`/root/autodl-tmp/envs/lagovad-cu124` 继续作为独立前缀。

~~~bash
export CONDA_PKGS_DIRS=/root/autodl-tmp/cache/conda
prefix=/root/autodl-tmp/envs/lagovad-cu124
conda install -y --prefix "$prefix" 'https://repo.anaconda.com/pkgs/main/linux-64/openh264-2.1.1-h4ff587b_0.conda'
scratch=$(mktemp -d /root/autodl-tmp/lagovad-codec-smoke.XXXXXX)
"$prefix/bin/ffmpeg" -nostdin -hide_banner -loglevel error -filter_threads 1 \
  -f lavfi -i color=gray:s=320x180:r=24 -frames:v 48 -threads 1 -c:v mpeg4 -n "$scratch/synthetic.mp4"
"$prefix/bin/ffprobe" -v error -select_streams v:0 -count_frames \
  -show_entries stream=codec_name,width,height,avg_frame_rate,nb_read_frames -of default=nw=1 "$scratch/synthetic.mp4"
~~~
