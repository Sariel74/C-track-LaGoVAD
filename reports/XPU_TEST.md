# LaGoVAD Intel XPU 兼容性验证

日期为 2026-11-25，Asia/Shanghai。

**结论：通过。** Intel Arc 140T 上完成官方 CLIP ViT-B/16 图像特征提取、官方 LaGoVAD 权重的分类分支推理以及异常分数计算。测试用 8 帧做兼容性验证，论文 AUC 不在本次范围。

## 1. 硬件和软件

| 项目 | 实测 |
|---|---|
| Windows | Windows 11 家庭版中文版 25H2，OS Build 26200.9974 |
| 处理器 | Intel Core Ultra 7 255H（Arrow Lake-H） |
| 显卡与 Windows 驱动 | Intel Arc 140T，32.0.101.7026 |
| 原项目 Python / PyTorch | 3.14.7 / 2.15.0+cpu，`torch.version.xpu=None`，`torch.xpu.is_available()=False` |
| 独立 xpu_test | CPython 3.11.18，PyTorch 2.8.0+xpu，TorchVision 0.23.0+xpu，XPU build 20250101 |
| XPU 识别 | `torch.xpu.is_available()=True`，1 台设备，`Intel(R) Arc(TM) 140T GPU (16GB)` |
| XPU 运行时 | Intel oneAPI Unified Runtime over Level-Zero，运行时报告驱动 1.6.34541，设备内存 16797 MB |
| 推理依赖 | Transformers 4.56.0、Tokenizers 0.22.0、Lightning 2.3.3、TorchMetrics 1.4.0.post0、NumPy 1.26.4、SciPy 1.14.0、PyAV 16.1.0、Decord 0.6.0、einops 0.8.0 |

Intel 把 Arrow Lake-H 列入 Windows 11 的 PyTorch 2.8 验证平台。该版本要求显卡驱动 32.0.101.6739 或更新，本机达到要求，因此选用 2.8.0 官方 XPU 轮子。原驱动和比赛项目 Python 环境保留。设备内存数字来自运行时，测试的峰值由 PyTorch XPU 分配器计量。 [Intel PyTorch 2.8 驱动及平台要求](https://www.intel.com/content/www/us/en/developer/articles/tool/pytorch-prerequisites-for-intel-gpu/2-8.html) · [PyTorch XPU 安装指南](https://docs.pytorch.org/docs/stable/notes/get_start_xpu.html)

为避免改变系统设置，CPython 3.11 和虚拟环境都建在 `C:/Users/13288/Documents/Codex/LaGoVAD_XPU_20261125/`。Torch 和 TorchVision 来自 `https://download.pytorch.org/whl/xpu`，模型依赖来自 PyPI。最终 `pip check` 通过。

## 2. CUDA 和精度审查

以项目中经前次源代码审计的作者代码和固定提交 `e2b93f859ff3077e8ce35e4ce7abae52dfe6a49b` 的官方特征提取器为依据。逐个扫描推理源码的 `.cuda()`、`torch.cuda`、CUDA 设备字面量、autocast、GradScaler、FlashAttention 和显式自定义算子调用。

| 位置 | 审查发现及本次处理 |
|---|---|
| `src/end2end_inference.py:18`、`src/full_length_eval.py:26` | 写死 `torch.device('cuda')`。兼容性测试使用独立入口显式传入 `xpu:0`，复用模型与分类分支，两个正式入口原样保留。 |
| `tools/extract_feat_clip.py:22–46` | 写死 `cuda:1`，作者使用 JIT CLIP 和每 8 帧采样。本次独立入口改用 `xpu:0`，调用同一个 `clip.load(..., jit=True)` 和作者 `no_center_crop` 变换，窗口限制为 8 个采样帧。 |
| `src/models/clip/clip.py:90,163` | 省略设备会在缺 CUDA 时选 CPU。JIT 加载器本身可将图中硬编码的 CUDA 设备常量替换为目标设备。本次显式传入 XPU，验证 JIT 模型参数、缓冲区和特征均在 XPU。 |
| `src/models/LaGoVAD/modeling_vadclip.py:30,33,191,193` | 可选 VadCLIP 使用 CUDA 张量类型及显式 `.to('cuda')`。发布配置走 `RoFormer` 和 `co_attn`，这条路径未用到。若以后验证该分支，需从模块或输入张量派生设备并独立验证。 |
| `src/models/LaGoVAD/modeling_clip.py` | 旧包装器向 Transformers 4.56.0 的 CLIPEncoder 传递已移除的 `return_dict`。只在副本删除该关键字，保持包装器输出格式。用本地同型号权重目录的嵌套 CLIP 文本配置正确加载文本权重，检查缺失及形状不匹配。 |
| `environment.yaml`、训练配置、`src/main.py` | 原 Linux 环境含 CUDA、TorchTriton、FlashAttention 依赖，训练配置为 `accelerator: gpu`、`precision: 32`。测试入口不调用训练器。实测路径没有显式 CUDA 专用扩展、AMP 或 GradScaler，未安装 CUDA FlashAttention。 |

作者的 JIT CLIP 输出 FP16，LaGoVAD 输入按评估加载链路转 FP32。没有修改模型层、权重、归一化、位置编码、异常 logits 或 sigmoid。视频解码、图像变换和权重文件反序列化在 CPU 明确执行。模型和输出有设备断言，警告中的 CPU fallback 会使冒烟脚本报错。此次日志没有 CPU fallback 警告。 [作者特征提取器](https://github.com/Kamino666/LaGoVAD-PreVAD/blob/e2b93f859ff3077e8ce35e4ce7abae52dfe6a49b/tools/extract_feat_clip.py) · [作者评估入口](https://github.com/Kamino666/LaGoVAD-PreVAD/blob/e2b93f859ff3077e8ce35e4ce7abae52dfe6a49b/src/full_length_eval.py)

## 3. 文件和权重

独立目录新增 `check_xpu.py` 与 `smoke_xpu.py`。复制 `upstream/src/` 后逐文件核对 49 个原始文件，副本中只有 `src/models/LaGoVAD/modeling_clip.py` 内容改变。其余产物包括 `requirements-frozen.txt`、`xpu_probe.log`、`model_install.log` 和两次推理尝试的日志。主项目只有报告文档更新，原 `upstream/`、原环境和实验结果保留。

| 只读输入 | SHA-256 |
|---|---|
| 官方发布 `best.ckpt` | `1b650e0886562fba04280ce2d198b939a6f477693e3ce7d5d6e2bc88b7948708` |
| 同包 `config.yaml` | `e2267215dff074e8485b22648939c30acb20b4ceb0c3a81aab1385127f728b39` |
| OpenAI CLIP ViT-B/16 TorchScript `ViT-B-16.pt` | `5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f` |
| 本地同型号 Transformers 权重 `clip16/pytorch_model.bin`，用于 LaGoVAD 文本模块 | `ec89c7b09c749a60aae3c9cd910516f24b58214a7df060b48962d14c469cfbf0` |

LaGoVAD checkpoint 加载 88 个键，意外键 0。其 196 个缺失键都属于作者保存时单独排除的 CLIP 文本子模型，由本地预训练 CLIP 权重完整填充。模型参数及缓冲区均在 `xpu:0`。

## 4. 实测结果

使用现有 Avenue 测试视频 `01.avi`，640×360、25 FPS。取原始 0 基帧号 0、8、16、24、32、40、48、56。PyAV 解码后应用作者的归一化和 224×224 直接缩放。固定随机种子 7，使用作者 UCF 分类列表和 `DatasetSpecVerbalizer` 触发 soft-prompt 分类分支。这里使用 UCF 的类别提示检验能否运行，没有使用 UCF 视频或 Avenue 标签。

| 检查项 | 实测 |
|---|---|
| 随机 FP32 256×256 矩阵乘法和 GELU | 输出 256×256，全部有限，`xpu:0`，首次约 349 ms，峰值分配约 1.19 MiB |
| CLIP 输入与特征 | 8×3×224×224 FP32 → 8×512 FP16，全部有限，`xpu:0` |
| LaGoVAD 输出 | `vis_feats` 1×8×512，`class_feats` 14×512，`cls_sim_mat` 1×8×14，`cls_bin_logits` 1×8，全部有限，`xpu:0` |
| 异常分数 | `sigmoid(cls_bin_logits)` 1×8，范围 0.0027238–0.0030915 |
| 单次同步计时 | 两模型加载 2.968 s，CLIP 推理 0.708 s，LaGoVAD 推理 2.076 s |
| 进程 PyTorch XPU 峰值 | 已分配 757,678,080 字节（约 723 MiB），已保留 782,237,696 字节（约 746 MiB） |

计时为一次小样本运行，模型前向计时含首次设备执行，未测试长视频、吞吐或与 CPU 的速度差。显存表格是 PyTorch 分配器观测值，不是 Windows 的整机 GPU 内存监控值。未训练，未下载 UCF-Crime，未计算 AUC。

## 5. 兼容性问题和续跑

- 首次测试在导入 Lightning 2.3.3 时出现 `ModuleNotFoundError: No module named 'pkg_resources'`，原因是初装的 Setuptools 84.2.1 移除了该模块。独立环境固定到 80.9.0 后重试成功。将 python-dateutil 固定到 2.9.0.post0，并用 Windows 提供的 Matplotlib 3.9.1.post1 轮子。
- 这 8 帧没有触发 XPU 不支持的算子。VadCLIP 可选路径、长视频分块和更多输入长度尚未测试。
- 若要把 XPU 用到后续本地实验，可以先用固定样本对照 CPU 与 XPU 的分数差异，再验证几个较长序列的稳定性和显存。保留此次官方 CUDA 论文复现的独立状态。

从独立目录运行以下命令。读取现有数据和权重。

~~~powershell
& .\xpu_test\Scripts\python.exe -u .\check_xpu.py
$project = 'D:\repositories\C_track_LaGoVAD'
$env:HF_HUB_OFFLINE = '1'
$env:HF_HOME = Join-Path $PWD 'hf-cache'
$env:MPLCONFIGDIR = Join-Path $PWD 'matplotlib-cache'
$env:TOKENIZERS_PARALLELISM = 'false'
& .\xpu_test\Scripts\python.exe -u .\smoke_xpu.py `
  --config "$project\upstream\ckpts\config.yaml" `
  --checkpoint "$project\upstream\ckpts\best.ckpt" `
  --clip-text "$project\clip16" --clip-vision .\ViT-B-16.pt `
  --video "$project\data_external\avenue\Avenue Dataset\testing_videos\01.avi"
~~~
