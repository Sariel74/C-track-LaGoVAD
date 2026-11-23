# LaGoVAD 电信杯 C 题修改版

本次从 Kamino666/LaGoVAD-PreVAD 的官方代码和预训练检查点出发。检测仍用官方 RoFormer 时序编码器、跨模态注意力和检测头。此次修改包括异常与正常描述的对照、双描述、调节官方检测头在纯视觉与文本融合两路之间的权重，以及一个学习两路分数的轻量校准层。各轮只启用对应的修改。

官方代码版本 e2b93f859ff3077e8ce35e4ce7abae52dfe6a49b，Apache-2.0。原始代码位于 upstream/ 内，外层脚本用于比赛数据、推理和评估。官方权重仍从作者链接下载。

## 直接推理

1. 解压本包，在 PyCharm 中打开包含 infer.py 的目录，建议 Python 3.11。
2. 运行 `python -m pip install -r requirements.txt`。
3. 下载 [官方权重](https://drive.google.com/file/d/161T7EkR64Px1cveP7_dG1xupT8IEICbM/view?usp=sharing)，将 `best.ckpt` 和 `config.yaml` 解压到 `upstream/ckpts/`。
4. 从 [CLIP ViT-B/16](https://huggingface.co/openai/clip-vit-base-patch16/tree/main) 下载 `pytorch_model.bin`、`*.json` 与 `merges.txt` 到 `clip16/`。这是官方配置指定的编码器。

用之前的 C_track_test.zip 解压得到 C_track_test 目录，直接和本地官方基线对照：

```powershell
python infer.py --source upstream --clip clip16 --results results/results.json --cache .cache_lagovad --data C_track_test --round 0 --out official.txt
python infer.py --source upstream --clip clip16 --results results/results.json --cache .cache_lagovad --data C_track_test --out selected.txt
```

不写 `--round` 时加载开发集选出的版本。两条命令共享视频特征缓存。程序默认使用 CPU。实验机器使用 BF16 自动混合精度，想按同一路径复跑时加 `--fast-cpu`。边界接近阈值时，浮点精度或设备差异可能影响极少量区间。

单视频自定义查询：

```powershell
python infer.py --source upstream --clip clip16 --results results/results.json --cache .cache_lagovad --video demo.mp4 --query "有人摔倒" --model-query "a person falling down" --out demo.txt
```

模拟包内的中文查询已有翻译。其他中文查询可通过 `--model-query` 或 `--query-map` 提供完整英文描述。只有预置类别会自动使用第二条英文描述，其他查询可通过单视频参数 `--alternate` 显式提供。输出四列保留原查找文本，起止帧为零基闭区间。

## 复跑所有轮次

将原来的数据 ZIP 分别解压到 dataset/train、dataset/test、dataset/test_key。每个目录内直接包含包内的 queries.txt 或 groundtruth.txt 和原视频目录（如适用）。

```powershell
python lago.py --root dataset --source upstream --clip clip16 --cache .cache_lagovad --out local_scores --fast-cpu
python benchmark.py --root dataset --raw local_scores --out local_results
```

本地实验用官方检查点和原始未归一化的 CLIP 图像特征，但为统一 CPU 对照，所有方案输入为 2 帧/秒、128 像素，以插值适配位置编码。第 0 轮以官方文本查询分支的异常分为基线，仅在 40 段开发集上选择区间阈值。超过 1536 个采样点时，用带 96 点上下文重叠的分块并拼回原帧号。这个结果不可直接与论文榜单对比。

对不使用训练权重的轮次，40 段分数来自用开发集选择解码参数的同一批预测。只有轻量校准层的输入分数是来源分组四折的折外预测。所有 75 段的推理和评分都使用从 40 段开发集选出的参数；官方模型此前可能在其预训练阶段接触相关公开素材。最终评价以新数据和赛题正式指标为准。
