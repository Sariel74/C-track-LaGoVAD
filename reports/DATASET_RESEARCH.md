# 第二阶段公开数据来源

| 数据 | 核查情况 | 本轮使用 |
| --- | --- | --- |
| ComplexVAD | MERL 发布 CC BY-SA 4.0，113 段有 JSON 轨迹标注的真实固定街景，另有 104 段原训练视频。测试包 22,077,688,246 字节，实测 HTTP 206。JSON 为原帧、对象类型及轨迹，40 种异常事件的类别列表见论文附录。 | 逐成员下载。依据轨迹对象生成查询，按真实内容和标签定义参与异常的对象。本阶段固定 10 个来源，所用内部拆分独立于作者训练。 [发布包及许可](https://zenodo.org/records/15707073) |
| UR Fall | 大学发布 RGB MP4 与 cam0 姿态状态，CC BY-NC-SA 4.0 非商业学术用途。帧数和索引核对后使用。 | 新下载 05–14，并从中排除帧号不一致的样本。只作室内研究对照。 [数据及许可](https://fenix.ur.edu.pl/mkepski/ds/uf.html) |
| UCF-Crime／UCA | 既有 290 段官方基线。UCA 人工标记事件字幕及时间戳，原视频依旧按 UCF 获取和授权。 | UCF 官方基线冻结。UCA 本轮尚未执行视频与字幕配对实验。 [UCA 项目](https://github.com/jia-wang-11/Surveillance-Video-Understanding-dataSet) |
| Street Scene | 46 训练、35 测试，205 个事件，按帧给出框及轨迹 ID。Zenodo 整包约 49.0 GB，已实测 206。 | 当前优先 ComplexVAD 的对象粒度。 [MERL 发布页](https://www.merl.com/research/downloads/StreetScene) |
| UBnormal | 发布论文明确采用虚拟监控场景生成，有开放集的类别分割。 | 可单列合成开放集对照。 [论文及数据入口](https://github.com/lilygeorgescu/UBnormal) |
| DoTA | 发布方提供已提取帧，约 55 GB 并有 5–10 GB 分包，含时序、空间、类别标注。 | 大包暂缓。 [官方代码和数据](https://github.com/MoonBlvd/Detection-of-Traffic-Anomaly) |
| XD-Violence | 数据混合多种来源，含音视频，带公开视频下载和标注说明。 | 暂无逐段查询试验。 [官方项目](https://roc-ng.github.io/XD-Violence/) |
| Avenue、ShanghaiTech、UCSD | 项目现有 Avenue、ShanghaiTech 与既有基线，主要标注是通用异常。UCSD 来源为步道，不同标注粒度。 | 历史结果原样保留。跨类别查询需额外语义标签，未把全体异常帧复用为任意查询的阳性。 [Avenue 发布方](https://www.cse.cuhk.edu.hk/leojia/projects/detectabnormal/dataset.html) |

ActivityNet Captions、Charades-STA、QVHighlights 与 TACoS 属于一般时序定位。不把其公开成绩混入异常检测指标。本轮优先真实且获许可的对象及行为时序标签。
