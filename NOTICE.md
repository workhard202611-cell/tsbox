# 代码来源和许可说明

[项目首页](README.md) · [许可证全文索引](licenses/README.md)

TSBox 的项目代码沿用 [MIT 许可证](LICENSE)。下面列出的第三方部分保留其原有署名和条款。代码经过目录拆分、导入路径整理及时间序列接口适配，原作者未对本项目的实验结果作出保证。

| 来源 | 使用位置与改动 | 许可记录 |
| --- | --- | --- |
| Mariam Elnour and co-authors 的时序预测对比库 | 基础预测网络和底层算子按家族重排，适配统一窗口、预测头与参数。原项目的真实数据未随代码发布。 | [原项目许可](licenses/forecast-library.txt) |
| [THUML Time-Series-Library](https://github.com/thuml/Time-Series-Library) | [预测网络](src/tsbox/models/README.md) 与 [共享层](src/tsbox/layers/README.md) 中的相应实现，保留原有论文及作者注释。 | [MIT](licenses/Time-Series-Library.txt) |
| [SIS Lab WPMixer](https://github.com/Secure-and-Intelligent-Systems-Lab/WPMixer) | [WPMixer](src/tsbox/models/linear/wpmixer.py) 与 [小波分解层](src/tsbox/layers/wavelets.py) 适配了窗口参数和包路径。 | [MIT](licenses/WPMixer.txt) |
| [pytorch_wavelets](https://github.com/fbcotter/pytorch_wavelets) | 小波分解层沿用 DWT 滤波与重建代码。本项目使用一维离散小波变换。 | [DWT 许可](licenses/pytorch_wavelets.txt) |
| [mamba-minimal](https://github.com/johnma2006/mamba-minimal) | [MambaSimple](src/tsbox/models/dynamics/mambasimple.py) 参考其选择性扫描实现，接入预测嵌入与多步接口。 | [Apache 2.0](licenses/mamba-minimal.txt) |
| [TSCIL](https://github.com/zqiao11/TSCIL) | [TST](src/tsbox/models/encoders/tst.py) 与 [类别增量实验](src/tsbox/continual.py) 参考相关流程，使用本项目的数据划分、训练和回放逻辑。 | [Apache 2.0 与来源说明](licenses/TSCIL.txt) |

组合网络、统计回归与对比绘图吸收了既有时间序列实验和 MTpredict 流程中的结构设计，使用 Python、PyTorch、scikit-learn 与 Matplotlib 实现。仓库不分发原 MATLAB 工具箱、数据文件、论文、第三方环境或模型参数。算法名称用于定位实现，各实现的选项及简化以对应代码和测试为准。

[TimesFM 适配器](src/tsbox/models/pretrained/timesfm.py) 仅调用另行安装的 [TimesFM 软件](https://github.com/google-research/timesfm)。[TimesFM 3.0 权重](https://huggingface.co/google/timesfm-3.0-pytorch) 采用单独的非商业许可，使用前请核对模型提供方条款。安装选项不会自动下载权重。

新依赖、外部代码和本机使用的数据集各自保留原许可。添加外部实现时，应在此处记录来源、具体使用位置、变更范围和许可文件。
