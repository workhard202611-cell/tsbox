# 仓库协作规则

适用于整个 TSBox 仓库。先确认任务要改的行为、输入输出以及可验证的成功条件。变更只覆盖相关文件，保留已有的公开名称和默认行为。含义不清且会改变实验结论的选择需要先确认。

## 从哪一处下手

| 任务 | 首先阅读 | 最小验证 |
| --- | --- | --- |
| 改预测器 | [模型索引](src/tsbox/models/README.md)、[catalog.py](src/tsbox/catalog.py) 和该模型文件 | 神经网络运行 `test_models.py`，统计或回归运行 `test_classical.py`，融合运行 `test_experiment.py`。 |
| 改输入插件 | [blocks](src/tsbox/blocks/README.md) 和对应类 | `test_blocks.py`，再用一个现有网络检查组合。 |
| 改共享层或编码器 | [layers](src/tsbox/layers/README.md) 与 [encoders](src/tsbox/models/encoders/README.md) | `test_models.py`、`test_encoders.py` 和 `test_classification.py`。 |
| 改数据与特征 | [数据规则](docs/data.md)、[data.py](src/tsbox/data.py) | `test_data.py`、`test_features.py`，构图再运行 `test_graph.py`。 |
| 改评估、导出或图 | [results.py](src/tsbox/results.py) 和 [plots](src/tsbox/plots/README.md) | `test_end_to_end.py`、`test_plots.py`，检查结果能否重新加载。 |
| 添加或改名文件 | 当前目录的 README 及上级索引 | `test_structure.py`，确认文件、名称和相对链接均可解析。 |

## 实现约定

1. 从 `model_path(spec)`、`block_path(name)`、`classifier_path(name)` 解析注册名。一个公开模型一个文件，文件名为小写，连字符改下划线。新模型中的专属配置和计算放在同一文件。共享运算有实际的第二个使用者时再提取。
2. 预测窗口是 `[B,T,C]`，目标为最后一列，返回 `[B,H]`。分类网络返回 `[B,K]` logits，输入插件保持原形状、设备和浮点类型。单样本或单步预测都必须保留批次和预测维。
3. 划分按时间顺序。标准化、特征选择、图结构、周期估计只看训练数据。验证段用于选参、早停、融合与校准。测试标签只用于最终评估。先切窗，再在每个历史窗口内做分解。
4. 仅在使用可选功能时导入重型依赖。禁止导入时读取用户文件、联网下载、启动训练或改全局设备。图形使用 Python 与 Matplotlib，沿用 [common.py](src/tsbox/plots/common.py) 的配色和坐标样式，返回 Figure，图内只保留数据相关标注。
5. 新文件写首段用途说明和同目录 README 索引。新增目录附 README（GitHub 管理目录沿用 [GUIDE.md](.github/GUIDE.md)），写明职责、每个文件、主要接口、限制和测试。若影响公开配置数量，同步更新首页和分类索引。引入外部实现前先确认来源和许可，更新 [NOTICE.md](NOTICE.md)。
6. 仅使用合成数据或临时目录做测试。不要提交实际数据、权重、图、论文、个人目录、密钥、环境文件或运行结果。不要用批量自动格式化覆盖任务外文件。

## 结束前

先复现问题，再实现并运行相应小测试。在仓库根目录可用以下命令，替换第一个命令中的文件名即可定向验证。

```bash
python -m unittest discover -s tests -p "test_structure.py"
python -m unittest discover -s tests
python -m ruff check .
python -m ruff format --check .
git diff --check
git status --short
```

交付时说明改动路径、执行的命令、通过和跳过情况，以及尚未验证的环境或数据。分支和 Pull Request 方式见 [CONTRIBUTING.md](CONTRIBUTING.md)。
