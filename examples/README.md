# 可编辑的 Python 示例

[项目首页](../README.md) · [数据规则](../docs/data.md) · [API 导航](../src/tsbox/README.md)

从仓库根目录安装 `python -m pip install -e .`，然后按需执行下表的文件。每个例子只使用合成输入和基础依赖，建议直接改函数参数。

| 文件 | 运行命令 | 预期结果 |
| --- | --- | --- |
| [`forecast.py`](forecast.py) | `python examples/forecast.py` | 对比 4 个配置，在 `results/` 下生成独立的指标、预测值和图表目录。 |
| [`blocks.py`](blocks.py) | `python examples/blocks.py` | 定位模型文件，验证预测为 `[4,6]`、插件输出为 `[4,48,8]`，并检查反向传播。 |
| [`validation.py`](validation.py) | `python examples/validation.py` | 在验证集选取 Ridge 正则系数，再输出测试误差。 |
| [`classification.py`](classification.py) | `python examples/classification.py` | 输出 3 个分类器的分数和 2 个策略的分阶段结果。 |
| [`plot_predictions.py`](plot_predictions.py) | `python examples/plot_predictions.py` | 对比上一小时和前一天同时刻两条基线，画出预测曲线与散点图，重复运行会更新 `results/plots/` 中的两张 PNG。 |

换用自己的数据时，从 `forecast.py` 的 `data`、`target`、`time` 和 `features` 开始。文件路径相对于运行命令时的当前目录。CPU 示例仅用很少的训练轮次，分数用于核对流程。
