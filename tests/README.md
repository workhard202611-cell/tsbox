# 测试地图

[上级目录](../README.md) · [项目首页](../README.md)

从仓库根目录执行测试。推荐在独立环境安装 `python -m pip install -e ".[full,dev]"`。没有安装某些可选包时，对应的检查会跳过或过滤该方法。测试不下载数据或权重，涉及导出时使用临时目录。

```bash
python -m unittest discover -s tests -p "test_structure.py"
python -m unittest discover -s tests -p "test_models.py"
python -m unittest discover -s tests -v
```

第一条检查可维护性。第二条按文件运行专项测试，最后一条运行完整测试。

| 文件或目录 | 用途 |
| --- | --- |
| [`test_structure.py`](test_structure.py) | 检查模型、插件、分类器的唯一文件，验证注册范围、各级 README、相对链接、文件说明与允许提交的类型。 |
| [`test_data.py`](test_data.py) | 检查时间分段、窗口边界、缺口处理、尺度还原和未来信息隔离。 |
| [`test_features.py`](test_features.py) | 检查训练段拟合降维、窗口分解和残差重建。 |
| [`test_models.py`](test_models.py) | 检查神经预测、单变量短序列、反向传播、配置约束和频域注意力。 |
| [`test_blocks.py`](test_blocks.py) | 检查插件形状与梯度、因果掩码和 RevIN 的还原行为。 |
| [`test_graph.py`](test_graph.py) | 检查构图、图预测、图形、光伏输入清理及图配置保存。 |
| [`test_encoders.py`](test_encoders.py) | 检查共享编码器的输出、训练及窗口特征。 |
| [`test_classical.py`](test_classical.py) | 检查统计基线公式、单步与多步回归器和点预测及区间指标。 |
| [`test_timesfm.py`](test_timesfm.py) | 检查本地权重路径、多变量与协变量的形状和分位数导出，推理使用替身。 |
| [`test_experiment.py`](test_experiment.py) | 检查训练、融合权重、独立种子、校准与结果导出。 |
| [`test_end_to_end.py`](test_end_to_end.py) | 在合成序列上训练可用模型，组合 GRU 与各插件并做结果往返检查。 |
| [`test_tuning.py`](test_tuning.py) | 检查参数搜索的边界、返回值和验证集使用。 |
| [`test_explain.py`](test_explain.py) | 检查历史窗口解释、局部线性近似与部分依赖接口。 |
| [`test_shap.py`](test_shap.py) | 使用已知滞后信号检查 SHAP 贡献、量纲、导出重载和极端绘图输入。 |
| [`test_plots.py`](test_plots.py) | 检查独立图函数、MAT 结果读取和绘图边界。 |
| [`test_classification.py`](test_classification.py) | 检查分类输入排列、标签编码、可用分类器的分数和图表。 |
| [`test_continual.py`](test_continual.py) | 检查类别分阶段学习、回放容量和任务准确率矩阵。 |

## 新测试怎么写

给测试文件添加一句模块说明。优先用固定种子的合成输入覆盖正常值、单样本和错误参数，按提交目的增加断言。涉及数据切分时，可只改动后段数据并验证训练结果不受影响。新建文件后在这里增加对应相对链接。

`test_structure.py` 在 Git 工作区同时检查已跟踪和未忽略的新文件，只允许源码、Markdown、项目配置、许可证与 Git 元信息。引入新的代码文件类型时请同步说明原因。测试外的本机数据应放在 `data/`、`weights/` 或 `results/` 中。
