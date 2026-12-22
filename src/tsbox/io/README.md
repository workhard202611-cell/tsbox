# 本地文件接口

[上级目录](../README.md) · [项目首页](../../../README.md)

只读取用户指定的本地输入。训练集划分与标准化归 [data.py](../data.py) 和 [classification_data.py](../classification_data.py) 管理，预测结果的持久化由 [Results](../results.py) 管理。

| 文件或目录 | 用途 |
| --- | --- |
| [`__init__.py`](__init__.py) | 标记本地文件接口包。 |
| [`paths.py`](paths.py) | `data_root()` 每次调用时读取 `TSBOX_DATA_DIR`，未设置则使用当前工作目录下的 `data/`。 |
| [`results.py`](results.py) | `read_mtpredict` 从 MAT 文件读取对齐的实际值和预测值，`compare` 给一维数组评分并导出对比图。 |

`read_mtpredict({"A": "a.mat", "B": "b.mat"}, column=1)` 读取 `data_Oriny_prey` 下的 `test_y` 和 `y_test_predict`。列号从 1 开始，默认 -1 取最后一列。不同文件的实际值必须按相同顺序排列。`compare(truth, predictions, "results/comparison")` 要求输出目录不存在或为空。
