# 从预制模块库迁移

[使用指南](README.md) · [模型文件索引](../src/tsbox/models/README.md) · [新目录地图](../src/tsbox/README.md)

项目保留 `tsbox` 公开导入名、模型名称和 `+` 插件语法。推荐在新的虚拟环境中从仓库根目录执行 `python -m pip install -e .`，再从仓库外运行 `python -c "import tsbox; print(tsbox.__file__)"`，确认指向当前克隆的 `src/tsbox`。

| 旧入口或习惯 | 新位置 | 修改方式 |
| --- | --- | --- |
| 在 `run.py` 或启动脚本中改参数 | [forecast.py](../examples/forecast.py) · [experiment.py](../src/tsbox/experiment.py) | 从 `tsbox` 导入 `run`，用关键字参数指定实验。 |
| 多种模型集中在组合网络文件 | [hybrid](../src/tsbox/models/hybrid/README.md) | 单独调整目标文件的层顺序与读出，不依赖名称字符串拼网络。 |
| 直接从 `tsbox.models.GRU` 导入 | [gru.py](../src/tsbox/models/sequence/gru.py) | 通常改用 `make_model("GRU", ...)`，需要源码位置用 `model_path("GRU")`。 |
| 图预测与构图逻辑混用 | [图预测](../src/tsbox/models/graph/README.md) · [graph.py](../src/tsbox/layers/graph.py) | 预测器在各自目录，`build_feature_graph` 仍从顶层导入。 |
| 从多个注意力大文件找具体类 | [blocks](../src/tsbox/blocks/README.md) | 使用 `make_block` 或 `block_path`，一个插件一个文件。 |
| `classify.py`、增量学习脚本 | [classification.py](../examples/classification.py) | 使用 `prepare_classification`、`classify` 和 `incremental`。 |
| `plot_results.py` 读取 MAT 结果 | [io/results.py](../src/tsbox/io/results.py) | 显式传入文件给 `read_mtpredict`，用 `compare` 出图，不再扫描原资料目录。 |
| 依赖本机原始资料目录 | [数据与切分](data.md) | 显式传入路径或配置 `TSBOX_DATA_DIR`、`TSBOX_TIMESFM_DIR`。 |
| `requirements-full.txt` | [pyproject.toml](../pyproject.toml) | 用 `python -m pip install -e ".[full]"` 安装全部可选运行依赖。 |

本仓库只维护源码、文档和测试。旧脚本、训练结果与真实数据仍由本机管理。曾按私有模块路径序列化的完整 Python 对象可能无法直接加载，迁移前保留原环境和原文件。
