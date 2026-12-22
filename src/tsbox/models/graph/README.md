# 特征图预测

[模型索引](../README.md) · [注册表](../../catalog.py) · [贡献规则](../../../../CONTRIBUTING.md)

每一列特征是一个节点，时间步沿另一维处理。`make_model(..., graph={"threshold": 0.35, "top_k": 3})` 用训练行构造相关图，未传训练行时默认完全图。`run` 通过 `params={"GCN-TCN": {"top_k": 3}}` 传参。对称化后单个节点可有超过 3 个邻居。构图和归一化见 [graph.py](../../layers/graph.py)。

`Model(adjacency, width, horizon, dropout, **options)` 可设置 `gcn_hidden`、`use_raw_skip` 和 `graph_gate_init`。 推荐经 [make_model](../../neural.py) 构造，默认输出 `[B,H]`。

`T` 为历史长度，`H` 为预测步数。表中使用公开名称，带加号的插件不改变模型定位。

| 公开名称 | 源文件 | 方法与约束 |
| --- | --- | --- |
| `GCN-TCN` | [`gcn_tcn.py`](gcn_tcn.py) | 用图卷积和节点注意力编码每个时刻，再接三级膨胀因果卷积。 |
| `GCN-LSTM` | [`gcn_lstm.py`](gcn_lstm.py) | 用门控图表示和可选原始特征驱动两层 LSTM，读取末时间步。 |

[`__init__.py`](__init__.py) 标记此目录为 Python 包。

在仓库根目录运行 `python -m unittest discover -s tests -p "test_graph.py"`，详见 [测试说明](../../../../tests/README.md)。
