# Matplotlib 绘图接口

[上级目录](../README.md) · [项目首页](../../../README.md)

所有 `plot_*` 函数都返回 Matplotlib 的 `Figure`，调用方决定是否保存、保存位置和分辨率。曲线和对比图可以直接使用内存中的 NumPy 数组。外部观察值与预测值必须按起报时刻和提前步对齐。

| 文件或目录 | 用途 |
| --- | --- |
| [`__init__.py`](__init__.py) | 公开图函数和 `render`。可以根据保存的 Results 重画一组图。 |
| [`common.py`](common.py) | 共享的字体、配色、布局、数字显示和坐标轴样式。 |
| [`curves.py`](curves.py) | 预测轨迹、单起报窗口、提前步误差、区间、未来曲线和训练损失。 |
| [`compare.py`](compare.py) | 指标对照、雷达图、Taylor 图、散点、残差分布和误差热图。 |
| [`analysis.py`](analysis.py) | 训练数据、分解、相关性、参数搜索、重要性、贡献、滞后、敏感性、LIME 和部分依赖。 |
| [`graph.py`](graph.py) | 图邻接矩阵、特征相关热图和特征网络。 |
| [`quantiles.py`](quantiles.py) | 把历史值与未来分位数带绘在同一时间轴上。 |
| [`classification.py`](classification.py) | 分类样本、频谱、混淆矩阵、指标雷达图和增量学习对比。 |
| [`shapley.py`](shapley.py) | 按特征、滞后、局部窗口和依赖关系绘制 SHAP 贡献。 |

## 直接使用

```python
from tsbox import run
from tsbox.plots import plot_forecast

result = run("demo", ["Naive", "Ridge"], seq_len=48, pred_len=6, stride=6)
fig = plot_forecast(result.truth, result.predictions, lead=1, times=result.times, target="Demand")
fig.savefig("forecast.png", dpi=180)
fig.clear()
```

`lead=1` 指第一预测步，`window=0` 指第一个起报窗口。使用一维数据的示例见 [plot_predictions.py](../../../examples/plot_predictions.py)。批量重画见 [实验指南](../../../docs/experiments.md)。

## 40 个图函数

下表列出必传参数。其他参数及默认值在各文件对应函数签名中。`predictions` 为按模型名组织的字典，`prediction` 为单个模型的数组。`table` 应使用相应解释方法或搜索流程返回的表。

| 源文件 | 调用形式 | 图形 |
| --- | --- | --- |
| [curves.py](curves.py) | `plot_forecast(truth, predictions)` | 固定提前步的实际值与预测曲线 |
| [curves.py](curves.py) | `plot_window(truth, predictions)` | 单次起报的多步预测 |
| [curves.py](curves.py) | `plot_horizon(truth, predictions)` | 误差随提前步的变化 |
| [curves.py](curves.py) | `plot_interval(truth, prediction, half_width)` | 逐步预测区间 |
| [curves.py](curves.py) | `plot_future(future)` | 最新窗口之后的预测 |
| [curves.py](curves.py) | `plot_loss(training)` | 训练与验证损失 |
| [compare.py](compare.py) | `plot_metrics(truth, predictions)` | 回归指标对照 |
| [compare.py](compare.py) | `plot_radar(truth, predictions)` | 各预测器的多指标雷达图 |
| [compare.py](compare.py) | `plot_taylor(truth, predictions)` | 标准差、相关系数和中心化均方根误差 |
| [compare.py](compare.py) | `plot_scatter(truth, predictions)` | 预测值与实际值散点 |
| [compare.py](compare.py) | `plot_residuals(truth, predictions)` | 残差分布 |
| [compare.py](compare.py) | `plot_error_map(truth, prediction)` | 窗口与提前步的误差热图 |
| [analysis.py](analysis.py) | `plot_series(train, target)` | 训练段目标序列 |
| [analysis.py](analysis.py) | `plot_training_window(data)` | 训练窗口及随后标签 |
| [analysis.py](analysis.py) | `plot_decomposition(signal)` | 历史分解分量与残差 |
| [analysis.py](analysis.py) | `plot_search(table)` | 搜索过程中验证误差的变化 |
| [analysis.py](analysis.py) | `plot_correlation(train)` | 特征相关关系 |
| [analysis.py](analysis.py) | `plot_importance(table, name, data)` | 输入变量重要性 |
| [analysis.py](analysis.py) | `plot_contributions(table, name)` | 按变量汇总预测贡献 |
| [analysis.py](analysis.py) | `plot_lags(table, name)` | 按历史滞后汇总贡献 |
| [analysis.py](analysis.py) | `plot_sensitivity(table, name)` | 输入扰动敏感性 |
| [analysis.py](analysis.py) | `plot_lime(table, name)` | 局部线性解释 |
| [analysis.py](analysis.py) | `plot_pdp(table, name)` | 部分依赖曲线 |
| [graph.py](graph.py) | `plot_adjacency(adjacency, features)` | 特征图邻接矩阵 |
| [graph.py](graph.py) | `plot_relation_heatmap(relation, features)` | 有符号关系强度 |
| [graph.py](graph.py) | `plot_feature_network(adjacency, features)` | 节点和连接组成的特征图 |
| [quantiles.py](quantiles.py) | `plot_quantiles(history, quantiles)` | 未来分位数带 |
| [classification.py](classification.py) | `plot_confusion(truth, prediction, classes)` | 类别混淆矩阵 |
| [classification.py](classification.py) | `plot_accuracy_matrix(matrix)` | 每个增量阶段与各历史任务的准确率 |
| [classification.py](classification.py) | `plot_samples(data)` | 典型分类样本 |
| [classification.py](classification.py) | `plot_spectrum(data)` | 分通道信号频谱 |
| [classification.py](classification.py) | `plot_classification_radar(scores)` | 分类器多指标对比 |
| [classification.py](classification.py) | `plot_incremental_comparison(stages)` | 增量策略随任务变化的表现 |
| [shapley.py](shapley.py) | `plot_shap_features(table)` | SHAP 特征贡献 |
| [shapley.py](shapley.py) | `plot_shap_lags(table)` | SHAP 滞后贡献 |
| [shapley.py](shapley.py) | `plot_shap_heatmap(table)` | 特征与滞后的贡献矩阵 |
| [shapley.py](shapley.py) | `plot_shap_local(table)` | 指定窗口的贡献 |
| [shapley.py](shapley.py) | `plot_shap_beeswarm(table)` | 贡献分布蜂群图 |
| [shapley.py](shapley.py) | `plot_shap_dependence(table)` | 特征值与贡献的依赖关系 |
| [shapley.py](shapley.py) | `plot_shap_summary(table)` | 多特征贡献概览 |
