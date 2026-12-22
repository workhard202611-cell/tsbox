# 从实验设计到结果复核

[使用指南](README.md) · [模型索引](../src/tsbox/models/README.md) · [评估实现](../src/tsbox/metrics.py)

## 固定对照条件

先在同一数据段比较 `Naive`、`SeasonalNaive` 和 `Ridge`，再固定窗口、划分、随机种子、损失与轮次，逐项引入模型或插件。`GRU`、`GRU+SE`、`GRU+RevIN`、`GRU+RevIN+SE` 可以区分通道门控与窗口归一化的作用。组合顺序见 [插件表](../src/tsbox/blocks/README.md)。

```python
from tsbox import run

result = run(
    "demo", ["Naive", "GRU", "GRU+SE", "GRU+RevIN", "GRU+RevIN+SE"],
    seq_len=48, pred_len=6, stride=6, epochs=2, seed=2026,
)
if result.failures:
    raise RuntimeError(result.failures)
print(result.scores)
print(result.by_step.query("lead == 6"))
folder = result.save(plots="basic", lead=1, window=0)
```

`run` 可以比较多个配置。单配置失败直接抛出异常，多配置时已捕获的失败会记录在 `failures` 中，全部失败时抛出异常。请核对成功列表与预期是否一致。`models="all"` 尝试常规配置，包括需要可选依赖的模型。

## 手工训练与调参

```python
from tsbox import fit_model, point_metrics, predict, prepare, tune

data = prepare("demo", seq_len=48, pred_len=6, stride=6)
best, trials = tune("Ridge", data, {"alpha": (0.05, 8.0)}, population=4, rounds=2)
model, history = fit_model("Ridge", data, params=best)
observed = data.observed(data.test)
forecast = data.restore(predict(model, data.test.x))
print(best, point_metrics(observed, forecast))
```

[搜索实现](../src/tsbox/tuning.py) 使用验证 MAE，方法有 PSO、GWO、SCA、RIME、SA、Bayes、SSA、HOA、POA、NGO、IVY、BKA。调神经网络时可搜索 `lr`、`dropout` 和 `width`，将选出的参数以 `fit_model("GRU", data, **best)` 传入。宽度边界为不小于 8 的 4 的倍数。重复调参不应读取测试标签。

不同训练入口的参数层级如下。

| 入口 | 数据和参数 |
| --- | --- |
| `make_model("GRU", seq_len=48, pred_len=6, channels=3)` | 只创建 PyTorch 网络，权重未训练。 |
| `fit_model("Ridge", data, params={"alpha": 0.2})` | 传入 `prepare` 的返回值。输出拟合后的模型及训练记录。 |
| `run("demo", ["Ridge"], params={"Ridge": {"alpha": 0.2}})` | 参数按规范配置名分组，输出 `Results`。 |
| `run("demo", ["GCN-TCN"], params={"GCN-TCN": {"top_k": 2}})` | 图模型可调整构图参数、原始输入旁路和图门控。 |

## 特征、分解与解释

- `reduction="PCA", components=2` 从训练段学习协变量变换。另有 KPCA、RF 与 RFE，目标列历史保留。
- `decomposition="SSA", modes=3` 在每个历史窗口内部处理目标列，添加三个分量和残差。可选 SSA、SGMD、FMD、ITD、LMD、EMD、EEMD、CEEMDAN、VMD、Wavelet、FFT。实现和工程简化见 [decomposition.py](../src/tsbox/decomposition.py)，正式比较前请核对所需算法定义。
- `explain=8, lead=1` 对选取的历史窗口做扰动分析。`shap=8, shap_nsamples=100` 需要 `.[shap]`，仅对独立神经预测器计算。解释数值反映模型对输入变化的响应，不能单独证明因果关系。
- `loss` 支持 `mse`、`mae`、`huber` 和 `quantile`。选择分位数损失时用 `quantile` 指定目标分位数。默认 `level=0.9` 的区间使用每个提前步的验证绝对残差分位数校准，实际覆盖率要在保留测试段另行检查。

## 读取输出与重画

| 属性或文件 | 解释 |
| --- | --- |
| `scores`、`metrics.csv` | 在所有窗口与提前步上汇总的 MAE、RMSE、R²、偏差等。若窗口重叠，同一时刻可能以不同提前步出现多次。 |
| `by_step`、`by_step.csv` | 按提前步单独评价，`lead=1` 为下一步。 |
| `truth`、`predictions`、`predictions.csv` | 每个起报窗口的实际值与各模型预测，按 `origin`、`lead`、`time` 对齐。 |
| `future`、`future.csv` | 最新可用历史后的预测。这里没有真实未来标签，不能拿来计算历史测试误差。 |
| `intervals`、`interval_metrics.csv` | 经验覆盖率、归一化宽度和区间分数。`interval_widths.csv` 保存每个提前步的半宽。 |
| `training.csv`、`settings.json` | 各轮损失与实验设置。设置可能包含本机路径，保留在本机。 |
| `failed_models.csv` | 部分模型失败时记录原因。 |
| `future_quantiles.csv` | TimesFM 最新窗口的分位数预测，与基于验证残差的区间分开保存。 |

```python
from tsbox import Results
from tsbox.plots import render

saved = Results.load(folder)
files = render(saved, folder / "redraw", models=["Naive", "GRU"], lead=2)
print(files)
```

这里的 `folder` 来自第一个示例的 `result.save`。`plots="none"` 仅导出表与设置，`"basic"` 输出常用图，`"full"` 增加诊断图。`save` 拒绝覆盖非空目录。`render` 只需已有结果，若超过 6 个模型，部分对比图按测试 MAE 展示前 6 个，完整分数仍在表里。不要据此反复选择参数。

分类与增量学习见 [分类示例](../examples/classification.py)。分类准确率用 0 至 1 的比例，增量任务矩阵为百分数，未经历的任务显示为空。
