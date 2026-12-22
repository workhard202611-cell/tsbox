# 统计与基线

[模型索引](../README.md) · [注册表](../../catalog.py) · [贡献规则](../../../../CONTRIBUTING.md)

`Model.forecast(y)` 接收目标列历史 `[B,T]`，输出 `[B,H]`。朴素方法直接读取窗口，指数平滑和 ARIMA 需要额外的连续训练段 `train_series`。协变量不参与这些方法。

`T` 为历史长度，`H` 为预测步数。表中使用公开名称，带加号的插件不改变模型定位。

| 公开名称 | 源文件 | 方法与约束 |
| --- | --- | --- |
| `Naive` | [`naive.py`](naive.py) | 在全部预测步重复最后一个观测值，作为持续性基线。 |
| `SeasonalNaive` | [`seasonalnaive.py`](seasonalnaive.py) | 循环使用最近一个完整周期，适合检查日周期等重复信号。`period` 默认为 min(T, 24)，取 1 到 T 的整数。 |
| `Mean` | [`mean.py`](mean.py) | 所有预测步均取当前历史窗口目标列的算术平均值。 |
| `Drift` | [`drift.py`](drift.py) | 用窗口首尾观测估计每步增量，从末值沿直线外推。 |
| `SES` | [`ses.py`](ses.py) | 在连续训练段估计单指数平滑系数，再按窗口更新水平值。需要至少 4 个连续且有限的训练目标值。 |
| `Holt` | [`holt.py`](holt.py) | 在训练段估计二次指数平滑系数，按窗口更新水平和趋势后外推。需要至少 4 个连续且有限的训练目标值。 |
| `ARIMA` | [`arima.py`](arima.py) | 在训练段拟合无趋势的 ARIMA(1,1,0)，根据末两点增量递推多步。需要至少 4 个连续且有限的训练目标值。 |

[`__init__.py`](__init__.py) 标记此目录为 Python 包。 [`_base.py`](_base.py) 抽取末列目标，并校验连续训练段。

在仓库根目录运行 `python -m unittest discover -s tests -p "test_classical.py"`，详见 [测试说明](../../../../tests/README.md)。
