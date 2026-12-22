# 分类器

[上级目录](../README.md) · [项目首页](../../../README.md)

[classify](../classification.py) 接收划分好的完整序列，预测每条序列的类别。这里的 `Stats-RF` 等输出类别，预测连续数值请使用 [窗口回归](../models/window/README.md)。

独立分类器实现 `features(x, sample_rate)` 和 `build(seed)`。前者将 `[N,T,C]` 的 CPU 张量转换为估计器输入，后者返回可拟合的分类器。MiniRocket 与 MultiRocketHydra 在进入模型之前按训练段标准化。

| 文件或目录 | 用途 |
| --- | --- |
| [`__init__.py`](__init__.py) | 定义分类器公开名、别名和 `classifier_path`，用 `encoder` 加载共享神经网络。 |
| [`dummy.py`](dummy.py) | `Dummy` 依据训练类先验选择类别，作为对照。 |
| [`stats_rf.py`](stats_rf.py) | `Stats-RF` 对统计量和频域特征拟合随机森林。 |
| [`vibration_rf.py`](vibration_rf.py) | `Vibration-RF` 用振动时频特征训练随机森林，`sample_rate` 应设为真实采样率。 |
| [`stats_xgb.py`](stats_xgb.py) | `Stats-XGB` 对窗口统计特征训练 XGBoost，需要 `.[trees]`。 |
| [`stats_lgbm.py`](stats_lgbm.py) | `Stats-LGBM` 对窗口统计特征训练 LightGBM，需要 `.[trees]`。 |
| [`flat_xgb.py`](flat_xgb.py) | `Flat-XGB` 按通道展平原始序列，交给 XGBoost，需要 `.[trees]`。 |
| [`flat_lgbm.py`](flat_lgbm.py) | `Flat-LGBM` 按通道展平原始序列，交给 LightGBM，需要 `.[trees]`。 |
| [`minirocket.py`](minirocket.py) | `MiniRocket` 用 336 个卷积核提取判别特征，需要 `.[rocket]`。 |
| [`multirockethydra.py`](multirockethydra.py) | `MultiRocketHydra` 结合两种随机卷积特征分类，需要 `.[rocket]`。 |

## 共享骨干

[另外 7 个编码器](../models/encoders/README.md) 是 CNN1D、CNN1D-LSTM、ResNet1D、TransformerEncoder、TST、UNet1D 和 InceptionTime。它们在分类时输出 `[N,类别数]` 的 logits。增量学习也使用同一份实现，不需要维护平行副本。

数据约定见 [分类数据](../../../docs/data.md)，完整例子见 [classification.py](../../../examples/classification.py)，验证入口见 [test_classification.py](../../../tests/test_classification.py)。
