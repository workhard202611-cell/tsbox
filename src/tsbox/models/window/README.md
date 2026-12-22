# 窗口特征回归

[模型索引](../README.md) · [注册表](../../catalog.py) · [贡献规则](../../../../CONTRIBUTING.md)

`build(seed, **params)` 返回回归器与窗口变换函数。只在训练窗口拟合特征，预测时复用。原始统计量的定义见 [window.py](../../window.py)。同名分类方法在 [classifiers](../../classifiers/README.md) 中另有预测类别的实现。

`T` 为历史长度，`H` 为预测步数。表中使用公开名称，带加号的插件不改变模型定位。

| 公开名称 | 源文件 | 方法与约束 |
| --- | --- | --- |
| `Stats-Ridge` | [`stats_ridge.py`](stats_ridge.py) | 对每通道 19 个窗口特征按训练集标准化，拟合岭回归。 |
| `Stats-RF` | [`stats_rf.py`](stats_rf.py) | 对每通道 19 个统计与频域特征拟合多输出随机森林。 |
| `Stats-XGB` | [`stats_xgb.py`](stats_xgb.py) | 将每通道的 19 个特征拼接为一行，用 XGBoost 回归。安装 `.[trees]`。 |
| `Stats-LGBM` | [`stats_lgbm.py`](stats_lgbm.py) | 将每通道的 19 个特征拼接为一行，每个预测步拟合 LightGBM。安装 `.[trees]`。 |
| `MiniRocket` | [`minirocket.py`](minirocket.py) | 用固定卷积核产生随机特征，按训练集缩放后做岭回归。需 `.[rocket]`，T ≥ 9。`n_kernels` 为 84 的正整数倍。 |
| `MultiRocketHydra` | [`multirockethydra.py`](multirockethydra.py) | 拼接 MultiRocket 和 Hydra 两种卷积特征，再缩放并做岭回归。需 `.[rocket]`，T ≥ 10。默认 `n_groups=4`。 |

[`__init__.py`](__init__.py) 标记此目录为 Python 包。 [`_rocket.py`](_rocket.py) 负责转置通道、复用特征和恢复线程数。

在仓库根目录运行 `python -m unittest discover -s tests -p "test_classical.py"`，详见 [测试说明](../../../../tests/README.md)。
