# 机器学习

[模型索引](../README.md) · [注册表](../../catalog.py) · [贡献规则](../../../../CONTRIBUTING.md)

每个 `build(seed, **params)` 返回具有 `fit` 和 `predict` 的回归器。输入窗口按先时间后通道的顺序展平。可通过 `run(..., params={"Ridge": {"alpha": 0.5}})` 修改某个模型的构造参数。

`T` 为历史长度，`H` 为预测步数。表中使用公开名称，带加号的插件不改变模型定位。

| 公开名称 | 源文件 | 方法与约束 |
| --- | --- | --- |
| `Linear` | [`linear.py`](linear.py) | 对展平的窗口拟合多输出普通最小二乘回归。 |
| `Ridge` | [`ridge.py`](ridge.py) | 用 L2 正则约束多输出线性回归系数，缓解特征共线性。`alpha=1.0`。 |
| `LinearSVR` | [`linearsvr.py`](linearsvr.py) | 对每个预测步拟合线性支持向量回归，采用平方不敏感损失。 |
| `SVR` | [`svr.py`](svr.py) | 对每个预测步独立拟合径向基核支持向量回归。默认 `C=2.0`，`epsilon=0.05`。 |
| `RFFSVR` | [`rffsvr.py`](rffsvr.py) | 各预测步共享随机傅里叶特征以近似核映射，再分别拟合线性 SVR。默认 `n_components=256`。 |
| `GRNN` | [`grnn.py`](grnn.py) | 按窗口间的欧氏距离计算高斯权重，加权汇总训练目标。`spread` 需为正，默认按特征数平方根的三分之一取值。 |
| `DecisionTree` | [`decisiontree.py`](decisiontree.py) | 拟合一棵多输出回归树，用叶节点最小样本数控制复杂度。 |
| `Bagging` | [`bagging.py`](bagging.py) | 对重采样后的窗口拟合多棵基回归树，再平均各树预测。 |
| `RandomForest` | [`randomforest.py`](randomforest.py) | 在样本与特征子集上训练多输出回归树，平均得到预测。`n_estimators=50`，`max_features=0.7`。 |
| `GBDT` | [`gbdt.py`](gbdt.py) | 分别为每个预测步训练逐轮拟合残差的梯度提升树。 |
| `XGBoost` | [`xgboost.py`](xgboost.py) | 通过 XGBRegressor 在展平的窗口上训练提升树，默认单线程。安装 `.[trees]`。 |
| `LightGBM` | [`lightgbm.py`](lightgbm.py) | 为每个提前步拟合一套 LightGBM 回归树，默认单线程。安装 `.[trees]`。 |

[`__init__.py`](__init__.py) 标记此目录为 Python 包。

在仓库根目录运行 `python -m unittest discover -s tests -p "test_classical.py"`，详见 [测试说明](../../../../tests/README.md)。
