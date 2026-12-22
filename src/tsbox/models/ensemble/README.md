# 预测融合

[模型索引](../README.md) · [注册表](../../catalog.py) · [贡献规则](../../../../CONTRIBUTING.md)

每个文件用 `COMPONENTS = (神经网络名, 回归器名)` 定义一对模型。两路分别在训练集拟合，[Blend](../../experiment.py) 在验证集为每个提前步求平方误差最小的权重，限制在 0 和 1 之间。两路完全相同时各取一半。验证集参与了融合，最终比较请用测试集。

`T` 为历史长度，`H` 为预测步数。表中使用公开名称，带加号的插件不改变模型定位。

| 公开名称 | 源文件 | 方法与约束 |
| --- | --- | --- |
| `MLP-RF` | [`mlp_rf.py`](mlp_rf.py) | 在验证段逐步估计 MLP 与 RandomForest 的凸组合权重。 |
| `MLP-XGB` | [`mlp_xgb.py`](mlp_xgb.py) | 在验证段逐步估计 MLP 与 XGBoost 的凸组合权重。安装 `.[trees]`。 |
| `LSTM-XGB` | [`lstm_xgb.py`](lstm_xgb.py) | 在验证段逐步估计 LSTM 与 XGBoost 的凸组合权重。安装 `.[trees]`。 |
| `Transformer-LSTM-SVM` | [`transformer_lstm_svm.py`](transformer_lstm_svm.py) | 在验证段逐步估计 Transformer-LSTM 与 SVR 的凸组合权重。 |
| `CNN-BiLSTM-Att-RF` | [`cnn_bilstm_att_rf.py`](cnn_bilstm_att_rf.py) | 在验证段逐步估计 CNN-BiLSTM-Att 与 RandomForest 的凸组合权重。 |

[`__init__.py`](__init__.py) 标记此目录为 Python 包。

在仓库根目录运行 `python -m unittest discover -s tests -p "test_experiment.py"`，详见 [测试说明](../../../../tests/README.md)。
