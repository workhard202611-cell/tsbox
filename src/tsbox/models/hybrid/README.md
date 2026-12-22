# 前馈与组合网络

[模型索引](../README.md) · [注册表](../../catalog.py) · [贡献规则](../../../../CONTRIBUTING.md)

每个文件显式声明编码顺序和读出方式。`CNN-GRU-SE-Att` 中的 SE 在卷积之后，`CNN-GRU+SE` 中的 SE 在整个模型之前。两种实验的插入位置不同。

`Model(channels, width, horizon, dropout, length)` 直接接收 `[B,T,C]`。 推荐经 [make_model](../../neural.py) 构造，默认输出 `[B,H]`。

`T` 为历史长度，`H` 为预测步数。表中使用公开名称，带加号的插件不改变模型定位。

| 公开名称 | 源文件 | 方法与约束 |
| --- | --- | --- |
| `MLP` | [`mlp.py`](mlp.py) | 展平全部时间步与通道，经过带 ReLU 和 Dropout 的两层全连接网络。 |
| `CNN` | [`cnn.py`](cnn.py) | 通道投影后做一维卷积和最大池化，以时间均值预测多步。 |
| `TCN` | [`tcn.py`](tcn.py) | 串联膨胀率 1、2、4 的因果卷积残差块，读取最后一个位置。 |
| `BiLSTM` | [`bilstm.py`](bilstm.py) | 双向读取已知窗口，拼接前向与反向的最终隐状态。 |
| `CNN-GRU` | [`cnn_gru.py`](cnn_gru.py) | 一维卷积和最大池化后，用 GRU 编码，读取最后一个位置。 |
| `CNN-BiLSTM` | [`cnn_bilstm.py`](cnn_bilstm.py) | 一维卷积和最大池化后，用 双向 LSTM 编码，拼接两端的隐状态。 |
| `TCN-LSTM` | [`tcn_lstm.py`](tcn_lstm.py) | 三级膨胀因果卷积后，用 LSTM 编码，读取最后一个位置。 |
| `TCN-GRU` | [`tcn_gru.py`](tcn_gru.py) | 三级膨胀因果卷积后，用 GRU 编码，读取最后一个位置。 |
| `TCN-BiLSTM` | [`tcn_bilstm.py`](tcn_bilstm.py) | 三级膨胀因果卷积后，用 双向 LSTM 编码，拼接两端的隐状态。 |
| `Transformer-LSTM` | [`transformer_lstm.py`](transformer_lstm.py) | 位置编码和四头注意力编码后，用 LSTM 编码，读取最后一个位置。 |
| `Transformer-GRU` | [`transformer_gru.py`](transformer_gru.py) | 位置编码和四头注意力编码后，用 GRU 编码，读取最后一个位置。 |
| `Transformer-BiLSTM` | [`transformer_bilstm.py`](transformer_bilstm.py) | 位置编码和四头注意力编码后，用 双向 LSTM 编码，拼接两端的隐状态。 |
| `LSTM-Att` | [`lstm_att.py`](lstm_att.py) | 用 LSTM 编码，以多头自注意力和时间均值汇总序列。 |
| `GRU-Att` | [`gru_att.py`](gru_att.py) | 用 GRU 编码，以多头自注意力和时间均值汇总序列。 |
| `BiLSTM-Att` | [`bilstm_att.py`](bilstm_att.py) | 用 双向 LSTM 编码，以多头自注意力和时间均值汇总序列。 |
| `CNN-LSTM-Att` | [`cnn_lstm_att.py`](cnn_lstm_att.py) | 一维卷积和最大池化后，用 LSTM 编码，以多头自注意力和时间均值汇总序列。 |
| `CNN-GRU-Att` | [`cnn_gru_att.py`](cnn_gru_att.py) | 一维卷积和最大池化后，用 GRU 编码，以多头自注意力和时间均值汇总序列。 |
| `CNN-BiLSTM-Att` | [`cnn_bilstm_att.py`](cnn_bilstm_att.py) | 一维卷积和最大池化后，用 双向 LSTM 编码，以多头自注意力和时间均值汇总序列。 |
| `CNN-LSTM-SE-Att` | [`cnn_lstm_se_att.py`](cnn_lstm_se_att.py) | 一维卷积和最大池化后，先用 SE 调整通道权重，再用 LSTM 编码，以多头自注意力和时间均值汇总序列。 |
| `CNN-GRU-SE-Att` | [`cnn_gru_se_att.py`](cnn_gru_se_att.py) | 一维卷积和最大池化后，先用 SE 调整通道权重，再用 GRU 编码，以多头自注意力和时间均值汇总序列。 |
| `TCN-LSTM-Att` | [`tcn_lstm_att.py`](tcn_lstm_att.py) | 三级膨胀因果卷积后，用 LSTM 编码，以多头自注意力和时间均值汇总序列。 |
| `TCN-GRU-Att` | [`tcn_gru_att.py`](tcn_gru_att.py) | 三级膨胀因果卷积后，用 GRU 编码，以多头自注意力和时间均值汇总序列。 |
| `TCN-BiLSTM-Att` | [`tcn_bilstm_att.py`](tcn_bilstm_att.py) | 三级膨胀因果卷积后，用 双向 LSTM 编码，以多头自注意力和时间均值汇总序列。 |
| `CNN-iTransformer-LSTM` | [`cnn_itransformer_lstm.py`](cnn_itransformer_lstm.py) | 卷积池化后以特征图为注意力单元，恢复时间轴再送入 LSTM。 |

[`__init__.py`](__init__.py) 标记此目录为 Python 包。

在仓库根目录运行 `python -m unittest discover -s tests -p "test_models.py"`，详见 [测试说明](../../../../tests/README.md)。
