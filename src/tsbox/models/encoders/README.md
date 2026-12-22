# 时序编码器

[模型索引](../README.md) · [注册表](../../catalog.py) · [贡献规则](../../../../CONTRIBUTING.md)

预测、分类和增量学习共享这些编码器。`forward_features(x)` 输出每个窗口的特征向量，`forward(x)` 另加线性头，列数是预测步数或类别数。修改后请同时运行预测和分类测试。

`Model(channels, outputs, width=32, dropout=0.1)` 支持一套骨干和不同任务的输出维度。 推荐经 [make_model](../../neural.py) 构造，默认输出 `[B,H]`。

`T` 为历史长度，`H` 为预测步数。表中使用公开名称，带加号的插件不改变模型定位。

| 公开名称 | 源文件 | 方法与约束 |
| --- | --- | --- |
| `CNN1D` | [`cnn1d.py`](cnn1d.py) | 串联核宽 7、5、3 的卷积，经过两次池化后对时间维取平均。 |
| `CNN1D-LSTM` | [`cnn1d_lstm.py`](cnn1d_lstm.py) | 以卷积和池化缩短序列，读出 LSTM 的最终隐状态。 |
| `ResNet1D` | [`resnet1d.py`](resnet1d.py) | 用三个残差单元堆叠核宽 7、5、3 的卷积，再全局平均池化。 |
| `TransformerEncoder` | [`transformerencoder.py`](transformerencoder.py) | 加入正弦位置编码，通过两层四头注意力后做时间平均。最大 T 为 2048。 |
| `TST` | [`tst.py`](tst.py) | 使用可学习的位置向量，在三层注意力之间累积归一化前的分数。最大 T 为 2048，宽度为 4 的倍数。 |
| `UNet1D` | [`unet1d.py`](unet1d.py) | 三次下采样和带跳跃连接的上采样，插值对齐奇数长度的窗口。 |
| `InceptionTime` | [`inceptiontime.py`](inceptiontime.py) | 六个多尺度卷积单元并联核宽 40、20、10 的分支，每三层设残差。 |

[`__init__.py`](__init__.py) 标记此目录为 Python 包。

在仓库根目录运行 `python -m unittest discover -s tests -p "test_encoders.py"`，详见 [测试说明](../../../../tests/README.md)。
