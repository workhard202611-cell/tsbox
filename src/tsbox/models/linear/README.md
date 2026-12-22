# 线性与混合

[模型索引](../README.md) · [注册表](../../catalog.py) · [贡献规则](../../../../CONTRIBUTING.md)

分解、频域映射和多尺度混合各自独立。做对照时固定输入列、时间划分和预测长度，使用 DLinear 作为简单参照。

`Model(configs)` 接收历史与解码器参数，个别文件通过 `build(cfg, train_x=None)` 调整专属配置。 推荐经 [make_model](../../neural.py) 构造，默认输出 `[B,H]`。

`T` 为历史长度，`H` 为预测步数。表中使用公开名称，带加号的插件不改变模型定位。

| 公开名称 | 源文件 | 方法与约束 |
| --- | --- | --- |
| `DLinear` | [`dlinear.py`](dlinear.py) | 用移动平均分离趋势与残差，分别做线性外推再相加。 |
| `TSMixer` | [`tsmixer.py`](tsmixer.py) | 交替在时间和变量两个维度使用前馈网络混合信息。 |
| `LightTS` | [`lightts.py`](lightts.py) | 分别编码连续采样和等间距采样的历史片段，再合并两条分支。分块大小由 T 和 min(H, 24) 的最大公约数决定。 |
| `TiDE` | [`tide.py`](tide.py) | 用全连接残差块压缩历史，结合相对时间特征解码未来。 |
| `TimeMixer` | [`timemixer.py`](timemixer.py) | 对多个时间分辨率上的趋势与季节项分别混合，再合并预测。 |
| `WPMixer` | [`wpmixer.py`](wpmixer.py) | 先做离散小波分解，在各尺度混合时间片，最后逆变换重建预测。分片长度不超过 T 的一半。小波层使用 PyWavelets。 |
| `FreTS` | [`frets.py`](frets.py) | 在频域对时间或变量维度做复数映射，然后还原到时域。 |

[`__init__.py`](__init__.py) 标记此目录为 Python 包。

在仓库根目录运行 `python -m unittest discover -s tests -p "test_models.py"`，详见 [测试说明](../../../../tests/README.md)。
