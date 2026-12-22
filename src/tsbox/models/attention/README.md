# 注意力

[模型索引](../README.md) · [注册表](../../catalog.py) · [贡献规则](../../../../CONTRIBUTING.md)

模型之间的主要区别是注意力所作用的维度。Transformer 关联时间点，iTransformer 关联变量，PatchTST 关联时间片。可复用的注意力插件另见 [blocks](../../blocks/README.md)。

`Model(configs)` 接收历史与解码器参数，个别文件通过 `build(cfg, train_x=None)` 调整专属配置。 推荐经 [make_model](../../neural.py) 构造，默认输出 `[B,H]`。

`T` 为历史长度，`H` 为预测步数。表中使用公开名称，带加号的插件不改变模型定位。

| 公开名称 | 源文件 | 方法与约束 |
| --- | --- | --- |
| `Transformer` | [`transformer.py`](transformer.py) | 使用编码器处理历史，用带掩码的解码器读取历史及未来占位。 |
| `iTransformer` | [`itransformer.py`](itransformer.py) | 把每个变量的整段历史映射成一个向量，在变量间做注意力。 |
| `PatchTST` | [`patchtst.py`](patchtst.py) | 各变量独立切成重叠的时间片，由 Transformer 编码后回归未来。 |
| `TimeXer` | [`timexer.py`](timexer.py) | 对目标历史分片，再通过全局向量引入其他变量的历史特征。内部片长需整除 T，自动选择不大于 16 的因数。 |
| `PAttn` | [`pattn.py`](pattn.py) | 将窗口切片，直接用片段间的注意力提取时间依赖。 |
| `MultiPatchFormer` | [`multipatchformer.py`](multipatchformer.py) | 联合多个片长的局部模式与通道注意力，用分段预测头输出多步。T ≥ 8。内部将 H 补到 8 的倍数，返回前 H 步。 |
| `Crossformer` | [`crossformer.py`](crossformer.py) | 先在单个变量内关联时间片，再通过路由向量交换变量间信息。 |
| `Informer` | [`informer.py`](informer.py) | 按查询的重要性筛选注意力计算，并压缩时间维度。 |
| `Autoformer` | [`autoformer.py`](autoformer.py) | 交替做序列分解和自相关聚合，将趋势与季节项分别外推。 |
| `FEDformer` | [`fedformer.py`](fedformer.py) | 使用频率选择和傅里叶变换实现自注意力与交叉注意力。 |
| `ETSformer` | [`etsformer.py`](etsformer.py) | 用指数平滑和频域成分分别描述水平、增长与季节性。 |
| `Pyraformer` | [`pyraformer.py`](pyraformer.py) | 构造多分辨率金字塔，使注意力沿局部和跨层连接传播。T ≥ 8。T 小于 32 时采用两层短窗。 |
| `Reformer` | [`reformer.py`](reformer.py) | 用局部敏感哈希分桶，在相似位置间计算注意力。安装 `.[reformer]`。推理时固定哈希随机种子。 |
| `Nonstationary_Transformer` | [`nonstationary_transformer.py`](nonstationary_transformer.py) | 窗口标准化后，用原始序列统计量调整注意力分数。 |
| `TemporalFusionTransformer` | [`temporalfusiontransformer.py`](temporalfusiontransformer.py) | 以变量选择、门控残差、循环层和共享值注意力融合历史信息。 |

[`__init__.py`](__init__.py) 标记此目录为 Python 包。

在仓库根目录运行 `python -m unittest discover -s tests -p "test_models.py"`，详见 [测试说明](../../../../tests/README.md)。
