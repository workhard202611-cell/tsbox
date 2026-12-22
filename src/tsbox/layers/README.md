# 共享网络层

[上级目录](../README.md) · [项目首页](../../../README.md)

这里存放模型内部复用的运算。张量顺序由各层的 `forward` 约定，既有 `[B,T,C]` 也有卷积用的 `[B,C,T]`。要在模型前直接串接同形模块，请查看 [blocks](../blocks/README.md)。修改公共层后运行 [模型测试](../../../tests/test_models.py) 和 [插件测试](../../../tests/test_blocks.py)。

| 文件或目录 | 用途 |
| --- | --- |
| [`__init__.py`](__init__.py) | 标记共享层包，避免导入整个模型目录。 |
| [`attention.py`](attention.py) | 点积、稀疏、去平稳化、分桶与两阶段注意力的基础实现。 |
| [`auto_correlation.py`](auto_correlation.py) | 通过频域相关找到重要时延，聚合按时延移动的值序列。 |
| [`autoformer.py`](autoformer.py) | 移动平均、序列分解与 Autoformer 编解码器。 |
| [`convolution.py`](convolution.py) | 多核二维卷积块，用于不同尺度的周期图。 |
| [`crossformer.py`](crossformer.py) | 分段合并及多尺度跨变量编码和解码。 |
| [`embedding.py`](embedding.py) | 数值、位置、时间和片段嵌入，负责把输入映射到隐藏维度。 |
| [`encoders.py`](encoders.py) | 一维卷积、残差单元、U-Net、Inception 及回投到输入通道的适配层。 |
| [`etsformer.py`](etsformer.py) | ETSformer 的指数平滑、增长、周期与水平分量。 |
| [`fourier.py`](fourier.py) | 频率模式选择、复数乘法与傅里叶交叉注意力。 |
| [`graph.py`](graph.py) | `build_feature_graph` 创建特征图，`normalize_adjacency` 加自环，`GraphEncoder` 提取节点特征。 |
| [`masking.py`](masking.py) | 生成三角因果掩码和稀疏查询的掩码。 |
| [`normalization.py`](normalization.py) | 可逆地按时间维归一化输入与还原输出。 |
| [`pyraformer.py`](pyraformer.py) | 构建金字塔跨尺度连接、注意力掩码和层间索引。 |
| [`transformer.py`](transformer.py) | Transformer 通用编码器层、解码器层和序列压缩层。 |
| [`wavelets.py`](wavelets.py) | WPMixer 的一维离散小波分解、重建与可微滤波。来源见项目第三方说明。 |
