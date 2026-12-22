# 39 个可插拔模块

[包结构](../README.md) · [组合示例](../../../examples/blocks.py) · [形状与因果性测试](../../../tests/test_blocks.py)

[`__init__.py`](__init__.py) 导出 `BLOCKS`、`block_path` 和 `make_block`。每个插件都接收并返回 `[批量, 历史长度, 通道数]`，没有参数的滤波层也可以直接组合。

```python
from torch import nn
from tsbox import make_block, make_model

stem = nn.Sequential(make_block("SE", 8, reduction=4), make_block("MHA", 8, heads=2))
net = make_model("GRU+RevIN+SE", seq_len=48, pred_len=6, channels=8)
```

`+` 依书写顺序在模型输入端执行，采用插件默认值。示例先归一化，再做通道加权，最后进入 GRU。自定义参数可使用 `make_block` 单独构造。插件对具体任务的效果应由同一划分的对照实验判断。

- `RevIN` 在组合中只能放第一位，框架会还原预测。直接调用时可用 `z, stats = block.normalize(x)` 和 `block.restore(y, stats)`。
- 大多数模块可读取整个已知历史。要求每个时刻也看不到窗口内未来位置时，请参照因果性测试选用 `CausalConv`、`TCN`、`CausalMHA`、`Interpretable`、`EMA` 或 `Mamba`。
- 单独调用 `make_block("GCN", channels)` 默认用完全图。训练时 `+GCN` 从训练段构图，图选项及原始旁路见 [图模型说明](../models/graph/README.md)。
- 下表列出除 `channels` 外的构造参数。`ResidualAttention` 的 `project_back` 请保留默认值以保持输入输出同形。

## 注意力与变量选择

| 名称 | 源文件 | 作用 | 默认参数 |
| --- | --- | --- | --- |
| `SE` | [`se.py`](se.py) | 对时间维求均值，用门控网络重新分配通道权重。 | `reduction=4` |
| `Temporal` | [`temporal.py`](temporal.py) | 根据各时间点的内容学习权重。 | `hidden=16` |
| `Channel` | [`channel.py`](channel.py) | 按各变量整段历史的相似度混合通道。 | 无 |
| `MHA` | [`mha.py`](mha.py) | 多头时间自注意力与残差。 | `heads=4, dropout=0.1, causal=False` |
| `ResidualAttention` | [`residual_attention.py`](residual_attention.py) | 将上一层的注意力分数加到下一层的归一化前分数。 | `width=16, heads=4, depth=3, dropout=0.1, max_len=2048, project_back=True` |
| `CausalMHA` | [`causal_mha.py`](causal_mha.py) | 增加上三角掩码，禁止关注后续位置。 | `heads=4, dropout=0.1` |
| `Interpretable` | [`interpretable.py`](interpretable.py) | TFT 的共享值投影和跨头平均。 | `heads=4, dropout=0.1` |
| `ProbSparse` | [`prob_sparse.py`](prob_sparse.py) | Informer 的稀疏查询。 | `heads=4, factor=1` |
| `DSAttention` | [`ds_attention.py`](ds_attention.py) | 用窗口波动和内容学习去平稳化注意力因子。 | `heads=4, dropout=0.1` |
| `AutoCorr` | [`auto_corr.py`](auto_corr.py) | Autoformer 的延迟相关聚合。 | `heads=4, factor=1` |
| `VSN` | [`vsn.py`](vsn.py) | TFT 的逐变量特征变换和权重选择。 | `hidden=16` |

## 特征图

| 名称 | 源文件 | 作用 | 默认参数 |
| --- | --- | --- | --- |
| `GCN` | [`gcn.py`](gcn.py) | 两层图卷积和注意力汇聚后残差回投到输入通道。 | `adjacency=None, hidden=16, dropout=0.1, graph_gate_init=0.1` |
| `NodeAttention` | [`node_attention.py`](node_attention.py) | 在每个时间步独立学习各变量的重要性。 | `hidden=16, node_dim=1` |

## 卷积与多尺度编码

| 名称 | 源文件 | 作用 | 默认参数 |
| --- | --- | --- | --- |
| `CausalConv` | [`causal_conv.py`](causal_conv.py) | 只在左侧补齐的因果卷积。 | `kernel=3, dilation=1` |
| `TCN` | [`tcn.py`](tcn.py) | 将两层膨胀因果卷积与输入作残差相加。 | `kernel=3, dilation=1, dropout=0.1` |
| `Inception` | [`inception.py`](inception.py) | 多个卷积核并行提取时间模式。 | `kernels=(1, 3, 5, 7)` |
| `ResBlock1D` | [`resblock1d.py`](resblock1d.py) | 用 7、5、3 三个核宽的残差单元提取局部形态。 | `width=16` |
| `UNet1D` | [`unet1d.py`](unet1d.py) | 以跳跃连接拼接不同时间分辨率的特征，再投影回原通道。 | `width=16` |
| `InceptionTime` | [`inception_time.py`](inception_time.py) | 并行提取多尺度卷积和池化特征，再投影回原通道。 | `width=16` |

## 门控、正则化和归一化

| 名称 | 源文件 | 作用 | 默认参数 |
| --- | --- | --- | --- |
| `GLU` | [`glu.py`](glu.py) | 用一条线性投影的 sigmoid 值门控另一条投影。 | 无 |
| `GRN` | [`grn.py`](grn.py) | 用门控控制残差分支的输出，并归一化各通道。 | `dropout=0.1` |
| `Mamba` | [`mamba.py`](mamba.py) | MambaSimple 状态空间残差块。 | `state_size=8` |
| `SpatialDropout` | [`spatial_dropout.py`](spatial_dropout.py) | 整段历史共用通道掩码，在训练时随机丢弃通道。 | `dropout=0.1` |
| `RevIN` | [`rev_in.py`](rev_in.py) | 可逆的逐窗口标准化。 | `eps=1e-05` |
| `RMSNorm` | [`rms_norm.py`](rms_norm.py) | 按通道均方根归一化，保留可学习的缩放系数。 | `eps=1e-05` |

## 趋势与滤波

| 名称 | 源文件 | 作用 | 默认参数 |
| --- | --- | --- | --- |
| `MovingAvg` | [`moving_avg.py`](moving_avg.py) | 对称滑动平均，边缘复制填充。 | `kernel=5` |
| `MultiScale` | [`multi_scale.py`](multi_scale.py) | 自适应混合多窗口趋势和季节残差。 | `kernels=(3, 7, 15)` |
| `EMA` | [`ema.py`](ema.py) | 每个通道独立学习指数平滑系数。 | `alpha=0.3` |
| `FFT` | [`fft.py`](fft.py) | 保留直流项和幅度最大的频率。 | `top_k=4` |
| `NLM` | [`nlm.py`](nlm.py) | 根据局部片段的相似性对周围观测加权。 | `radius=4, patch=3, sigma=0.5` |
| `Haar` | [`haar.py`](haar.py) | 一级 Haar 细节软阈值去噪。 | `threshold=0.15` |

## 时间片、频域与位置

| 名称 | 源文件 | 作用 | 默认参数 |
| --- | --- | --- | --- |
| `PatchAttention` | [`patch_attention.py`](patch_attention.py) | 每个通道独立做时间片注意力。 | `patch=8, hidden=16, heads=4, dropout=0.1` |
| `TSA` | [`tsa.py`](tsa.py) | Crossformer 两阶段注意力，共享路由向量。 | `patch=8, hidden=16, heads=4, routers=2, dropout=0.1` |
| `LSH` | [`lsh.py`](lsh.py) | 借助局部敏感哈希进行近似注意力，需要安装 .[reformer]。 | `heads=4, bucket_size=4` |
| `Fourier` | [`fourier.py`](fourier.py) | FEDformer 的可学习低频变换。 | `modes=8, heads=4` |
| `Growth` | [`growth.py`](growth.py) | ETSformer 的增长层。 | `heads=4, dropout=0.1` |
| `PatchMixer` | [`patch_mixer.py`](patch_mixer.py) | 在短片段中执行 TSMixer 的时间与通道混合。 | `patch=8, hidden=32, dropout=0.1` |
| `SCI` | [`sci.py`](sci.py) | SCINet 奇偶分支交互，自动处理奇数长度。 | 无 |
| `Positional` | [`positional.py`](positional.py) | 正弦与余弦位置编码。 | `max_len=5000` |
