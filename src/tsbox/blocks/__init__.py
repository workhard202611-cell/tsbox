"""输入输出均为 [batch, time, channels]，可直接放进 nn.Sequential。"""

from .auto_corr import AutoCorr
from .causal_conv import CausalConv
from .causal_mha import CausalMHA
from .channel import ChannelAttention
from .ds_attention import DeStationary
from .ema import EMA
from .fft import FFTFilter
from .fourier import Fourier
from .gcn import GCN
from .glu import GLU
from .grn import GRN
from .growth import Growth
from .haar import Haar
from .inception import Inception
from .inception_time import InceptionTime
from .interpretable import InterpretableAttention
from .lsh import LSH
from .mamba import Mamba
from .mha import MHA
from .moving_avg import MovingAverage
from .multi_scale import MultiScale
from .nlm import NLM
from .node_attention import NodeAttention
from .patch_attention import PatchAttention
from .patch_mixer import PatchMixer
from .positional import Positional
from .prob_sparse import ProbSparse
from .resblock1d import ResBlock1D
from .residual_attention import ResidualAttention
from .rev_in import RevIN
from .rms_norm import RMSNorm
from .sci import SCI
from .se import SE
from .spatial_dropout import SpatialDropout
from .tcn import TCNBlock
from .temporal import TemporalAttention
from .tsa import TwoStage
from .unet1d import UNet1D
from .vsn import VariableSelection

BLOCKS = {
    "SE": SE,
    "Temporal": TemporalAttention,
    "Channel": ChannelAttention,
    "MHA": MHA,
    "ResidualAttention": ResidualAttention,
    "CausalMHA": CausalMHA,
    "Interpretable": InterpretableAttention,
    "ProbSparse": ProbSparse,
    "DSAttention": DeStationary,
    "AutoCorr": AutoCorr,
    "VSN": VariableSelection,
    "GCN": GCN,
    "NodeAttention": NodeAttention,
    "CausalConv": CausalConv,
    "TCN": TCNBlock,
    "Inception": Inception,
    "ResBlock1D": ResBlock1D,
    "UNet1D": UNet1D,
    "InceptionTime": InceptionTime,
    "GLU": GLU,
    "GRN": GRN,
    "Mamba": Mamba,
    "SpatialDropout": SpatialDropout,
    "RevIN": RevIN,
    "MovingAvg": MovingAverage,
    "MultiScale": MultiScale,
    "EMA": EMA,
    "FFT": FFTFilter,
    "NLM": NLM,
    "Haar": Haar,
    "PatchAttention": PatchAttention,
    "TSA": TwoStage,
    "LSH": LSH,
    "Fourier": Fourier,
    "Growth": Growth,
    "PatchMixer": PatchMixer,
    "SCI": SCI,
    "Positional": Positional,
    "RMSNorm": RMSNorm,
}


def block_path(name):
    """按公开名返回模块路径，供检索、编辑或检查源码。"""
    from ..catalog import canonical

    return BLOCKS[canonical(name, BLOCKS)].__module__


def make_block(name, channels, **kwargs):
    """创建保持窗口形状的插件，额外参数直接传入对应类。"""
    from ..catalog import canonical

    if channels < 1:
        raise ValueError("channels 必须为正。")
    return BLOCKS[canonical(name, BLOCKS)](channels=channels, **kwargs)
