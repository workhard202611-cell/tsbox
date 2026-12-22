"""统一适配多输入模型、图模型和单输入网络，外部只传历史窗口。"""

from importlib import import_module
from math import gcd
from types import SimpleNamespace

import torch
from torch import nn

from .blocks import RevIN, make_block
from .catalog import (
    BLENDS,
    CLASSICAL,
    ENCODERS,
    GRAPH_MODELS,
    HYBRIDS,
    PRETRAINED,
    model_path,
    parse_model,
)
from .layers.graph import build_feature_graph


def _backbone(module, length, horizon, channels, width, dropout, device, train_x):
    cfg = SimpleNamespace(
        task_name="long_term_forecast",
        seq_len=length,
        pred_len=horizon,
        label_len=length // 2,
        enc_in=channels,
        dec_in=channels,
        c_out=channels,
        d_model=width,
        d_ff=2 * width,
        n_heads=4,
        e_layers=1,
        d_layers=1,
        dropout=dropout,
        activation="gelu",
        embed="timeF",
        freq="t",
        factor=1,
        moving_avg=25,
        seg_len=gcd(gcd(length, horizon), 8),
        top_k=min(3, max(1, (length - 1) // 2)),
        num_kernels=3,
        channel_independence=1,
        decomp_method="moving_avg",
        use_norm=1,
        down_sampling_layers=1,
        down_sampling_window=2,
        down_sampling_method="avg",
        expand=2,
        d_conv=4,
        p_hidden_dims=[64, 64],
        p_hidden_layers=2,
        features="MS" if channels > 1 else "M",
        patch_len=min(16, length),
        distil=True,
        ratio=0.5,
        output_attention=False,
        batch_size=1,
        device=device,
        use_amp=False,
        data="custom",
    )
    if hasattr(module, "build"):
        return module.build(cfg, train_x=train_x)
    return module.Model(cfg)


class ForecastNet(nn.Module):
    def __init__(self, name, core, blocks, length, horizon, channels, graph):
        super().__init__()
        self.name = name
        self.core = core
        self.length, self.horizon, self.channels = length, horizon, channels
        self.graph = graph
        self.blocks = nn.ModuleList(
            make_block(block, channels, adjacency=graph[0])
            if block == "GCN"
            else make_block(block, channels)
            for block in blocks
        )

    def forward(self, x):
        if x.ndim != 3 or x.shape[1:] != (self.length, self.channels):
            raise ValueError(
                f"{self.name} 期望 [B,{self.length},{self.channels}]，得到 {tuple(x.shape)}。"
            )
        stats = None
        for block in self.blocks:
            if isinstance(block, RevIN):
                x, stats = block.normalize(x)
            else:
                x = block(x)
        y = self.core(x) if self.name in HYBRIDS + GRAPH_MODELS + ENCODERS else self._forecast(x)
        if y.shape != (len(x), self.horizon):
            raise ValueError(f"{self.name} 预测尺寸异常 {tuple(y.shape)}。")
        return RevIN.restore(y, stats) if stats is not None else y

    def _forecast(self, x):
        # 解码器只接收一段历史和全零占位。已知特征只用相对时间编码。
        dec = torch.cat(
            (x[:, -(self.length // 2) :], x.new_zeros(len(x), self.horizon, self.channels)), dim=1
        )
        past = future = None
        if self.name in {"TiDE", "TemporalFusionTransformer", "Pyraformer", "Reformer"}:
            u = torch.arange(-self.length, self.horizon, device=x.device, dtype=x.dtype) / self.length
            marks = torch.stack((u, u.sin(), u.cos(), (2 * u).sin(), (2 * u).cos()), -1)
            marks = marks.expand(len(x), -1, -1)
            if self.name == "Pyraformer":
                marks = torch.zeros_like(marks)
            past, future = marks[:, : self.length], marks[:, -dec.size(1) :]
        args = [x, past, dec, future]
        if self.name in {"TimesNet", "Nonstationary_Transformer"}:
            args.append(None)
        if (
            self.name == "TimesNet"
            and not self.training
            and len(x) > 1
            and not getattr(self.core.model[0], "freeze_periods", False)
        ):
            # 独立构造时若没有训练参照，每个样本单独选周期。
            return torch.cat([self._forecast(row) for row in x.split(1)])
        if not self.training and self.name in {"Informer", "Reformer"}:
            with torch.random.fork_rng(devices=[x.device] if x.is_cuda else []):
                torch.random.default_generator.manual_seed(2026)
                if x.is_cuda:
                    torch.cuda.manual_seed(2026)
                out = self.core(*args)
        else:
            out = self.core(*args)
        if self.name == "MultiPatchFormer":
            return out[:, : self.horizon, -1]
        return out[:, -self.horizon :, -1]


def make_model(
    name,
    seq_len=96,
    pred_len=8,
    channels=1,
    *,
    width=32,
    dropout=0.1,
    train_x=None,
    device="cpu",
    graph=None,
    graph_x=None,
):
    """构建可训练模型。输入 [B,seq_len,channels]，返回目标列未来 [B,pred_len]。"""
    name, blocks = parse_model(name)
    if name in PRETRAINED:
        raise ValueError(f"{name} 为预训练推理入口，请使用 fit_model() 或 run()。")
    if name in BLENDS:
        raise ValueError(f"{name} 需要用验证集拟合权重，请使用 run()。")
    if name in CLASSICAL:
        raise ValueError(f"{name} 用 run() 或 fit_classical() 拟合。")
    if "RevIN" in blocks[1:]:
        raise ValueError("RevIN 需放在第一个模块，例如 GRU+RevIN+SE。")
    if seq_len < 2 or pred_len < 1 or channels < 1 or width < 8 or width % 4:
        raise ValueError("历史长度至少 2，预测长度和通道数为正，width 需为大于等于 8 的 4 的倍数。")
    if name in {"SCINet", "MultiPatchFormer", "Pyraformer"} and seq_len < 8:
        raise ValueError(f"{name} 需要历史长度至少为 8。")
    if name in {"MambaSimple", "Koopa"} and pred_len > seq_len:
        raise ValueError(f"{name} 的预测长度不能超过历史长度。")
    device = torch.device(device)
    graph_data = None
    if name in GRAPH_MODELS or "GCN" in blocks:
        options = dict(graph or {})
        branch = {}
        if name in GRAPH_MODELS:
            for key in ("use_raw_skip", "graph_gate_init", "gcn_hidden"):
                if key in options:
                    branch[key] = options.pop(key)
        unknown = set(options) - {"method", "top_k", "weighted", "threshold", "positive_only"}
        if unknown:
            raise ValueError(f"未知构图选项 {sorted(unknown)}。")
        rows = train_x if graph_x is None else graph_x
        if rows is None:
            options.setdefault("method", "complete")
            if options["method"] != "complete":
                raise ValueError("相关图需要 train_x 或 graph_x 训练数据。")
            rows = torch.zeros(1, channels)
        graph_data = build_feature_graph(rows, **options)
        if len(graph_data[0]) != channels:
            raise ValueError("构图数据通道数和模型通道数不符。")
    elif graph:
        raise ValueError("构图选项仅用于 GCN 系列模型和 +GCN 模块。")

    module = import_module(model_path(name))
    if name in GRAPH_MODELS:
        core = module.Model(graph_data[0], width, pred_len, dropout, **branch)
    elif name in ENCODERS:
        core = module.Model(channels, pred_len, width, dropout)
    elif name in HYBRIDS:
        core = module.Model(channels, width, pred_len, dropout, seq_len)
    else:
        core = _backbone(module, seq_len, pred_len, channels, width, dropout, device, train_x)
    model = ForecastNet(name, core, blocks, seq_len, pred_len, channels, graph_data).to(device)
    if name == "TimesNet" and train_x is not None:
        # 固定评估时的周期，避免同批其他窗口影响当前窗口。
        idx = torch.linspace(0, len(train_x) - 1, min(32, len(train_x))).long()
        model.eval()
        for layer in core.model:
            layer.freeze_periods = True
        with torch.no_grad():
            model(torch.as_tensor(train_x, dtype=torch.float32)[idx].to(device))
        model.train()
    return model
