"""公开的算法名。组合语法用 + 串联输入侧模块，例如 GRU+SE+MHA。"""

from importlib import import_module

FAMILIES = {
    "sequence": ("RNN", "LSTM", "GRU", "CNN-LSTM", "SegRNN", "SCINet", "MICN", "TimesNet"),
    "linear": ("DLinear", "TSMixer", "LightTS", "TiDE", "TimeMixer", "WPMixer", "FreTS"),
    "attention": (
        "Transformer",
        "iTransformer",
        "PatchTST",
        "TimeXer",
        "PAttn",
        "MultiPatchFormer",
        "Crossformer",
        "Informer",
        "Autoformer",
        "FEDformer",
        "ETSformer",
        "Pyraformer",
        "Reformer",
        "Nonstationary_Transformer",
        "TemporalFusionTransformer",
    ),
    "dynamics": ("MambaSimple", "FiLM", "Koopa"),
    "hybrid": (
        "MLP",
        "CNN",
        "TCN",
        "BiLSTM",
        "CNN-GRU",
        "CNN-BiLSTM",
        "TCN-LSTM",
        "TCN-GRU",
        "TCN-BiLSTM",
        "Transformer-LSTM",
        "Transformer-GRU",
        "Transformer-BiLSTM",
        "LSTM-Att",
        "GRU-Att",
        "BiLSTM-Att",
        "CNN-LSTM-Att",
        "CNN-GRU-Att",
        "CNN-BiLSTM-Att",
        "CNN-LSTM-SE-Att",
        "CNN-GRU-SE-Att",
        "TCN-LSTM-Att",
        "TCN-GRU-Att",
        "TCN-BiLSTM-Att",
        "CNN-iTransformer-LSTM",
    ),
    "graph": ("GCN-TCN", "GCN-LSTM"),
    "encoders": (
        "CNN1D",
        "CNN1D-LSTM",
        "ResNet1D",
        "TransformerEncoder",
        "TST",
        "UNet1D",
        "InceptionTime",
    ),
    "window": ("Stats-Ridge", "Stats-RF", "Stats-XGB", "Stats-LGBM", "MiniRocket", "MultiRocketHydra"),
    "statistical": ("Naive", "SeasonalNaive", "Mean", "Drift", "SES", "Holt", "ARIMA"),
    "regression": (
        "Linear",
        "Ridge",
        "LinearSVR",
        "SVR",
        "RFFSVR",
        "GRNN",
        "DecisionTree",
        "Bagging",
        "RandomForest",
        "GBDT",
        "XGBoost",
        "LightGBM",
    ),
    "ensemble": ("MLP-RF", "MLP-XGB", "LSTM-XGB", "Transformer-LSTM-SVM", "CNN-BiLSTM-Att-RF"),
    "pretrained": ("TimesFM",),
}

GROUPS = {
    "循环与卷积": FAMILIES["sequence"],
    "线性与混合": FAMILIES["linear"],
    "注意力": FAMILIES["attention"],
    "状态空间与动力系统": FAMILIES["dynamics"],
    "前馈与组合网络": FAMILIES["hybrid"],
    "特征图预测": FAMILIES["graph"],
    "时序编码器": FAMILIES["encoders"],
    "窗口特征回归": FAMILIES["window"],
    "统计与基线": FAMILIES["statistical"],
    "机器学习": FAMILIES["regression"],
    "预测融合": FAMILIES["ensemble"],
}

MODELS = tuple(name for group in GROUPS.values() for name in group)
PRETRAINED = FAMILIES["pretrained"]
HYBRIDS = FAMILIES["hybrid"]
GRAPH_MODELS = FAMILIES["graph"]
ENCODERS = FAMILIES["encoders"]
STATISTICAL = FAMILIES["statistical"]
REGRESSORS = FAMILIES["regression"]
CLASSICAL = STATISTICAL + REGRESSORS + FAMILIES["window"]

# 只根据已注册的标准名生成导入路径，用户传入的字符串不能任意指定模块。
_MODULES = {
    name: f"tsbox.models.{group}.{name.lower().replace('-', '_')}"
    for group, names in FAMILIES.items()
    for name in names
}
BLENDS = {name: import_module(_MODULES[name]).COMPONENTS for name in FAMILIES["ensemble"]}

ALIASES = {
    "tft": "TemporalFusionTransformer",
    "timesfm3": "TimesFM",
    "rf": "RandomForest",
    "cnn_lstm": "CNN-LSTM",
    "gcn_tcn": "GCN-TCN",
    "gcn_lstm": "GCN-LSTM",
    "lgbm": "LightGBM",
    "xgb": "XGBoost",
    "svm": "SVR",
}


def canonical(name, choices):
    for item in choices:
        if item.casefold() == name.strip().casefold():
            return item
    raise ValueError(f"未知名称 {name!r}，可选 {', '.join(choices)}")


def parse_model(spec):
    from .blocks import BLOCKS

    name, *blocks = spec.strip().split("+")
    name = canonical(ALIASES.get(name.strip().lower(), name), MODELS + PRETRAINED)
    if (name in CLASSICAL + PRETRAINED or name in BLENDS) and blocks:
        raise ValueError(f"{name} 不支持输入层组合，请去掉 + 模块或选择独立神经网络。")
    return name, [canonical(block, BLOCKS) for block in blocks]


def model_path(spec: str) -> str:
    """解析别名和插件，例如 GRU+SE 返回 tsbox.models.sequence.gru。"""
    name, _ = parse_model(spec)
    return _MODULES[name]
