"""分类入口。七个神经编码器与预测共用源码，其他方法在本目录各有一个文件。"""

from importlib import import_module

from tsbox.catalog import ENCODERS, canonical, model_path

ROCKET_MODELS = ("MiniRocket", "MultiRocketHydra")
CLASSIFIERS = (
    (
        "Dummy",
        "Stats-RF",
        "Vibration-RF",
        "Stats-XGB",
        "Stats-LGBM",
        "Flat-XGB",
        "Flat-LGBM",
    )
    + ENCODERS
    + ROCKET_MODELS
)
_ALIASES = {
    "xgboost_stats": "Stats-XGB",
    "lightgbm_stats": "Stats-LGBM",
    "xgboost_flatten": "Flat-XGB",
    "lightgbm_flatten": "Flat-LGBM",
    "cnn_lstm": "CNN1D-LSTM",
    "transformer_encoder": "TransformerEncoder",
    "unet1d_classifier": "UNet1D",
    "multirocket_hydra": "MultiRocketHydra",
}


def canonical_classifier(name):
    return canonical(_ALIASES.get(name.strip().lower(), name), CLASSIFIERS)


def classifier_path(name):
    """由公开分类器名称或别名定位实现。"""
    name = canonical_classifier(name)
    if name in ENCODERS:
        return model_path(name)
    return "tsbox.classifiers." + name.lower().replace("-", "_")


def encoder(name, channels, outputs, width=32, dropout=0.1):
    """预测和分类共用编码器，outputs 是类别数或预测步数。"""
    module = import_module(model_path(canonical(name, ENCODERS)))
    return module.Model(channels, outputs, width, dropout)
