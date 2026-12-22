"""独立图函数和成套导出。所有 plot_* 函数返回 Matplotlib Figure。"""

from pathlib import Path

import numpy as np
import pandas as pd

from .analysis import (
    feature_stats,
    plot_contributions,
    plot_correlation,
    plot_decomposition,
    plot_importance,
    plot_lags,
    plot_lime,
    plot_pdp,
    plot_search,
    plot_sensitivity,
    plot_series,
    plot_training_window,
)
from .classification import (
    plot_accuracy_matrix,
    plot_classification_radar,
    plot_confusion,
    plot_incremental_comparison,
    plot_samples,
    plot_spectrum,
)
from .common import colors
from .compare import plot_error_map, plot_metrics, plot_radar, plot_residuals, plot_scatter, plot_taylor
from .curves import plot_forecast, plot_future, plot_horizon, plot_interval, plot_loss, plot_window
from .graph import plot_adjacency, plot_feature_network, plot_relation_heatmap
from .quantiles import plot_quantiles
from .shapley import (
    plot_shap_beeswarm,
    plot_shap_dependence,
    plot_shap_features,
    plot_shap_heatmap,
    plot_shap_lags,
    plot_shap_local,
    plot_shap_summary,
)

__all__ = [
    "feature_stats",
    "plot_quantiles",
    "plot_adjacency",
    "plot_relation_heatmap",
    "plot_feature_network",
    "plot_shap_features",
    "plot_shap_lags",
    "plot_shap_heatmap",
    "plot_shap_local",
    "plot_shap_beeswarm",
    "plot_shap_dependence",
    "plot_shap_summary",
    "plot_accuracy_matrix",
    "plot_confusion",
    "plot_classification_radar",
    "plot_incremental_comparison",
    "plot_samples",
    "plot_spectrum",
    "plot_contributions",
    "plot_correlation",
    "plot_decomposition",
    "plot_importance",
    "plot_lags",
    "plot_search",
    "plot_sensitivity",
    "plot_series",
    "plot_training_window",
    "plot_error_map",
    "plot_metrics",
    "plot_radar",
    "plot_residuals",
    "plot_scatter",
    "plot_taylor",
    "plot_forecast",
    "plot_future",
    "plot_horizon",
    "plot_interval",
    "plot_loss",
    "plot_window",
    "plot_pdp",
    "plot_lime",
    "render",
]


def render(result, folder, *, plots="basic", lead=1, window=0, models=None):
    """从内存 Results 或 Results.load(...) 重画，曲线最多并排比较六个模型。"""
    if plots not in {"basic", "full"}:
        raise ValueError("plots 请使用 basic 或 full。")
    if not 1 <= lead <= result.truth.shape[1] or not 0 <= window < len(result.truth):
        raise ValueError("lead 或 window 超出范围。")
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    names = list(result.predictions) if models is None else list(models)
    if not names or set(names) - set(result.predictions):
        raise ValueError(f"请从已有模型中选择 {list(result.predictions)}。")
    selected = tuple(names)
    if len(names) > 6:
        names = result.scores.loc[names].nsmallest(6, "MAE").index.tolist()
    preds = {n: result.predictions[n] for n in names}
    y = result.truth
    target = result.settings["target"]
    main = result.scores.loc[names].MAE.idxmin()
    files = []

    def save(key, fig):
        path = folder / f"{key}.png"
        fig.savefig(path, dpi=160)
        files.append(path)
        fig.clear()

    view = dict(window=window, origin=result.origins[window], target=target, times=result.times)
    save("01_forecast", plot_forecast(y, preds, lead=lead, **view))
    save("02_window", plot_window(y, preds, **view))
    save("03_horizon", plot_horizon(y, preds))
    save("04_metrics", plot_metrics(y, preds))
    log = result.training[result.training.model.isin(names)]
    if not log.empty:
        save("05_loss", plot_loss(log, loss=result.settings.get("loss", "mse")))
    if main in result.future:
        save("06_future", plot_future(result.future[["time", "lead", *names]], target=target))
    save(
        "07_interval",
        plot_interval(
            y,
            preds[main],
            result.widths[main],
            name=main,
            target=target,
            level=result.settings["level"],
            lead=lead,
            times=result.times,
        ),
    )
    if "TimesFM" in selected and result.quantiles is not None:
        save(
            "timesfm_quantiles",
            plot_quantiles(result.settings["timesfm_history"], result.quantiles, [target]),
        )
    if plots == "full":
        if len(names) > 1:
            save("08_radar", plot_radar(y, preds))
        if np.std(y) > 0 and all(np.std(p) > 0 for p in preds.values()):
            save("09_taylor", plot_taylor(y, preds))
        save("10_scatter", plot_scatter(y, preds))
        save("11_residuals", plot_residuals(y, preds))
        save("12_error_map", plot_error_map(y, preds[main], name=main))
        tables = {name: result.explanations[name] for name in names if name in result.explanations}
        if tables:
            # 和原 lag_overview 一致，多模型对齐到相同的滞后步。
            importance = pd.DataFrame(
                {name: t.filter(regex="^lag:").abs().mean() for name, t in tables.items()}
            )
            lags = importance.mean(axis=1).nlargest(8).index
            palette = colors(preds)
            for name, table in tables.items():
                save(
                    f"13_contributions_{name}", plot_contributions(table, name, target=target, lags=lags)
                )
                save(f"14_lags_{name}", plot_lags(table, name, target=target, color=palette[name]))
                save(f"15_sensitivity_{name}", plot_sensitivity(table, name, target=target))
        seen = []
        for name in selected:
            graph = result.settings.get("graphs", {}).get(name)
            if graph and graph not in seen:
                seen.append(graph)
                features = result.settings["inputs"]
                save(f"16_adjacency_{name}", plot_adjacency(graph["adjacency"], features))
                if result.settings.get("params", {}).get(name, {}).get("method") != "complete":
                    save(f"17_relation_{name}", plot_relation_heatmap(features=features, **graph))
                    save(f"18_network_{name}", plot_feature_network(features=features, **graph))
                else:
                    save(f"18_network_{name}", plot_feature_network(graph["adjacency"], features))
            if name in result.shap_values:
                table = result.shap_values[name]
                save(f"19_shap_features_{name}", plot_shap_features(table))
                save(f"20_shap_lags_{name}", plot_shap_lags(table))
                save(f"21_shap_absolute_{name}", plot_shap_heatmap(table))
                save(f"22_shap_signed_{name}", plot_shap_heatmap(table, signed=True))
                save(f"23_shap_local_{name}", plot_shap_local(table))
                save(f"24_shap_beeswarm_{name}", plot_shap_beeswarm(table))
                save(f"25_shap_dependence_{name}", plot_shap_dependence(table))
                save(f"26_shap_summary_{name}", plot_shap_summary(table))
    return files
