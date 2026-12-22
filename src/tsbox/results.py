"""预测结果和 CSV 的双向转换。重画结果图无需模型文件或重新训练。"""

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .metrics import interval_metrics, point_metrics, score_table


def new_result_folder(folder=None):
    folder = (
        Path(folder) if folder else Path("results") / pd.Timestamp.now().strftime("%Y%m%d_%H%M%S_%f")
    )
    if folder.exists() and (not folder.is_dir() or any(folder.iterdir())):
        raise FileExistsError(f"{folder} 非空，请使用新的输出目录。")
    folder.mkdir(parents=True, exist_ok=True)
    return folder


@dataclass
class Results:
    truth: np.ndarray
    predictions: dict[str, np.ndarray]
    origins: np.ndarray
    times: np.ndarray
    training: pd.DataFrame
    future: pd.DataFrame
    widths: pd.DataFrame
    settings: dict
    failures: dict = field(default_factory=dict)
    explanations: dict = field(default_factory=dict)
    quantiles: pd.DataFrame | None = None
    shap_values: dict = field(default_factory=dict)

    @property
    def scores(self):
        return score_table(self.truth, self.predictions)

    @property
    def by_step(self):
        return pd.DataFrame(
            [
                dict(model=name, lead=j + 1, **point_metrics(self.truth[:, j], p[:, j]))
                for name, p in self.predictions.items()
                for j in range(self.truth.shape[1])
            ]
        )

    @property
    def intervals(self):
        rows = {}
        for name, pred in self.predictions.items():
            w = self.widths[name].to_numpy()
            rows[name] = interval_metrics(self.truth, pred - w, pred + w, self.settings["level"])
        return pd.DataFrame.from_dict(rows, orient="index").rename_axis("model")

    @property
    def detail(self):
        n, h = self.truth.shape
        return pd.DataFrame(
            {
                "origin": np.repeat(self.origins, h),
                "lead": np.tile(np.arange(1, h + 1), n),
                "time": self.times.ravel(),
                "actual": self.truth.ravel(),
                **{name: pred.ravel() for name, pred in self.predictions.items()},
            }
        )

    def save(self, folder=None, *, plots="basic", lead=1, window=0):
        """新建结果目录，拒绝覆盖非空目录。"""
        if plots not in {"none", "basic", "full"}:
            raise ValueError("plots 请使用 none、basic 或 full。")
        if plots != "none" and not (1 <= lead <= self.truth.shape[1] and 0 <= window < len(self.truth)):
            raise ValueError("lead 或 window 超出范围。")
        folder = new_result_folder(folder)
        tables = {
            "metrics": self.scores.reset_index(),
            "predictions": self.detail,
            "by_step": self.by_step,
            "training": self.training,
            "future": self.future,
            "interval_widths": self.widths,
            "interval_metrics": self.intervals.reset_index(),
        }
        if self.quantiles is not None:
            tables["future_quantiles"] = self.quantiles
        if self.failures:
            tables["failed_models"] = pd.DataFrame(self.failures.items(), columns=["model", "reason"])
        for name, table in self.explanations.items():
            tables[f"explain_{name}"] = table
        for name, table in self.shap_values.items():
            from .shapley import summarize_shap

            tables[f"shap_{name}"] = table
            tables[f"shap_features_{name}"], tables[f"shap_lags_{name}"], _, _ = summarize_shap(table)
        for name, table in tables.items():
            table.to_csv(folder / f"{name}.csv", index=False, encoding="utf-8-sig")
        (folder / "settings.json").write_text(
            json.dumps(self.settings, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
        )
        if plots != "none":
            from .plots import render

            render(self, folder / "figures", plots=plots, lead=lead, window=window)
        return folder.resolve()

    @classmethod
    def load(cls, folder):
        folder = Path(folder)

        def read(name):
            return pd.read_csv(folder / f"{name}.csv", encoding="utf-8-sig")

        settings = json.loads((folder / "settings.json").read_text(encoding="utf-8"))
        df = read("predictions")
        h = settings["pred_len"]
        if len(df) % h or not np.array_equal(df["lead"], np.tile(np.arange(1, h + 1), len(df) // h)):
            raise ValueError("predictions.csv 缺行或行序异常，请恢复导出时的起报和提前步顺序。")
        predictions = {n: df[n].to_numpy().reshape(-1, h) for n in df.columns[4:]}
        failures = {}
        if (folder / "failed_models.csv").exists():
            failures = dict(read("failed_models").values)
        explanations = {
            n: read(f"explain_{n}") for n in predictions if (folder / f"explain_{n}.csv").exists()
        }
        return cls(
            df.actual.to_numpy().reshape(-1, h),
            predictions,
            df.origin.to_numpy()[::h],
            df.time.to_numpy().reshape(-1, h),
            read("training"),
            read("future"),
            read("interval_widths"),
            settings,
            failures,
            explanations,
            read("future_quantiles") if (folder / "future_quantiles.csv").exists() else None,
            {
                n: pd.read_csv(
                    folder / f"shap_{n}.csv",
                    encoding="utf-8-sig",
                    dtype={"feature": str},
                    keep_default_na=False,
                )
                for n in predictions
                if (folder / f"shap_{n}.csv").exists()
            },
        )
