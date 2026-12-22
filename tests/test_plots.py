"""检查独立图函数、MAT 结果读取和绘图边界。"""

import tempfile
import unittest
from io import BytesIO
from pathlib import Path

import matplotlib as mpl
import numpy as np
import pandas as pd
import torch
from matplotlib.figure import Figure
from scipy.io import savemat

from tsbox import Results, demo_data, prepare, run, tune
from tsbox.io.results import read_mtpredict
from tsbox.plots import (
    feature_stats,
    plot_contributions,
    plot_correlation,
    plot_decomposition,
    plot_forecast,
    plot_horizon,
    plot_importance,
    plot_loss,
    plot_metrics,
    plot_radar,
    plot_search,
    plot_sensitivity,
    plot_series,
    plot_training_window,
    render,
)


class PlotTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_original_forecast_style(self):
        y = np.arange(40).reshape(10, 4)
        preds = {"Naive": y - 1, "GRU": y + 2}
        dates = pd.date_range("2025-03-01", periods=13, freq="h")
        times = dates.to_numpy()[np.arange(10)[:, None] + np.arange(4)]
        before = mpl.rcParams["font.family"].copy()
        fig = plot_forecast(y, preds, times=times, window=2, lead=3, target="功率")
        self.assertEqual(len(fig.axes), 2)
        upper, lower = fig.axes
        self.assertEqual(upper.get_ylabel(), "功率")
        self.assertEqual(upper.get_legend_handles_labels()[1], ["Observed", "Persistence", "GRU"])
        self.assertEqual([line.get_color() for line in upper.lines], ["#172337", "#848c97", "#087f82"])
        self.assertEqual(upper.lines[1].get_linestyle(), "--")
        np.testing.assert_array_equal(upper.lines[0].get_ydata(), y[2])
        np.testing.assert_array_equal(lower.lines[0].get_ydata(), y[2:, 2])
        np.testing.assert_array_equal(lower.lines[0].get_xdata(), times[2:, 2])
        self.assertTrue(upper.spines["left"].get_visible())
        self.assertFalse(upper.spines["right"].get_visible())
        self.assertEqual(upper.title.get_fontweight(), "normal")
        self.assertEqual(before, mpl.rcParams["font.family"])
        axis = plot_horizon(y, preds).axes[0]
        self.assertEqual(axis.get_xlabel(), "Forecast step")
        self.assertEqual(axis.get_ylabel(), "MAE")
        self.assertEqual(axis.get_title(), "Mean absolute error by forecast horizon")
        np.testing.assert_array_equal(axis.get_xticks(), [1, 2, 3, 4])
        self.assertTrue(all(line.get_alpha() == 0.18 for line in axis.get_xgridlines()))

    def test_original_metric_and_loss_layouts(self):
        y = np.arange(24).reshape(6, 4)
        preds = {"Naive": y - 2, "Ridge": y + 1}
        radar = plot_radar(y, preds).axes[0]
        self.assertEqual(len(radar.patches), 5 + len(preds))
        self.assertTrue({"MAE", "RMSE", "R²", "MedAE", "P90 AE"} <= {t.get_text() for t in radar.texts})
        metrics = plot_metrics(y, preds).axes[0]
        self.assertEqual([t.get_text() for t in metrics.get_xticklabels()], ["MAE", "RMSE"])
        table = pd.DataFrame(
            {
                "model": ["GRU", "GRU", "CNN", "CNN"],
                "epoch": [1, 2, 1, 2],
                "train_loss": [4, 3, 3, 2],
                "val_loss": [4, 5, 3, 2],
            }
        )
        a, b = plot_loss(table).axes
        self.assertGreater(a.get_position().y0, b.get_position().y0)
        self.assertEqual(a.get_ylabel(), "MSE")
        self.assertEqual(a.get_legend_handles_labels()[1], ["Training", "Validation"])
        self.assertEqual(a.lines[-1].get_xdata()[0], 1)

    def test_history_and_contributions(self):
        frame = demo_data(216)
        data = prepare(frame, seq_len=24, pred_len=3)
        history, future, split = plot_training_window(data).axes[0].lines
        self.assertEqual(history.get_xdata()[-1], 0)
        self.assertEqual(future.get_xdata()[0], 1)
        self.assertEqual(split.get_xdata()[0], 0)
        np.testing.assert_array_equal(future.get_ydata(), data.observed(data.train)[0])
        result = run(frame, "Ridge", seq_len=24, pred_len=3, explain=12)
        table = result.explanations["Ridge"]
        unchanged = table.copy()
        top, heat, side, _ = plot_contributions(table, "Ridge", target="demand").axes
        np.testing.assert_allclose(top.lines[0].get_ydata(), table.prediction)
        values = np.asarray(heat.images[0].get_array())
        self.assertIn("Other lags (sum)", [t.get_text() for t in heat.get_yticklabels()])
        np.testing.assert_allclose(values.sum(0) + table.baseline, table.prediction, atol=1e-4)
        means = [bar.get_width() for bar in side.patches]
        ax = plot_importance(table, "Ridge", data).axes[0]
        np.testing.assert_allclose([bar.get_width() for bar in ax.patches], means)
        self.assertEqual(len(ax.child_axes), 1)
        self.assertGreater(len(ax.lines), 0)
        bars = plot_sensitivity(table, "Ridge").axes[0]
        self.assertEqual(bars.get_yticklabels()[0].get_text(), "0–3")
        pd.testing.assert_frame_equal(unchanged, table)

    def test_correlation_panels(self):
        train = prepare(demo_data(176), seq_len=16, pred_len=4).frame.iloc[:100]
        original = train.copy()
        layout = plot_correlation(train, target="demand")
        self.assertIn("VIF value", [ax.get_title() for ax in layout.axes])
        fig = plot_correlation(train, "pearson", distribution=True)
        self.assertEqual(len(fig.axes), len(train.columns) ** 2 + 2)
        self.assertIn("Centered value (signed log)", [ax.get_xlabel() for ax in fig.axes])
        self.assertIsInstance(plot_correlation(train[["demand"]]), Figure)
        pd.testing.assert_frame_equal(original, train)

    def test_full_and_reload(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = run(
                demo_data(160), ["Naive", "GRU+SE"], seq_len=16, pred_len=3, epochs=1, explain=4, lead=2
            )
            self.assertFalse(result.failures)
            folder = result.save(Path(tmp) / "结果", plots="none")
            restored = Results.load(folder)
            paths = render(restored, folder / "重画", plots="full", lead=2)
            self.assertEqual(len(paths), 18)
            self.assertTrue(all(p.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n" for p in paths))
            with self.assertRaises(ValueError):
                render(restored, folder, lead=4)

    def test_other_charts(self):
        data = prepare(demo_data(256), seq_len=24, pred_len=3)
        train = data.frame.iloc[: data.split[0]]
        self.assertEqual(feature_stats(train, "demand").shape, (2, 3))
        _, table = tune("Ridge", data, {"alpha": (0.01, 10)}, population=3, rounds=2)
        for fig in (
            plot_series(train, "demand"),
            plot_correlation(train),
            plot_decomposition(train.demand.to_numpy()),
            plot_search(table),
            plot_forecast([0, 1, 2], [0, 1, 3]),
        ):
            self.assertIsInstance(fig, Figure)
            buf = BytesIO()
            fig.savefig(buf, format="png", dpi=80)
            self.assertGreater(buf.tell(), 1200)
            fig.clear()

    def test_matlab_alignment(self):
        def file(y):
            buf = BytesIO()
            savemat(buf, {"data_Oriny_prey": {"test_y": y, "y_test_predict": y + 1}})
            buf.seek(0)
            return buf

        y = np.arange(30).reshape(10, 3)
        truth, predictions = read_mtpredict({"A": file(y), "B": file(y[:, -1:])})
        np.testing.assert_equal(truth, y[:, -1])
        np.testing.assert_equal(predictions["A"], y[:, -1] + 1)
        with self.assertRaisesRegex(ValueError, "不一致"):
            read_mtpredict({"A": file(y), "B": file(y[::-1])})
