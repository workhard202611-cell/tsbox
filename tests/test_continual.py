"""检查类别分阶段学习、回放容量和任务准确率矩阵。"""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from tsbox.classification import prepare_classification
from tsbox.continual import STRATEGIES, incremental


class IncrementalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_sequential_tasks(self):
        data = prepare_classification("demo", max_timepoints=24, limit_per_class=5)
        result = incremental(data, strategies=STRATEGIES, width=8, batch_size=4, epochs=2, memory=5)
        self.assertEqual(len(result.stages), 2 * len(STRATEGIES))
        for method, matrix in result.accuracy.items():
            self.assertTrue(np.isnan(matrix[0, 1]))
            self.assertTrue(np.isfinite(matrix[1]).all())
            self.assertAlmostEqual(
                result.stages.query("strategy == @method").iloc[-1].forgetting,
                max(0, matrix[0, 0] - matrix[1, 0]),
            )
            self.assertLessEqual(result.stages.memory_size.max(), 5)
        with tempfile.TemporaryDirectory() as tmp:
            result.save(tmp)
            self.assertTrue((Path(tmp) / "accuracy_DER++.png").is_file())
            self.assertTrue((Path(tmp) / "incremental_comparison.png").is_file())

    def test_later_classes_cannot_change_stage_one(self):
        data = prepare_classification("demo", max_timepoints=23, limit_per_class=3)

        def run():
            return incremental(data, strategies=["ER"], model="TST", width=8, epochs=1).accuracy["ER"][
                0, 0
            ]

        a = run()
        for split in (data.train, data.val, data.test):
            split.x[split.y >= 2] += 10000
        self.assertEqual(a, run())
        with self.assertRaises(ValueError):
            incremental(data, classes_per_task=3)
