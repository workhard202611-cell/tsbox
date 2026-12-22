"""固定划分的时序分类。输入完整窗口，输出每条序列的类别。"""

from dataclasses import dataclass
from importlib import import_module

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, balanced_accuracy_score, precision_recall_fscore_support
from torch import nn

from .catalog import ENCODERS
from .classification_data import ClassData, prepare_classification
from .classifiers import CLASSIFIERS, ROCKET_MODELS, canonical_classifier, classifier_path, encoder
from .experiment import _train, predict
from .results import new_result_folder


@dataclass
class ClassificationResults:
    scores: pd.DataFrame
    predictions: pd.DataFrame
    training: pd.DataFrame
    classes: list[str]

    def save(self, folder, *, plots=True):
        folder = new_result_folder(folder)
        self.scores.to_csv(folder / "metrics.csv", encoding="utf-8-sig")
        self.predictions.to_csv(folder / "predictions.csv", index=False, encoding="utf-8-sig")
        if not self.training.empty:
            self.training.to_csv(folder / "training.csv", index=False, encoding="utf-8-sig")
        if plots:
            from .plots import plot_classification_radar, plot_confusion

            if len(self.scores) > 1:
                fig = plot_classification_radar(self.scores)
                fig.savefig(folder / "classification_radar.png", dpi=160)
                fig.clear()

            for name in self.scores.index:
                fig = plot_confusion(
                    self.predictions["truth"], self.predictions[name], self.classes, name
                )
                fig.savefig(folder / f"confusion_{name}.png", dpi=160)
                fig.clear()
        return folder


def classify(
    data="demo",
    models=("Stats-RF", "CNN1D"),
    *,
    epochs=6,
    batch_size=16,
    width=16,
    lr=0.001,
    patience=3,
    seed=2026,
    device="cpu",
    members=1,
    sample_rate=50000,
):
    """复用已划分的数据。InceptionTime 可用 members 设置独立训练的成员数。"""
    d = data if isinstance(data, ClassData) else prepare_classification(data)
    if min(epochs, batch_size, patience, members, lr) <= 0 or width < 4 or width % 4:
        raise ValueError("训练参数应为正，width 应为 4 的正整数倍。")
    if isinstance(models, str):
        models = [models]
    if not models:
        raise ValueError("请指定分类方法。")
    names = CLASSIFIERS if list(models) == ["all"] else [canonical_classifier(s) for s in models]
    classes = np.asarray(d.classes)
    y = d.test.y.numpy()
    predictions = {"truth": classes[y]}
    scores, history = [], []
    standardized = d.standardized() if any(n in ENCODERS + ROCKET_MODELS for n in names) else None
    for name in dict.fromkeys(names):
        if name in ENCODERS:
            batch = batch_size
            if name in ("TransformerEncoder", "TST") and d.train.x.size(1) > 1024:
                batch = min(batch, 2)
            votes = []
            for member in range(members if name == "InceptionTime" else 1):
                torch.manual_seed(seed + member)
                model = encoder(name, d.train.x.size(2), len(classes), width).to(device)
                log = _train(
                    model, standardized, batch, epochs, lr, patience, nn.CrossEntropyLoss(), device
                )
                history.extend((name, member + 1, *row) for row in log)
                logits = predict(model, standardized.test.x, batch)
                votes.append(torch.from_numpy(logits).softmax(1).numpy())
            pred = np.mean(votes, axis=0).argmax(1)
        else:
            module = import_module(classifier_path(name))
            est = module.build(seed)
            raw = standardized if name in ROCKET_MODELS else d
            threads = torch.get_num_threads()
            try:
                est.fit(module.features(raw.train.x, sample_rate), raw.train.y.numpy())
                pred = np.asarray(est.predict(module.features(raw.test.x, sample_rate)), dtype=int)
            finally:
                if threads != torch.get_num_threads():
                    torch.set_num_threads(threads)
        predictions[name] = classes[pred]
        precision, recall, f1, _ = precision_recall_fscore_support(
            y, pred, average="macro", zero_division=0
        )
        scores.append(
            dict(
                model=name,
                accuracy=accuracy_score(y, pred),
                balanced_accuracy=balanced_accuracy_score(y, pred),
                macro_precision=precision,
                macro_recall=recall,
                macro_f1=f1,
            )
        )
    log = pd.DataFrame(history, columns=["model", "member", "epoch", "train_loss", "val_loss"])
    return ClassificationResults(
        pd.DataFrame(scores).set_index("model"), pd.DataFrame(predictions), log, d.classes
    )
