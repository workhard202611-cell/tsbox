"""按类别递增的时序分类实验。复用本库编码器，按任务结束时的模型构造回放缓存。"""

# TSCIL-inspired strategies adapted for this training loop (licenses/TSCIL.txt).
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from .catalog import ENCODERS, canonical
from .classification_data import ClassData, prepare_classification
from .classifiers import encoder
from .experiment import predict
from .results import new_result_folder

STRATEGIES = ("SFT", "ER", "DER", "DER++")


@dataclass
class IncrementalResults:
    stages: pd.DataFrame
    accuracy: dict

    def save(self, folder, *, plots=True):
        folder = new_result_folder(folder)
        self.stages.to_csv(folder / "stages.csv", encoding="utf-8-sig", index=False)
        for name, matrix in self.accuracy.items():
            ids = range(1, len(matrix) + 1)
            pd.DataFrame(matrix, index=ids, columns=ids).to_csv(
                folder / f"accuracy_{name}.csv", index_label="stage"
            )
            if plots:
                from .plots import plot_accuracy_matrix

                fig = plot_accuracy_matrix(matrix, name)
                fig.savefig(folder / f"accuracy_{name}.png", dpi=160)
                fig.clear()
        if plots and len(self.accuracy) > 1:
            from .plots import plot_incremental_comparison

            fig = plot_incremental_comparison(self.stages)
            fig.savefig(folder / "incremental_comparison.png", dpi=160)
            fig.clear()
        return folder


def _train_stage(net, train, val, end, buffer, method, rng, batch, epochs, lr, device):
    optimizer = torch.optim.Adam(net.parameters(), lr=lr)
    best = np.inf
    for _ in range(epochs):
        net.train()
        for x, y in train:
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(net(x.to(device))[:, :end], y.to(device))
            if buffer:
                ids = rng.choice(len(buffer), size=min(batch, len(buffer)), replace=False)
                bx, by, logits = (torch.stack(t).to(device) for t in zip(*(buffer[i] for i in ids)))
                replay = net(bx)[:, :end]
                if method == "ER":
                    loss = loss + F.cross_entropy(replay, by)
                else:
                    loss = loss + 0.5 * F.mse_loss(replay, logits[:, :end])
                    if method == "DER++":
                        loss = loss + 0.5 * F.cross_entropy(replay, by)
            if not torch.isfinite(loss):
                raise ValueError("增量训练损失非有限。")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0, error_if_nonfinite=True)
            optimizer.step()
        x, y = val
        logits = torch.from_numpy(predict(net, x, batch))
        score = F.cross_entropy(logits[:, :end], y).item()
        if score < best:
            best = score
            weights = {key: t.detach().cpu().clone() for key, t in net.state_dict().items()}
    net.load_state_dict(weights)


def incremental(
    data="demo",
    strategies=STRATEGIES,
    *,
    model="CNN1D",
    classes_per_task=2,
    memory=64,
    seed=2026,
    width=16,
    epochs=6,
    lr=0.001,
    batch_size=16,
    device="cpu",
):
    """每次加入连续的若干类，回放缓存仅从已完成任务的训练样本中蓄水池采样。"""
    d = data if isinstance(data, ClassData) else prepare_classification(data)
    n, k = len(d.classes), classes_per_task
    if k < 2 or n % k or k >= n:
        raise ValueError("需至少两个任务，每任务至少 2 类，且类别总数能被 classes_per_task 整除。")
    if min(memory, epochs, lr, batch_size) <= 0 or width < 4 or width % 4:
        raise ValueError("训练参数和缓存容量需为正，width 为 4 的正整数倍。")
    model = canonical(model, ENCODERS)
    if model in ("TST", "TransformerEncoder") and d.train.x.size(1) > 1024:
        batch_size = min(batch_size, 2)
    if isinstance(strategies, str):
        strategies = [strategies]
    methods = dict.fromkeys(canonical(s, STRATEGIES) for s in strategies)
    if not methods:
        raise ValueError("请指定增量策略。")
    d = d.standardized(d.train.y < k)
    rows, matrices = [], {}
    for method in methods:
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        net = encoder(model, d.train.x.size(-1), n, width).to(device)
        buffer, seen = [], 0
        matrix = np.full((n // k, n // k), np.nan)
        for stage in range(n // k):
            start, end = stage * k, (stage + 1) * k
            parts = []
            for s in (d.train, d.val, d.test):
                mask = (s.y >= start) & (s.y < end)
                if not mask.any():
                    raise ValueError(f"第 {stage + 1} 个任务缺少训练、验证或测试样本。")
                parts.append((s.x[mask], s.y[mask]))
            (x, y), val, _ = parts
            train = DataLoader(TensorDataset(x, y), batch_size=batch_size, shuffle=True)
            _train_stage(net, train, val, end, buffer, method, rng, batch_size, epochs, lr, device)
            if method != "SFT":
                logits = torch.from_numpy(predict(net, x, batch_size))
                logits[:, end:] = 0
                for i in range(len(y)):
                    seen += 1
                    slot = seen - 1 if seen <= memory else rng.integers(seen)
                    if slot < memory:
                        entry = (x[i].clone(), y[i].clone(), logits[i].clone())
                        if slot == len(buffer):
                            buffer.append(entry)
                        else:
                            buffer[slot] = entry
            mask = d.test.y < end
            pred = predict(net, d.test.x[mask], batch_size)[:, :end].argmax(1)
            truth = d.test.y[mask].numpy()
            for j in range(stage + 1):
                ok = truth // k == j
                matrix[stage, j] = 100 * np.mean(pred[ok] == truth[ok])
            old = matrix[stage, :stage]
            rows.append(
                dict(
                    strategy=method,
                    stage=stage + 1,
                    new_classes=" / ".join(d.classes[start:end]),
                    mean_accuracy=matrix[stage, : stage + 1].mean(),
                    forgetting=(np.nanmax(matrix[: stage + 1, :stage], axis=0) - old).mean()
                    if stage
                    else np.nan,
                    backward_transfer=(old - np.diag(matrix)[:stage]).mean() if stage else np.nan,
                    memory_size=len(buffer),
                )
            )
        matrices[method] = matrix
    return IncrementalResults(pd.DataFrame(rows), matrices)
