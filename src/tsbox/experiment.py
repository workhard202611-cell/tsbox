"""单模型训练、批量比较、验证集校准和样本外预测。"""

import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .catalog import BLENDS, CLASSICAL, GRAPH_MODELS, MODELS, parse_model
from .classical import fit_classical
from .data import prepare
from .metrics import QuantileLoss
from .models.pretrained.timesfm import TimesFM
from .neural import make_model
from .results import Results

# 控制部分结构在长窗口上的峰值内存。预测与训练用同一上限。
_LIMITS = {
    "MambaSimple": 16,
    "TemporalFusionTransformer": 16,
    "MultiPatchFormer": 32,
    "Reformer": 32,
    "Koopa": 32,
    "TimesNet": 32,
    "FiLM": 16,
    "WPMixer": 32,
    "SCINet": 32,
    "Crossformer": 32,
}


def _epoch(net, loader, loss_fn, device, optimizer=None):
    net.train(optimizer is not None)
    total = 0.0
    with torch.set_grad_enabled(optimizer is not None):
        for x, y in loader:
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(net(x.to(device)), y.to(device))
            if not torch.isfinite(loss):
                raise ValueError("损失非有限，请检查数据或调低学习率。")
            if optimizer is not None:
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), max_norm=5.0, error_if_nonfinite=True)
                optimizer.step()
            total += loss.item() * len(x)
    return total / len(loader.dataset)


def _train(net, data, batch, epochs, lr, patience, loss_fn, device):
    train = DataLoader(TensorDataset(data.train.x, data.train.y), batch_size=batch, shuffle=True)
    val = DataLoader(TensorDataset(data.val.x, data.val.y), batch_size=batch)
    optimizer = torch.optim.Adam(net.parameters(), lr=lr)
    best, history = np.inf, []
    for epoch in range(1, epochs + 1):
        tr = _epoch(net, train, loss_fn, device, optimizer)
        va = _epoch(net, val, loss_fn, device)
        history.append((epoch, tr, va))
        if va < best:
            best, best_epoch = va, epoch
            weights = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        elif epoch - best_epoch >= patience:
            break
    net.load_state_dict(weights)
    net.eval()
    return history


@torch.no_grad()
def predict(model, x, batch_size=64):
    """对标准化的历史窗口预测，返回同一尺度的二维 NumPy 数组。"""
    if isinstance(model, nn.Module):
        device = next(model.parameters()).device
        model.eval()
        batch_size = min(batch_size, _LIMITS.get(getattr(model, "name", None), batch_size))
        x = torch.as_tensor(x, dtype=torch.float32)
        out = torch.cat([model(chunk.to(device)).cpu() for chunk in x.split(batch_size)]).numpy()
    else:
        out = model.predict(x)
    if not np.isfinite(out).all():
        raise ValueError("模型输出了非有限数值。")
    return out


class Blend:
    """每个提前步在验证段拟合一个凸组合，最小化两路预测融合后的平方误差。"""

    def __init__(self, net, reg, data, batch):
        self.net, self.reg, self.batch = net, reg, batch
        a = data.restore(predict(net, data.val.x, batch))
        b = data.restore(predict(reg, data.val.x))
        diff = a - b
        numerator = ((data.observed(data.val) - b) * diff).sum(0)
        denominator = (diff**2).sum(0)
        self.weight = np.divide(
            numerator, denominator, out=np.full_like(numerator, 0.5), where=denominator > 1e-12
        ).clip(0, 1)

    def predict(self, x):
        a = predict(self.net, x, self.batch)
        b = self.reg.predict(x)
        return self.weight * a + (1 - self.weight) * b


def fit_model(
    spec,
    data,
    *,
    batch_size=64,
    epochs=6,
    patience=3,
    lr=0.001,
    width=32,
    dropout=0.1,
    seed=2026,
    period=None,
    loss="mse",
    quantile=0.5,
    device="cpu",
    params=None,
):
    """拟合一个模型，返回可继续使用的预测器及 (轮次, 训练损失, 验证损失) 记录。data 由 prepare 构造。"""
    name, blocks = parse_model(spec)
    if min(epochs, batch_size, patience, lr) <= 0 or not 0 <= dropout < 1:
        raise ValueError("epochs、batch_size、patience、lr 应为正，dropout 在 [0,1) 之间。")
    if loss not in {"mse", "mae", "huber", "quantile"}:
        raise ValueError("loss 仅支持 mse、mae、huber 和 quantile。")
    params = params or {}
    device = torch.device(device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("当前 PyTorch 未检测到可用 CUDA，请使用 cpu。")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    train = data.train
    if name == "TimesFM":
        if set(params) - {"checkpoint"}:
            raise ValueError("TimesFM 仅接受 checkpoint 本地权重目录。")
        batch = min(batch_size, 2 if device.type == "cpu" else 8)
        return TimesFM(train.y.size(1), batch_size=batch, device=device, **params), []
    if name in CLASSICAL:
        model = fit_classical(
            name, train.x, train.y, train_series=data.train_series, period=period, seed=seed, **params
        )
        return model, []
    uses_graph = name in GRAPH_MODELS or "GCN" in blocks
    if params and name not in BLENDS and not uses_graph:
        raise ValueError("params 可用于回归器、融合和构图参数，其他网络请直接设置 width、lr 等参数。")
    batch = min(batch_size, _LIMITS.get(name, batch_size))
    neural, regressor = BLENDS.get(name, (spec, None))
    model = make_model(
        neural,
        train.x.size(1),
        train.y.size(1),
        train.x.size(2),
        width=width,
        dropout=dropout,
        device=device,
        train_x=train.x,
        graph=params if uses_graph else None,
        graph_x=data.graph_x,
    )
    loss_fn = (
        QuantileLoss(quantile)
        if loss == "quantile"
        else {"mse": nn.MSELoss, "mae": nn.L1Loss, "huber": nn.HuberLoss}[loss]()
    )
    history = _train(model, data, batch, epochs, lr, patience, loss_fn, device)
    if regressor:
        reg = fit_classical(regressor, train.x, train.y, seed=seed, **params)
        model = Blend(model, reg, data, batch)
    return model, history


def run(
    data="demo",
    models=("Naive", "DLinear", "GRU", "GRU+SE"),
    *,
    target=None,
    time=None,
    features="all",
    seq_len=96,
    pred_len=8,
    stride=1,
    train_ratio=0.7,
    val_ratio=0.1,
    missing=(),
    sheet=0,
    calendar=False,
    period=None,
    epochs=6,
    batch_size=64,
    patience=3,
    lr=0.001,
    width=32,
    dropout=0.1,
    loss="mse",
    quantile=0.5,
    level=0.9,
    seed=2026,
    device="cpu",
    params=None,
    explain=0,
    shap=0,
    shap_nsamples=100,
    lead=1,
    reduction=None,
    components=2,
    decomposition=None,
    modes=3,
    verbose=False,
):
    """运行一个或多个模型。返回 Results，调用结果的 save() 导出 CSV 和图。"""
    if not 0 < level < 1:
        raise ValueError("区间水平 level 应在 (0,1) 之间。")
    if not 1 <= lead <= pred_len or min(explain, shap) < 0 or shap_nsamples < 1:
        raise ValueError("lead 需在 1 到 pred_len 之间，解释窗口数不能为负，shap_nsamples 需为正。")
    models = [models] if isinstance(models, str) else list(models)
    if models == ["all"]:
        models = MODELS
    specs = {}
    for spec in models:
        name, blocks = parse_model(spec)
        specs["+".join([name, *blocks])] = name
    if not specs:
        raise ValueError("至少选择一个模型。")
    if shap and not any(
        n not in CLASSICAL and n not in BLENDS and n != "TimesFM" for n in specs.values()
    ):
        raise ValueError("shap 至少需要一个独立的 PyTorch 预测器，其他预测器可使用 explain 参数。")
    params = params or {}
    if set(params) - set(specs):
        raise ValueError("params 请以已选择的规范模型名为键，例如 {'Ridge': {'alpha': 0.1}}。")
    d = prepare(
        data,
        target=target,
        time=time,
        features=features,
        seq_len=seq_len,
        pred_len=pred_len,
        stride=stride,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        missing=missing,
        sheet=sheet,
        calendar=calendar,
        reduction=reduction,
        components=components,
        decomposition=decomposition,
        modes=modes,
        seed=seed,
    )
    settings = dict(
        source=str(data) if isinstance(data, (str, Path)) else "in-memory",
        target=d.frame.columns[-1],
        time=d.frame.index.name,
        columns=d.frame.columns.tolist(),
        seq_len=seq_len,
        pred_len=pred_len,
        stride=stride,
        period=period,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        split=d.split,
        windows=[len(s.x) for s in (d.train, d.val, d.test)],
        missing=list(d.missing),
        sheet=sheet,
        calendar=calendar,
        models=list(specs),
        seed=seed,
        epochs=epochs,
        patience=patience,
        batch_size=batch_size,
        lr=lr,
        width=width,
        dropout=dropout,
        device=str(device),
        params=params,
        loss=loss,
        quantile=quantile,
        level=level,
        explain=explain,
        shap=shap,
        shap_nsamples=shap_nsamples,
        lead=lead,
        inputs=d.inputs,
        reduction=reduction,
        components=components,
        decomposition=decomposition,
        modes=modes,
    )
    if verbose:
        print(
            f"目标 {settings['target']}  |  输入 {len(d.inputs)} 列  |  训练/验证/测试窗口 {settings['windows']}"
        )
    predictions, widths, future, failures, explanations, logs = {}, {}, {}, {}, {}, []
    quantiles = None
    shap_values = {}
    can_forecast = bool(torch.isfinite(d.latest).all())
    if not can_forecast:
        missing_inputs = [
            name for name, ok in zip(d.inputs, torch.isfinite(d.latest).all((0, 1))) if not ok
        ]
        settings["future_warning"] = f"末尾历史窗口存在长缺口，未生成下一段预测。缺失列 {missing_inputs}"
    for spec in specs:
        try:
            model, history = fit_model(
                spec,
                d,
                batch_size=batch_size,
                epochs=epochs,
                patience=patience,
                lr=lr,
                width=width,
                dropout=dropout,
                seed=seed,
                period=period,
                loss=loss,
                quantile=quantile,
                device=device,
                params=params.get(spec, {}),
            )
            val = d.restore(predict(model, d.val.x, batch_size))
            test = d.restore(predict(model, d.test.x, batch_size))
            if can_forecast and isinstance(model, TimesFM):
                q = d.restore(model.predict_quantiles(d.latest)[0])
                next_values = q[:, 4]
            elif can_forecast:
                next_values = d.restore(predict(model, d.latest, batch_size))[0]
            if explain:
                from .explain import explain_history

                explanations[spec] = explain_history(
                    model, d, samples=explain, lead=lead, batch_size=batch_size, seed=seed
                )
            if shap and isinstance(model, nn.Module):
                from .shapley import explain_shap

                shap_values[spec] = explain_shap(
                    model, d, samples=shap, lead=lead, nsamples=shap_nsamples, seed=seed
                )
            # 每个提前步独立使用验证集绝对残差的经验分位数，无需看测试标签。
            widths[spec] = np.quantile(np.abs(val - d.observed(d.val)), level, axis=0, method="higher")
            predictions[spec] = test
            if getattr(model, "graph", None) is not None:
                adjacency, relation = model.graph
                settings.setdefault("graphs", {})[spec] = {
                    "adjacency": adjacency.tolist(),
                    "relation": relation.tolist(),
                }
            if isinstance(model, Blend):
                settings.setdefault("blend_weights", {})[spec] = {
                    BLENDS[spec][0]: model.weight.tolist(),
                    BLENDS[spec][1]: (1 - model.weight).tolist(),
                }
            if can_forecast:
                future[spec] = next_values
                if isinstance(model, TimesFM):
                    settings["timesfm_history"] = d.restore(d.latest[0, :, -1]).tolist()
                    quantiles = pd.DataFrame(q, columns=[f"p{p}" for p in range(10, 100, 10)])
                    quantiles.insert(0, "time", d.future_index)
                    quantiles.insert(0, "lead", np.arange(1, pred_len + 1))
            logs.extend((spec, *row) for row in history)
            if verbose:
                print(
                    f"完成 {spec}"
                    + (f"  验证最优第 {min(history, key=lambda r: r[2])[0]} 轮" if history else ""),
                    flush=True,
                )
            del model
        except (
            ValueError,
            RuntimeError,
            ImportError,
            AssertionError,
            IndexError,
            np.linalg.LinAlgError,
        ) as exc:
            if len(specs) == 1:
                raise
            failures[spec] = f"{type(exc).__name__}: {exc}"
            if verbose:
                print(f"失败 {spec}  {failures[spec]}", flush=True)
    if not predictions:
        raise RuntimeError(f"所有模型都未成功运行 {failures}")
    starts = d.test.starts
    times = d.frame.index.to_numpy()[starts[:, None] + np.arange(pred_len)]
    steps = np.arange(1, pred_len + 1)
    future_table = pd.DataFrame({"lead": steps, "time": d.future_index, **future})
    return Results(
        d.observed(d.test),
        predictions,
        d.frame.index.to_numpy()[starts - 1],
        times,
        pd.DataFrame(logs, columns=["model", "epoch", "train_loss", "val_loss"]),
        future_table,
        pd.DataFrame({"lead": steps, **widths}),
        settings,
        failures,
        explanations,
        quantiles,
        shap_values,
    )
