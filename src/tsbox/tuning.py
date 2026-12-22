"""在验证集上搜索参数。只接触 Prepared.train、val 和训练段统计量。"""

import numpy as np
import pandas as pd

from .catalog import CLASSICAL, PRETRAINED, STATISTICAL, canonical, parse_model
from .experiment import fit_model, predict

SEARCHES = ("PSO", "GWO", "SCA", "RIME", "SA", "Bayes", "SSA", "HOA", "POA", "NGO", "IVY", "BKA")


def _sparrows(pos, score, rounds, rng):
    """麻雀搜索。统一以本轮开始时的位置更新发现者、跟随者及警戒者。"""
    count, dim = pos.shape
    order = score.argsort()
    rank = order.argsort()[:, None] + 1
    leaders = max(1, round(0.2 * count))
    best, worst = pos[order[0]], pos[order[-1]]
    if rng.random() < 0.8:
        discovery = pos * np.exp(-rank / (rounds * rng.uniform(1e-8, 1, (count, 1))))
    else:
        discovery = pos + rng.normal(size=(count, 1))
    signs = rng.choice([-1, 1], size=(count, dim))
    near = best + np.mean(np.abs(pos - best) * signs, axis=1, keepdims=True)
    far = rng.normal(size=(count, 1)) * np.exp((worst - pos) / rank**2)
    candidate = np.where(rank <= leaders, discovery, np.where(rank > count / 2, far, near))
    for i in rng.choice(count, leaders, replace=False):
        if score[i] > score.min():
            candidate[i] = best + rng.normal(size=dim) * np.abs(pos[i] - best)
        else:
            gap = max(score.max() - score[i], 1e-10)
            candidate[i] = pos[i] + rng.uniform(-1, 1) * np.abs(pos[i] - worst) / gap
    return candidate


def _candidates(method, evaluate, dimension, population, rounds, rng):
    # 在单位立方体内更新，避免不同参数的量纲影响步幅。
    pos = rng.random((population, dimension))
    score = np.array([evaluate(p) for p in pos])
    best_pos, best = pos.copy(), score.copy()
    velocity = rng.uniform(-0.1, 0.1, pos.shape)
    growth = pos.copy()
    visited, losses = [pos.copy()], [score.copy()]
    for step in range(1, rounds):
        progress = step / rounds
        leader = best_pos[best.argmin()]
        if method == "PSO":
            velocity = (
                (0.9 - 0.5 * progress) * velocity
                + 1.5 * rng.random(pos.shape) * (best_pos - pos)
                + 1.5 * rng.random(pos.shape) * (leader - pos)
            )
            candidate = pos + velocity.clip(-0.3, 0.3)
        elif method == "GWO":
            pack = best_pos[np.argsort(best)[:3], None, :]
            shape = (3, *pos.shape)
            a = 2 * (1 - progress) * rng.uniform(-1, 1, shape)
            distance = np.abs(2 * rng.random(shape) * pack - pos)
            candidate = (pack - a * distance).mean(0)
        elif method == "SCA":
            phase = rng.uniform(0, 2 * np.pi, pos.shape)
            direction = np.where(rng.random(pos.shape) < 0.5, np.sin(phase), np.cos(phase))
            candidate = pos + 2 * (1 - progress) * direction * np.abs(
                2 * rng.random(pos.shape) * leader - pos
            )
        elif method == "RIME":
            factor = rng.uniform(-1, 1) * np.cos(10 * np.pi * progress) * (1 - round(5 * progress) / 5)
            frost = leader + factor * rng.random(pos.shape)
            candidate = np.where(rng.random(pos.shape) < np.sqrt(progress), frost, pos)
            probability = score / max(np.linalg.norm(score), 1e-12)
            candidate = np.where(rng.random(pos.shape) < probability[:, None], leader, candidate)
        elif method == "SA":
            temperature = 0.3 * (1 - progress)
            candidate = pos + rng.normal(0, temperature, pos.shape)
        elif method == "SSA":
            candidate = _sparrows(best_pos, best, rounds, rng)
        elif method == "HOA":
            slope = np.tan(np.deg2rad(rng.integers(0, 51, (population, 1))))
            speed = 6 * np.exp(-3.5 * np.abs(slope + 0.05))
            factor = rng.integers(1, 3, (population, 1))
            candidate = pos + speed + rng.random(pos.shape) * (leader - factor * pos)
        elif method in {"POA", "NGO"}:
            # 双阶段方法在相邻轮交替探索和局部开发，保持相同的候选次数。
            if step % 2:
                idx = rng.integers(population, size=1 if method == "POA" else population)
                factor = rng.integers(1, 3, (population, 1))
                delta = np.where((score > score[idx])[:, None], pos[idx] - factor * pos, pos - pos[idx])
                scale = rng.random((population, 1) if method == "POA" else pos.shape)
                candidate = pos + scale * delta
            else:
                radius = 0.2 if method == "POA" else 0.02
                candidate = pos * (1 + radius * (1 - progress) * rng.uniform(-1, 1, pos.shape))
        elif method == "BKA":
            r = rng.random()
            if step % 2:
                step_size = 0.05 * np.exp(-2 * progress**2)
                attack = 1 + np.sin(r) if r > 0.9 else rng.uniform(-1, 1, pos.shape)
                candidate = pos * (1 + step_size * attack)
            else:
                peers = score[rng.integers(population, size=population)]
                direction = np.where(
                    (score < peers)[:, None], pos - leader, leader - 2 * np.cos(r) * pos
                )
                candidate = pos + rng.standard_cauchy((population, 1)) * direction
        elif method == "IVY":
            order = score.argsort()
            pos, score, growth = pos[order], score[order], growth[order]
            drift = np.abs(rng.normal(size=pos.shape)) * (np.roll(pos, -1, axis=0) - pos)
            noise = rng.normal(size=pos.shape) * growth
            local = score < score[0] * (1 + rng.random(population) / 2)
            candidate = np.where(
                local[:, None], pos + drift + noise, pos[0] * (rng.random((population, 1)) + noise)
            )
            growth *= rng.random((population, 1)) ** 2 * rng.normal(size=pos.shape)
        elif method == "Bayes":
            from sklearn.gaussian_process import GaussianProcessRegressor
            from sklearn.gaussian_process.kernels import Matern

            gp = GaussianProcessRegressor(
                kernel=Matern(length_scale=0.25, nu=2.5), normalize_y=True, alpha=1e-6, optimizer=None
            )
            gp.fit(np.concatenate(visited), np.concatenate(losses))
            pool = rng.random((max(256, 16 * population), dimension))
            mean, std = gp.predict(pool, return_std=True)
            candidate = pool[np.argsort(mean - 1.96 * std)[:population]]
        candidate = candidate.clip(0, 1)
        new = np.array([evaluate(p) for p in candidate])
        if method == "Bayes":
            visited.append(candidate)
            losses.append(new)
        if method == "IVY":
            scores = np.r_[score, new]
            survivors = scores.argsort()[:population]
            pos = np.vstack([pos, candidate])[survivors]
            growth = np.vstack([growth, candidate])[survivors]
            score = scores[survivors]
        elif method in {"RIME", "SA", "SSA", "HOA", "POA", "NGO", "BKA"}:
            accept = new < score
            if method == "SA":
                change = (new - score) / np.maximum(score, 1e-12)
                accept |= rng.random(population) < np.exp(-np.maximum(0, change) / temperature)
            pos[accept], score[accept] = candidate[accept], new[accept]
        else:
            pos, score = candidate, new
        update = score < best
        best_pos[update], best[update] = pos[update], score[update]


def tune(model, data, bounds, *, method="PSO", population=5, rounds=4, seed=2026, epochs=3):
    """返回最佳参数字典与搜索记录。data 由 prepare() 构造，bounds 例为 {'alpha': (0.01, 5.0)}。"""
    name, _ = parse_model(model)
    method = canonical(method, SEARCHES)
    if name in STATISTICAL + PRETRAINED:
        raise ValueError("请选择回归器或神经网络进行调参。")
    if name not in CLASSICAL and set(bounds) - {"lr", "dropout", "width"}:
        raise ValueError("神经网络可搜索 lr、dropout 和 width。")
    if population < 3 or rounds < 1 or epochs < 1 or not bounds:
        raise ValueError("搜索需给出参数范围，population 至少 3，rounds 和 epochs 为正。")
    limits = np.array(list(bounds.values()), dtype=float)
    if limits.shape != (len(bounds), 2) or not np.all(limits[:, 0] < limits[:, 1]):
        raise ValueError("参数范围请使用 (下限, 上限)，且下限小于上限。")
    if "width" in bounds and (bounds["width"][0] < 8 or any(w % 4 for w in bounds["width"])):
        raise ValueError("width 边界必须为不小于 8 的 4 的倍数。")
    if "n_kernels" in bounds and (
        bounds["n_kernels"][0] < 84 or any(k % 84 for k in bounds["n_kernels"])
    ):
        raise ValueError("n_kernels 边界应为 84 的正整数倍。")
    rows = []
    cache = {}
    integers = {
        "n_estimators",
        "max_depth",
        "min_samples_leaf",
        "min_samples_split",
        "num_leaves",
        "min_child_samples",
        "n_components",
        "n_groups",
    }

    def evaluate(unit):
        values = limits[:, 0] + unit * (limits[:, 1] - limits[:, 0])
        params = {}
        for key, value in zip(bounds, values):
            if key == "width":
                value = round(value / 4) * 4
            elif key == "n_kernels":
                value = round(value / 84) * 84
            elif key in integers:
                value = round(value)
            params[key] = value
        key = tuple(params.values())
        if key not in cache:
            options = {"params": params} if name in CLASSICAL else params
            predictor, _ = fit_model(model, data, epochs=epochs, seed=seed, **options)
            pred = data.restore(predict(predictor, data.val.x))
            cache[key] = np.abs(pred - data.observed(data.val)).mean()
        rows.append(dict(trial=len(rows) + 1, val_mae=cache[key], **params))
        return cache[key]

    _candidates(method, evaluate, len(bounds), population, rounds, np.random.default_rng(seed))
    table = pd.DataFrame(rows)
    table["best_mae"] = table.val_mae.cummin()
    winner = rows[table.val_mae.idxmin()]
    return {key: winner[key] for key in bounds}, table
