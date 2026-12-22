"""用验证集选择岭回归系数，记录选定模型在保留测试段上的误差。"""

from tsbox import demo_data, fit_model, point_metrics, predict, prepare, tune


def main():
    data = prepare(demo_data(480), seq_len=48, pred_len=6, stride=6)
    params, trials = tune("Ridge", data, {"alpha": (0.05, 8.0)}, method="PSO", population=4, rounds=2)
    print(trials[["trial", "alpha", "val_mae", "best_mae"]])
    model, _ = fit_model("Ridge", data, params=params)
    forecast = data.restore(predict(model, data.test.x))
    print("验证集选出的参数", params)
    print("测试段指标", point_metrics(data.observed(data.test), forecast))


if __name__ == "__main__":
    main()
