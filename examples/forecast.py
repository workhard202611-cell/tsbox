"""比较持续性基线、岭回归、GRU 及加通道门控的 GRU。"""

from tsbox import run


def main():
    results = run(
        data="demo",
        models=["Naive", "Ridge", "GRU", "GRU+SE"],
        seq_len=48,
        pred_len=6,
        stride=6,
        width=16,
        epochs=2,
        seed=2026,
    )
    if results.failures:
        raise RuntimeError(results.failures)
    print(results.scores.round(4))
    print(results.by_step.head(6))
    print(results.future)
    print(results.save(plots="basic"))


if __name__ == "__main__":
    main()
