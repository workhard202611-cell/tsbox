"""对整段序列进行分类，再比较顺序微调和经验回放。"""

from tsbox import classify, incremental, prepare_classification


def main():
    data = prepare_classification("demo", limit_per_class=8)
    result = classify(data, ["Dummy", "Stats-RF", "CNN1D"], epochs=2, width=8)
    print(result.scores.round(3))
    stages = incremental(
        data, strategies=["SFT", "ER"], classes_per_task=2, memory=12, epochs=2, width=8
    )
    print(stages.stages[["strategy", "stage", "mean_accuracy", "memory_size"]])


if __name__ == "__main__":
    main()
