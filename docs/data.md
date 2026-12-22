# 数据与切分

[使用指南](README.md) · [预测输入](../src/tsbox/data.py) · [分类输入](../src/tsbox/classification_data.py)

## 预测表

一行代表一个采样时刻。时间列必须唯一、间隔固定。采样时间为日期时请使用可解析的日期字符串或 `DatetimeIndex`。其他列应可转换成数字。没有时间列时，按输入行顺序处理。下面是一份采用 15 分钟采样的字段示意。

| 列 | 含义 | 传参方式 |
| --- | --- | --- |
| `timestamp` | 采样时间 | `time="timestamp"` |
| `wind_speed`、`temperature` | 起报时已经观测到的历史变量 | `features=["wind_speed", "temperature"]` |
| `power` | 待预测功率，单位 MW | `target="power"` |

```python
from tsbox import run

results = run(
    "data/turbine.csv",
    models=["Naive", "SeasonalNaive", "Ridge", "GRU+RevIN+SE"],
    time="timestamp",
    target="power",
    features=["wind_speed", "temperature"],
    missing=[-99],
    seq_len=96,
    pred_len=16,
    stride=16,
    period=96,
)
print(results.failures)
print(results.scores)
```

这个采样频率下，96 步相当于一天，16 步相当于 4 小时。`stride` 决定两个起报窗口相隔多少行，`period` 指定季节朴素基线重复的周期。文件路径相对当前工作目录，也可以使用绝对路径。仓库没有打包上面的风机表。

- CSV 使用 UTF-8 编码，XLSX 可传 `sheet=0` 或表名。也可以传 `pandas.DataFrame`、`Series` 或一维数组，省略 `target` 默认使用最后一列。
- `features=[]` 只用目标历史，`features="all"` 选择训练段内有数值的列，传列表则按指定顺序使用协变量。目标历史始终保留在最后一列，无需重复加入。请主动排除未来实测值、后验标签及基于整段数据计算的特征。
- `calendar=True` 要求日期时间索引，为历史增加日内和年内周期编码。请先按实际采样频率补齐时间行。长间断应保留为空值，避免把间断两侧的记录当成连续观测。

## 划分和尺度

1. [prepare](../src/tsbox/data.py) 按时间排序，默认前 70% 用于训练，随后 10% 用于验证，余下 20% 用于测试。训练段至少容纳一段历史和一段标签，验证与测试段分别至少容纳一段标签。
2. 均值、标准差、特征筛选和构图仅使用训练段。可用上一段已知历史作为下一段输入。每个窗口的全部预测标签都落在其所属划分内。
3. 输入至多向前沿用 4 个采样点。标签不填补，含缺失标签或不完整输入的窗口被排除。末尾窗口有长缺口时请查看 `settings["future_warning"]`。
4. 构造后的 `data.train.x` 为 `[N,T,C]`，`data.train.y` 为 `[N,H]`。`predict` 返回标准化尺度，手工调用可用 `data.restore(...)` 还原。`run` 的 `truth`、`predictions` 和 `future` 已还原为实际单位。
5. 滞后、分解和标准化的方向容易引入未来信息。修改这些步骤时，请运行 [数据测试](../tests/test_data.py) 和 [特征测试](../tests/test_features.py)。

## 分类序列

```python
from tsbox import classify, prepare_classification

data = prepare_classification("data/machines.npz", layout="NTC")
report = classify(data, models=["Dummy", "Stats-RF", "CNN1D"], epochs=4)
print(report.scores)
```

NPZ 需要六个数组，分别为 `X_train`、`y_train`、`X_val`、`y_val`、`X_test`、`y_test`。`NTC` 表示样本、时间、通道，`NCT` 表示样本、通道、时间。每条序列一个类别，类别用数字或普通字符串数组，禁止对象数组。划分间的时间长度和通道数须一致，数值有限。训练集至少两类，验证与测试不能出现训练集之外的类别。

## 本机别名与权重

[数据路径约定](../src/tsbox/io/paths.py) 默认以当前目录的 `data/` 为根，可以将环境变量 `TSBOX_DATA_DIR` 指向其他位置。显式文件路径不受这个变量影响。

| 别名 | 根目录下的文件 | 要求 |
| --- | --- | --- |
| `demo` | 无 | 在内存中生成合成样本，预测和分类示例都支持。 |
| `wind`、`solar` | `wind.xlsx`、`solar.xlsx` | 默认目标 `Power (MW)`，时间 `Time(year-month-day h:m:s)`，缺失标记 -99。光伏数据还会检查相对湿度并截断负辐照度。 |
| `pv` | `pv.xlsx` | 默认目标 `PV_output`。 |
| `GunPoint`、`ECG200`、`Coffee`、`BasicMotions`、`Epilepsy`、`NATOPS` | `archives/名称/名称_TRAIN.ts` 和 `名称_TEST.ts` | 需 `.[rocket]`。从原始训练序列分层抽取验证集，保留原测试集。 |
| `jnu` | `jnu.npz` | 使用 NTC 排列。 |
| `jnu600`、`jnu800`、`jnu1000`、`jnu600-standard` | 与别名同名的 `.npz` 文件 | 使用 NCT 排列。 |

[TimesFM](../src/tsbox/models/pretrained/README.md) 使用独立的 `TSBOX_TIMESFM_DIR` 或 `checkpoint`。真实数据、权重、结果文件夹与环境变量都不需要提交到 Git。
