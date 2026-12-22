# TSBox

**一个模型一个文件的 Python 时间序列实验库。** 从历史窗口预测未来、给完整序列分类，或把注意力和滤波模块接进自己的 PyTorch 网络。模型定义、训练逻辑、数据处理和绘图分开维护。

[模型索引](src/tsbox/models/README.md) · [插件参数表](src/tsbox/blocks/README.md) · [绘图函数](src/tsbox/plots/README.md) · [使用示例](examples/README.md) · [贡献指南](CONTRIBUTING.md) · [协作规则](AGENTS.md)

## 从任务找代码

| 想做的事 | 从这里开始 | 可以找到什么 |
| --- | --- | --- |
| 修改一个预测模型 | [模型文件索引](src/tsbox/models/README.md) | 66 个神经网络、7 个统计基线、18 个回归配置、5 个融合配方和 1 个 TimesFM 适配器。 |
| 给现有网络加一层 | [插件表](src/tsbox/blocks/README.md) | 39 个同形输入输出的模块，每个文件列出作用与默认参数。 |
| 接入实际数据 | [数据与切分](docs/data.md) | CSV、XLSX、内存序列、分类 NPZ 的格式与防泄漏规则。 |
| 设计对照实验 | [训练、调参与解释](docs/experiments.md) | 历史窗口、11 种分解、12 种参数搜索和逐步评估。 |
| 做分类和增量学习 | [分类器](src/tsbox/classifiers/README.md) · [增量训练](src/tsbox/continual.py) | 16 个分类方法和 SFT、ER、DER、DER++ 四种策略。 |
| 画图或重画结果 | [绘图接口](src/tsbox/plots/README.md) | 40 个返回 Matplotlib Figure 的函数，可直接保存为 PNG。 |

97 个预测配置包含网络变体和融合配方。`MODELS` 中的 96 个常规配置可以按名称选用，`PRETRAINED` 单列需本机权重的 TimesFM。任意 `+插件` 组合不重复计数。

## 在另一台设备上使用

建议使用 Python 3.11。当前依赖范围支持 Python 3.10 至 3.12。请在独立虚拟环境中从源码安装。

```bash
git clone https://github.com/workhard202611-cell/tsbox.git
cd tsbox
python -m venv .venv
```

Windows PowerShell 执行 `.\.venv\Scripts\Activate.ps1`，macOS 或 Linux 执行 `source .venv/bin/activate`。然后安装基础包。

```bash
python -m pip install -e .
python examples/blocks.py
```

`-e` 使解释器直接使用当前仓库的源码。更新时先保存本机修改，再执行 `git pull --ff-only`。如果 [pyproject.toml](pyproject.toml) 的依赖有变化，重新执行安装命令。请避免同时把旧版同名包目录加入 `PYTHONPATH`。

## 第一个对照实验

下面的 `demo` 在内存中生成小时序列。两次 GRU 实验共用训练段、验证段、预测目标和随机种子，可以直接比较加入 SE 的影响。

```python
from tsbox import run

result = run(
    "demo",
    models=["Naive", "Ridge", "GRU", "GRU+SE"],
    seq_len=48,
    pred_len=6,
    stride=6,
    epochs=2,
    width=16,
    seed=2026,
)
if result.failures:
    raise RuntimeError(result.failures)
print(result.scores.round(4))
print(result.by_step)
print(result.future)
```

把 `"demo"` 换为本地文件路径，并传 `time="timestamp"`、`target="power"` 和 `features=["wind_speed", "temperature"]` 即可指定列。时间步取决于实际采样频率。需要保存时调用 `result.save(plots="basic")`，默认写入本机 `results/` 下的新目录。

## 直接定位和组合

```python
import torch
from tsbox import block_path, classifier_path, make_block, make_model, model_path

print(model_path("GRU+SE"))          # tsbox.models.sequence.gru
print(block_path("SE"))              # tsbox.blocks.se
print(classifier_path("Stats-RF"))   # tsbox.classifiers.stats_rf

x = torch.randn(4, 48, 8)
gate = make_block("SE", channels=8, reduction=4)
net = make_model("GRU", seq_len=48, pred_len=6, channels=8)
assert gate(x).shape == x.shape
assert net(gate(x)).shape == (4, 6)
```

对应的两个文件是 [gru.py](src/tsbox/models/sequence/gru.py) 和 [se.py](src/tsbox/blocks/se.py)。输入统一为 `[批量,历史长度,通道数]`，目标列放在最后，单目标输出为 `[批量,预测步数]`。`+` 按从左到右的顺序处理模型输入。更多例子见 [examples](examples/README.md)。

## 可选依赖

基础安装即可使用上面两个例子。用 `python -m pip install -e ".[trees,rocket]"` 这样的命令安装所需组合。

| 安装选项 | 用途 |
| --- | --- |
| `.[trees]` | XGBoost、LightGBM，以及依赖它们的分类与融合配置。 |
| `.[reformer]` | Reformer 与 LSH 注意力。 |
| `.[rocket]` | MiniRocket、MultiRocketHydra 和本地 UCR/UEA 格式的分类序列。 |
| `.[shap]` | PyTorch 预测器的 SHAP 贡献分析。 |
| `.[timesfm]` | [TimesFM 3.0 本地适配器](src/tsbox/models/pretrained/README.md)，权重和配置文件另备。 |
| `.[full]` | 上述全部运行依赖。安装不会获取数据集或预训练权重。 |
| `.[dev]` | Ruff 和打包工具。维护者可安装 `.[full,dev]`。 |

## 仓库地图

```text
tsbox/
├── src/tsbox/
│   ├── models/        12 个预测分类，按公开名称定位实现
│   ├── blocks/        可串接的输入模块
│   ├── layers/        网络内部共享的层
│   ├── classifiers/   分类器与共享编码器入口
│   ├── io/            本地文件约定及外部结果读取
│   ├── plots/         Matplotlib 图形
│   └── *.py           数据、训练、评估、解释与导出
├── examples/          可独立修改的 Python 示例
├── tests/             合成数据回归测试与目录检查
├── docs/              数据、实验和迁移指南
├── licenses/          第三方许可证原文
└── .github/           变更模板与持续集成
```

| 入口 | 说明 |
| --- | --- |
| [`src/`](src/README.md) · [`src/tsbox/`](src/tsbox/README.md) | 包结构、每个公共文件的职责与调用顺序。 |
| [`examples/`](examples/README.md) · [`docs/`](docs/README.md) | 可直接改参数的代码，以及旧预制库的迁移表。 |
| [`tests/`](tests/README.md) · [`.github/`](.github/GUIDE.md) | 每类修改需要运行的测试和 Pull Request 检查。 |
| [`CONTRIBUTING.md`](CONTRIBUTING.md) · [`AGENTS.md`](AGENTS.md) | 分支协作、添加新模型、文件命名、输入输出和提交规则。 |
| [`pyproject.toml`](pyproject.toml) | 包名、Python 版本、依赖组和代码格式。 |
| [`.gitignore`](.gitignore) · [`.gitattributes`](.gitattributes) | 本地文件排除范围与跨平台换行规则。 |
| [`LICENSE`](LICENSE) · [`NOTICE.md`](NOTICE.md) · [`licenses/`](licenses/README.md) | 项目许可证、代码来源、第三方条款及适用范围。 |

请只提交源码、测试、文档和项目配置。实际数据、论文、模型参数、缓存与实验结果留在本机。合成示例用于验证接口，不能作为真实任务的精度结论。
