# 参与维护

[项目首页](README.md) · [协作规则](AGENTS.md) · [源码地图](src/tsbox/README.md) · [测试地图](tests/README.md)

## 第一次贡献

使用 Python 3.11 独立环境。仓库成员可以直接推送自己的分支，其他贡献者可先在 GitHub 创建 Fork，再把下方克隆地址换成自己的仓库。以下命令从空工作区开始。

```bash
git clone https://github.com/workhard202611-cell/tsbox.git
cd tsbox
python -m pip install -e ".[dev]"
git switch -c feature/new-forecast
```

如果已克隆，从干净的主分支执行 `git pull --ff-only` 后再建立分支。需要完整测试覆盖时安装 `python -m pip install -e ".[full,dev]"`。提交只解决一个可验证的问题。先写能复现问题的测试，再修改实现。

## 新增一个预测模型

1. 在 [模型目录](src/tsbox/models/README.md) 选择家族。以下以直接接收 `[B,T,C]` 的 `hybrid` 为例。公开名假设为 `LastLinear`，文件路径即 `src/tsbox/models/hybrid/lastlinear.py`。
2. 参照现有 [MLP](src/tsbox/models/hybrid/mlp.py) 实现 `Model`。下面的最小结构只读取末列目标历史。它用于说明接口，仓库中没有注册此名称。

```python
"""从目标历史直接回归未来各步。"""

from torch import nn


class Model(nn.Module):
    def __init__(self, channels, width, horizon, dropout, length):
        super().__init__()
        self.head = nn.Linear(length, horizon)

    def forward(self, x):
        return self.head(x[:, :, -1])
```

3. 把 `"LastLinear"` 加到 [catalog.py](src/tsbox/catalog.py) 的 `FAMILIES["hybrid"]`。注册表据此计算规范模块路径。不要在公共训练循环中新增该模型的专属分支。
4. 更新所在目录的 README、[模型索引](src/tsbox/models/README.md) 和首页数量。说明方法、限制、参考来源和可选依赖。
5. 至少验证 `[1,24,1] → [1,1]`、`[4,48,3] → [4,6]`、有限梯度和一次完整训练。通过 `make_model("LastLinear+SE", ...)` 检查插件组合。

其他模型应匹配所在家族的接口，避免重复搭建训练框架。

| 类型 | 参考文件 | 接口 |
| --- | --- | --- |
| 多输入时间序列网络 | [lightts.py](src/tsbox/models/linear/lightts.py) | `Model(configs)`，需要专属配置时加 `build(cfg, train_x=None)`。 |
| 统计基线 | [drift.py](src/tsbox/models/statistical/drift.py) | `Model(Baseline)` 实现 `forecast(y)`。 |
| 展平窗口回归 | [ridge.py](src/tsbox/models/regression/ridge.py) | `build(seed, **params)` 返回估计器。 |
| 窗口特征回归 | [stats_ridge.py](src/tsbox/models/window/stats_ridge.py) | 返回估计器与同一套训练、推理特征变换。 |
| 融合配方 | [mlp_rf.py](src/tsbox/models/ensemble/mlp_rf.py) | `COMPONENTS` 为一个神经网络名和一个回归器名，权重由验证集估计。 |
| 分类器 | [stats_rf.py](src/tsbox/classifiers/stats_rf.py) | 实现 `features` 和 `build`，在 [分类注册表](src/tsbox/classifiers/__init__.py) 中登记。 |

## 新增插件或图形

**插件**　参照 [se.py](src/tsbox/blocks/se.py) 编写 `nn.Module`。构造方法接收 `channels`，其余参数有默认值。模块必须保持 `[B,T,C]`，不得在当前设备以外创建掩码。将类加入 [BLOCKS](src/tsbox/blocks/__init__.py)，更新 [参数表](src/tsbox/blocks/README.md)。声称因果的模块还要测试改动后半段不影响前半段。

**绘图**　选择 [plots](src/tsbox/plots/README.md) 内最接近的文件，复用公共样式。图函数接收数组或表，返回 Matplotlib Figure，不在函数内弹窗、下载资源或写固定文件。将公开函数导出，并测试极短序列、常量或单模型等适用边界。

**目录和说明**　每个 Python 文件开头写一句有效的用途说明。每个新目录都带 `README.md`，标明上级入口、各文件的相对链接和职责。可选依赖在调用点导入，并在 [pyproject.toml](pyproject.toml) 定义安装组。只有已明确允许再分发的实现才可引入，保留许可证与署名。

## 提交前

```bash
python -m unittest discover -s tests -p "test_structure.py"
python -m unittest discover -s tests
python -m ruff check .
python -m ruff format --check .
git status --short
```

只暂存这次变更需要的具体文件。用 `git diff --cached --stat` 与 `git diff --cached --check` 确认提交内容。使用 `git commit -m "Add LastLinear forecast and shape tests"` 这样的说明，再执行 `git push -u origin HEAD` 并按 [Pull Request 模板](.github/pull_request_template.md) 说明原因与验证结果。

请不要提交真实数据、运行结果、Notebook 输出、密钥、权重或本机路径。复现问题尽量附固定随机种子、最小合成输入、期望形状及实际报错。确认哪些测试跳过了可选依赖，未验证的设备或结果请如实说明。
