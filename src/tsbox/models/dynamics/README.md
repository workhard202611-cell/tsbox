# 状态空间与动力系统

[模型索引](../README.md) · [注册表](../../catalog.py) · [贡献规则](../../../../CONTRIBUTING.md)

Koopa 在构造时使用训练窗口的谱峰。手工构建请传 `train_x=prepared.train.x`，避免用验证或测试段选频。

`Model(configs)` 接收历史与解码器参数，个别文件通过 `build(cfg, train_x=None)` 调整专属配置。 推荐经 [make_model](../../neural.py) 构造，默认输出 `[B,H]`。

`T` 为历史长度，`H` 为预测步数。表中使用公开名称，带加号的插件不改变模型定位。

| 公开名称 | 源文件 | 方法与约束 |
| --- | --- | --- |
| `MambaSimple` | [`mambasimple.py`](mambasimple.py) | 用输入驱动的状态空间扫描累积信息，结合局部卷积输出预测。要求 H ≤ T。 |
| `FiLM` | [`film.py`](film.py) | 在多个历史尺度上作多项式投影和频谱变换，再合并预测。 |
| `Koopa` | [`koopa.py`](koopa.py) | 按训练频谱拆分稳定与时变成分，用不同的动力学映射外推。要求 H ≤ T。`make_model` 必须传 `train_x` 供选频。 |

[`__init__.py`](__init__.py) 标记此目录为 Python 包。

在仓库根目录运行 `python -m unittest discover -s tests -p "test_models.py"`，详见 [测试说明](../../../../tests/README.md)。
