# 预训练推理

[模型索引](../README.md) · [注册表](../../catalog.py) · [贡献规则](../../../../CONTRIBUTING.md)

通过 `params={"TimesFM": {"checkpoint": "weights/timesfm-3.0-pytorch"}}` 传入本机目录，或设置 `TSBOX_TIMESFM_DIR`。目录中必须有 `config.json` 与 `model.safetensors`。适配器只从本地加载，`models="all"` 不会选择它。使用前查看 [第三方说明](../../../../NOTICE.md)。

`T` 为历史长度，`H` 为预测步数。表中使用公开名称，带加号的插件不改变模型定位。

| 公开名称 | 源文件 | 方法与约束 |
| --- | --- | --- |
| `TimesFM` | [`timesfm.py`](timesfm.py) | 在本机加载 TimesFM 3.0 权重，输出点预测或 0.1 至 0.9 的九个分位数。需 `.[timesfm]` 和本机权重，T ≤ 15360。 |

[`__init__.py`](__init__.py) 标记此目录为 Python 包。

在仓库根目录运行 `python -m unittest discover -s tests -p "test_timesfm.py"`，详见 [测试说明](../../../../tests/README.md)。
