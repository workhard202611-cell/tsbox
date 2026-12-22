# TSBox 源码地图

[上级目录](../README.md) · [项目首页](../../README.md)

项目对外使用 `import tsbox`。目录按任务拆分，公共训练、评价与输出逻辑独立于模型文件。新同事可以先读 [预测示例](../../examples/forecast.py)，再沿下面的调用顺序进入具体文件。

**预测路径**　`run → prepare → fit_model → predict → Results`。神经网络由 `make_model` 构建，非神经方法由 `fit_classical` 拟合。单个模型改动通常不需要修改整个训练过程。

**分类路径**　`prepare_classification → classify / incremental`。神经分类器与预测网络复用 [编码器](models/encoders/README.md)，只改变输出维度。

| 文件或目录 | 用途 |
| --- | --- |
| [`__init__.py`](__init__.py) | 导出公开 API 与 `__all__`。业务代码优先从 `tsbox` 导入。 |
| [`catalog.py`](catalog.py) | `FAMILIES` 是预测配置的唯一注册表。`parse_model` 解析别名和插件，`model_path` 返回具体模块路径。 |
| [`models/`](models/README.md) | 按方法分为 12 类。每个预测配置独立成文件，含外部权重推理适配器。 |
| [`blocks/`](blocks/README.md) | 按名称查找 39 个可单独构造、保持窗口形状的插件。 |
| [`layers/`](layers/README.md) | 多种模型共用的内部运算，包含图编码、注意力、嵌入和小波变换。 |
| [`classifiers/`](classifiers/README.md) | 独立分类方法与共享编码器的名称解析和构造。 |
| [`io/`](io/README.md) | 本机数据根目录、外部 MAT 预测表读取、已对齐结果的评分与出图。 |
| [`plots/`](plots/README.md) | 40 个 Matplotlib 绘图函数及批量导出。 |
| [`data.py`](data.py) | `demo_data` 生成合成数据。`prepare` 排序、分段、标准化并生成训练、验证、测试和最新窗口。 |
| [`features.py`](features.py) | 只在训练段拟合 PCA、KPCA、随机森林筛选或 RFE，按窗口附加目标分解分量。 |
| [`decomposition.py`](decomposition.py) | `decompose` 实现 11 种历史窗口分解，末列保留残差。`wavelet_denoise` 用小波阈值去噪。 |
| [`window.py`](window.py) | `window_stats` 提取时频统计量，`vibration_features` 提取振动特征。 |
| [`neural.py`](neural.py) | `make_model` 构造模型和插件。`ForecastNet` 适配输入、解码器占位、目标末列和输出形状。 |
| [`classical.py`](classical.py) | `fit_classical` 分派统计与回归方法。`WindowRegressor` 统一拟合和预测阶段的特征变换。 |
| [`experiment.py`](experiment.py) | `fit_model` 处理单模型、早停和融合，`predict` 分批推理，`run` 组织比较和残差区间校准。 |
| [`metrics.py`](metrics.py) | 点预测与区间指标、分位数损失和多模型评分表。 |
| [`tuning.py`](tuning.py) | `tune` 在验证集上比较超参数，返回最优参数和各轮验证 MAE。 |
| [`results.py`](results.py) | `Results` 汇总整体和分步误差、实际值与预测值，支持 CSV 保存和重载。 |
| [`explain.py`](explain.py) | 窗口扰动贡献、局部线性解释和部分依赖分析。 |
| [`shapley.py`](shapley.py) | 从训练段抽背景窗口，计算神经网络的 SHAP 值并按特征或滞后汇总。 |
| [`classification_data.py`](classification_data.py) | 读取合成序列、NPZ 或本地分类归档，使用训练标签编码类别并校验各划分形状。 |
| [`classification.py`](classification.py) | `classify` 拟合分类器并生成预测表、混淆矩阵和宏平均指标。 |
| [`continual.py`](continual.py) | `incremental` 按任务增加类别，管理经验回放、分阶段准确率、遗忘与后向迁移。 |

## 日常修改

- 只改网络时，请从 `model_path("模型名")` 指向的源码开始，使用 [模型专项测试](../../tests/README.md) 验证，不需要新增启动器。
- 改动数据预处理时请先看 [数据约定](../../docs/data.md)，验证修改测试段不会反向影响训练窗口。
- 需添加模型、模块或图形时，请按 [贡献指南](../../CONTRIBUTING.md) 同步更新注册表、测试和相应目录索引。
