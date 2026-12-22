# 预测模型索引

[包结构](../README.md) · [公开名称注册表](../catalog.py) · [扩展步骤](../../../CONTRIBUTING.md)

每个公开配置对应一个文件。按下表进入分类，可看到每个文件的计算方法、输入限制和测试。带连字符的名称在文件名中换成下划线，其余字母转小写。例如 `CNN-GRU-SE-Att` 对应 [cnn_gru_se_att.py](hybrid/cnn_gru_se_att.py)。

| 类别 | 数量 | 包含的配置 |
| --- | ---: | --- |
| [`sequence/` · 循环与卷积](sequence/README.md) | 8 | [`RNN`](sequence/rnn.py)、[`LSTM`](sequence/lstm.py)、[`GRU`](sequence/gru.py)、[`CNN-LSTM`](sequence/cnn_lstm.py)、[`SegRNN`](sequence/segrnn.py)、[`SCINet`](sequence/scinet.py)、[`MICN`](sequence/micn.py)、[`TimesNet`](sequence/timesnet.py) |
| [`linear/` · 线性与混合](linear/README.md) | 7 | [`DLinear`](linear/dlinear.py)、[`TSMixer`](linear/tsmixer.py)、[`LightTS`](linear/lightts.py)、[`TiDE`](linear/tide.py)、[`TimeMixer`](linear/timemixer.py)、[`WPMixer`](linear/wpmixer.py)、[`FreTS`](linear/frets.py) |
| [`attention/` · 注意力](attention/README.md) | 15 | [`Transformer`](attention/transformer.py)、[`iTransformer`](attention/itransformer.py)、[`PatchTST`](attention/patchtst.py)、[`TimeXer`](attention/timexer.py)、[`PAttn`](attention/pattn.py)、[`MultiPatchFormer`](attention/multipatchformer.py)、[`Crossformer`](attention/crossformer.py)、[`Informer`](attention/informer.py)、[`Autoformer`](attention/autoformer.py)、[`FEDformer`](attention/fedformer.py)、[`ETSformer`](attention/etsformer.py)、[`Pyraformer`](attention/pyraformer.py)、[`Reformer`](attention/reformer.py)、[`Nonstationary_Transformer`](attention/nonstationary_transformer.py)、[`TemporalFusionTransformer`](attention/temporalfusiontransformer.py) |
| [`dynamics/` · 状态空间与动力系统](dynamics/README.md) | 3 | [`MambaSimple`](dynamics/mambasimple.py)、[`FiLM`](dynamics/film.py)、[`Koopa`](dynamics/koopa.py) |
| [`hybrid/` · 前馈与组合网络](hybrid/README.md) | 24 | [`MLP`](hybrid/mlp.py)、[`CNN`](hybrid/cnn.py)、[`TCN`](hybrid/tcn.py)、[`BiLSTM`](hybrid/bilstm.py)、[`CNN-GRU`](hybrid/cnn_gru.py)、[`CNN-BiLSTM`](hybrid/cnn_bilstm.py)、[`TCN-LSTM`](hybrid/tcn_lstm.py)、[`TCN-GRU`](hybrid/tcn_gru.py)、[`TCN-BiLSTM`](hybrid/tcn_bilstm.py)、[`Transformer-LSTM`](hybrid/transformer_lstm.py)、[`Transformer-GRU`](hybrid/transformer_gru.py)、[`Transformer-BiLSTM`](hybrid/transformer_bilstm.py)、[`LSTM-Att`](hybrid/lstm_att.py)、[`GRU-Att`](hybrid/gru_att.py)、[`BiLSTM-Att`](hybrid/bilstm_att.py)、[`CNN-LSTM-Att`](hybrid/cnn_lstm_att.py)、[`CNN-GRU-Att`](hybrid/cnn_gru_att.py)、[`CNN-BiLSTM-Att`](hybrid/cnn_bilstm_att.py)、[`CNN-LSTM-SE-Att`](hybrid/cnn_lstm_se_att.py)、[`CNN-GRU-SE-Att`](hybrid/cnn_gru_se_att.py)、[`TCN-LSTM-Att`](hybrid/tcn_lstm_att.py)、[`TCN-GRU-Att`](hybrid/tcn_gru_att.py)、[`TCN-BiLSTM-Att`](hybrid/tcn_bilstm_att.py)、[`CNN-iTransformer-LSTM`](hybrid/cnn_itransformer_lstm.py) |
| [`graph/` · 特征图预测](graph/README.md) | 2 | [`GCN-TCN`](graph/gcn_tcn.py)、[`GCN-LSTM`](graph/gcn_lstm.py) |
| [`encoders/` · 时序编码器](encoders/README.md) | 7 | [`CNN1D`](encoders/cnn1d.py)、[`CNN1D-LSTM`](encoders/cnn1d_lstm.py)、[`ResNet1D`](encoders/resnet1d.py)、[`TransformerEncoder`](encoders/transformerencoder.py)、[`TST`](encoders/tst.py)、[`UNet1D`](encoders/unet1d.py)、[`InceptionTime`](encoders/inceptiontime.py) |
| [`window/` · 窗口特征回归](window/README.md) | 6 | [`Stats-Ridge`](window/stats_ridge.py)、[`Stats-RF`](window/stats_rf.py)、[`Stats-XGB`](window/stats_xgb.py)、[`Stats-LGBM`](window/stats_lgbm.py)、[`MiniRocket`](window/minirocket.py)、[`MultiRocketHydra`](window/multirockethydra.py) |
| [`statistical/` · 统计与基线](statistical/README.md) | 7 | [`Naive`](statistical/naive.py)、[`SeasonalNaive`](statistical/seasonalnaive.py)、[`Mean`](statistical/mean.py)、[`Drift`](statistical/drift.py)、[`SES`](statistical/ses.py)、[`Holt`](statistical/holt.py)、[`ARIMA`](statistical/arima.py) |
| [`regression/` · 机器学习](regression/README.md) | 12 | [`Linear`](regression/linear.py)、[`Ridge`](regression/ridge.py)、[`LinearSVR`](regression/linearsvr.py)、[`SVR`](regression/svr.py)、[`RFFSVR`](regression/rffsvr.py)、[`GRNN`](regression/grnn.py)、[`DecisionTree`](regression/decisiontree.py)、[`Bagging`](regression/bagging.py)、[`RandomForest`](regression/randomforest.py)、[`GBDT`](regression/gbdt.py)、[`XGBoost`](regression/xgboost.py)、[`LightGBM`](regression/lightgbm.py) |
| [`ensemble/` · 预测融合](ensemble/README.md) | 5 | [`MLP-RF`](ensemble/mlp_rf.py)、[`MLP-XGB`](ensemble/mlp_xgb.py)、[`LSTM-XGB`](ensemble/lstm_xgb.py)、[`Transformer-LSTM-SVM`](ensemble/transformer_lstm_svm.py)、[`CNN-BiLSTM-Att-RF`](ensemble/cnn_bilstm_att_rf.py) |
| [`pretrained/` · 预训练推理](pretrained/README.md) | 1 | [`TimesFM`](pretrained/timesfm.py) |

[`__init__.py`](__init__.py) 只定义包。注册信息集中在 [catalog.py](../catalog.py)，`MODELS` 含 96 个常规配置，`PRETRAINED` 另列 1 个需要外部权重的适配器。组合网络、基线、融合配方分别计数，任意 `+插件` 组合不另计数。

## 从名称定位

```python
from tsbox import model_path, block_path, classifier_path

print(model_path("GRU+RevIN+SE"))     # tsbox.models.sequence.gru
print(block_path("SE"))              # tsbox.blocks.se
print(classifier_path("Stats-RF"))   # tsbox.classifiers.stats_rf
```

- 构造独立神经网络用 [make_model](../neural.py)。窗口为 `[B,T,C]`，目标是最后一列。常用宽度 32，需为不小于 8 的 4 的倍数。
- 自行控制训练数据时用 [prepare](../data.py) 和 [fit_model](../experiment.py)。统计与回归方法还可直接使用 [fit_classical](../classical.py)。
- 比较多种方法或融合预测用 [run](../experiment.py)。先检查 `results.failures`，再对齐同一测试段上的指标。可选包详见 [安装说明](../../../README.md)。
