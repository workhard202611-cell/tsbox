"""TransformerEncoder · 加入正弦位置编码，通过两层四头注意力后做时间平均。"""

from torch import nn

from tsbox.blocks import Positional


class Model(nn.Module):
    def __init__(self, channels, outputs, width=32, dropout=0.1):
        super().__init__()
        w = width
        features = w
        layer = nn.TransformerEncoderLayer(w, 4, 4 * w, dropout, activation="gelu", batch_first=True)
        self.net = nn.Sequential(
            nn.Linear(channels, w),
            Positional(w, 2048),
            nn.TransformerEncoder(layer, 2, enable_nested_tensor=False),
            nn.LayerNorm(w),
        )
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(features, outputs))

    def forward_features(self, x):
        if x.size(1) > 2048:
            raise ValueError("TransformerEncoder 最多接受 2048 个时间步，请缩短窗口。")
        return self.net(x).mean(1)

    def forward(self, x):
        return self.head(self.forward_features(x))
