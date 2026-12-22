"""CausalMHA · 增加上三角掩码，禁止关注后续位置。"""

from .mha import MHA


class CausalMHA(MHA):
    """带上三角掩码的多头注意力，每个位置仅可读取自身及更早的时间步。"""

    def __init__(self, channels, heads=4, dropout=0.1):
        super().__init__(channels, heads, dropout, causal=True)
