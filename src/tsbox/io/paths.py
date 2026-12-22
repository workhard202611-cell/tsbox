"""本机数据根目录。只有数据别名会使用此约定，显式路径不重写。"""

import os
from pathlib import Path


def data_root():
    return Path(os.getenv("TSBOX_DATA_DIR", "data")).expanduser()
