"""把相机、工具和融合代码所在目录放进导入路径。"""

from __future__ import annotations

import sys
from pathlib import Path

MAIN_WS = Path(__file__).resolve().parent
REPO = MAIN_WS.parent


def install() -> None:
    paths = [
        MAIN_WS,
        MAIN_WS / "src",
        REPO / "Camera_ws" / "src",
        REPO / "Tools_ws" / "src",
    ]
    for path in paths:
        text = str(path)
        if text not in sys.path:
            sys.path.insert(0, text)
