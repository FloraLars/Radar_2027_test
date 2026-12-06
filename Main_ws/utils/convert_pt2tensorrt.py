from pathlib import Path

from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# 这台机器是 TensorRT 11.2：不要 half=True，也不要默认 opset 20。
# car
model = YOLO(PROJECT_ROOT / "weights/car/best.pt")
model.export(
    format="engine",
    dynamic=False,
    imgsz=1280,
    half=False,
    device=0,
    int8=False,
    batch=1,
    opset=12,
    simplify=True,
)

# armor
# model = YOLO(PROJECT_ROOT / "weights/armor/armor_best.pt")
# model.export(
#     format="engine",
#     dynamic=True,
#     imgsz=192,
#     half=False,
#     device=0,
#     int8=False,
#     batch=10,
#     opset=12,
#     simplify=True,
# )
