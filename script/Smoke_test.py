from pathlib import Path


from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
model = YOLO("yolov8n.pt")
model.train(
    data=str(ROOT / "data" / "InsPLAD-det" / "insplad.yaml"),
    imgsz = 640,
    epochs=1,
    batch=8,
    fraction=0.02
    device="cpu"
    project=str(ROOT / "outputs" / "runs"),
    name="smoke",

)