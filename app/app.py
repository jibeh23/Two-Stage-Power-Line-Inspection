from pathlib import Path
import gradio as gr
import pandas as pd
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
WEIGHTS = ROOT / "outputs" / "runs" / "smoke-2" / "weights" / "best.pt"   # swap for the real run later

model = YOLO(str(WEIGHTS))
NAME_TO_IDX = {name: i for i, name in model.names.items()}
CLASS_NAMES = [model.names[i] for i in sorted(model.names)]


def detect(image, selected, conf):
    """image: RGB numpy array, selected: list of class names, conf: float."""
    if image is None:
            return None, pd.DataFrame(columns=["class", "confidence", "x1", "y1", "x2", "y2"]), "Upload an image first."
    
    image = image[..., ::-1].copy()   # Gradio gives RGB, Ultralytics expects BGR

    class_ids = [NAME_TO_IDX[name] for name in selected] if selected else None

    result = model.predict(image, conf=conf, classes=class_ids, imgsz=640, verbose=False)[0]

    annotated = result.plot()[..., ::-1]

    rows = []
    for box in result.boxes:
        class_id = int(box.cls)
        confidence = round(float(box.conf), 3)
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        rows.append([model.names[class_id], confidence, x1, y1, x2, y2])
    table = pd.DataFrame(rows, columns=["class", "confidence", "x1", "y1", "x2", "y2"])



    if table.empty:
        message = "No detections found."
    else:
        counts = table["class"].value_counts()
        message = ", ".join(f"{count} x {name}" for name, count in counts.items())
        missing = [name for name in selected if name not in counts.index]
        if missing:
            message += f". Not found: {', '.join(missing)}."

    return annotated, table, message


with gr.Blocks(title="Power-line inspection") as demo:
    gr.Markdown("## Power-line asset finder\nUpload a drone image, choose what to look for, and run the detector.")
    with gr.Row():
        with gr.Column():
            img_in = gr.Image(type="numpy", label="Drone image")
            picks = gr.CheckboxGroup(choices=CLASS_NAMES, value=[], label="What to look for (leave empty for everything)")
            conf = gr.Slider(0.01, 0.9, value=0.25, step=0.01, label="Confidence threshold")
            run = gr.Button("Find")
        with gr.Column():
            img_out = gr.Image(label="Result")
            status = gr.Textbox(label="Summary", interactive=False)
            table_out = gr.Dataframe(label="Detections")
    run.click(detect, inputs=[img_in, picks, conf], outputs=[img_out, table_out, status])

if __name__ == "__main__":
    demo.launch()
