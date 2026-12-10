from pathlib import Path

import gradio as gr
import pandas as pd
from ultralytics import YOLO

WEIGHTS = Path(__file__).parent / "best.pt"
model = YOLO(str(WEIGHTS))

CLASS_NAMES = [model.names[i] for i in sorted(model.names)]
NAME_TO_IDX = {name: idx for idx, name in model.names.items()}
COLUMNS = ["class", "confidence", "x1", "y1", "x2", "y2"]


def detect(image, selected, conf):
    if image is None:
        return None, pd.DataFrame(columns=COLUMNS), "Upload an image first."

    # Gradio gives RGB, Ultralytics treats numpy input as BGR
    image = image[..., ::-1].copy()
    class_ids = [NAME_TO_IDX[n] for n in selected] if selected else None

    result = model.predict(
        image, conf=conf, classes=class_ids, imgsz=640, verbose=False
    )[0]
    annotated = result.plot()[..., ::-1]

    rows = []
    for box in result.boxes:
        x1, y1, x2, y2 = [round(v) for v in box.xyxy[0].tolist()]
        rows.append(
            [model.names[int(box.cls)], round(float(box.conf), 3), x1, y1, x2, y2]
        )
    table = pd.DataFrame(rows, columns=COLUMNS)

    if table.empty:
        msg = "No detections found. Try lowering the confidence slider."
    else:
        counts = table["class"].value_counts()
        msg = ", ".join(f"{n} x {c}" for n, c in counts.items())
        if selected:
            missing = [n for n in selected if n not in counts.index]
            if missing:
                msg += ". Not found: " + ", ".join(missing)
    return annotated, table, msg


with gr.Blocks(title="Power-Line Inspection") as demo:
    gr.Markdown(
        "# Power-Line Inspection\n"
        "Upload a drone photo, pick what to look for (leave empty for everything), "
        "and press Find."
    )
    with gr.Row():
        with gr.Column():
            inp = gr.Image(type="numpy", label="Drone photo")
            picks = gr.CheckboxGroup(CLASS_NAMES, label="What to look for")
            conf = gr.Slider(0.01, 0.9, value=0.25, step=0.01, label="Confidence")
            btn = gr.Button("Find", variant="primary")
        with gr.Column():
            out = gr.Image(label="Result")
            summary = gr.Textbox(label="Summary")
            tbl = gr.Dataframe(label="Detections")
    btn.click(detect, [inp, picks, conf], [out, tbl, summary])

if __name__ == "__main__":
    demo.launch()