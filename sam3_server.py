"""
sam3_server.py  --  quantized SAM3 (GGUF + sam3.cpp) as a local Gradio server

  ./build.sh                 # once
  pip install gradio pillow numpy pandas huggingface_hub 'jinja2>=3.1.2'
  python sam3_server.py
  export SAM3_SPACE=http://127.0.0.1:7860     # for your existing client

Env: SAM3_GGUF (default sam3-q8_0.gguf; a path, or a filename looked up in models/
and downloaded from Hugging Face only if it is not there),
SAM3_HOST (default 127.0.0.1; there is no auth), SAM3_PORT (default 7860).
"""

import ctypes as C
import os
import tempfile
import threading
import time
from pathlib import Path

import gradio as gr
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent
LIB_DIR = ROOT / "build"
MODELS_DIR = ROOT / "models"
GGUF_REPO = "Asher-1/sam3-gguf"
GGUF_FILE = os.environ.get("SAM3_GGUF", "sam3-q8_0.gguf")

_PALETTE = [
    (230, 25, 75), (60, 180, 75), (255, 225, 25), (0, 130, 200), (245, 130, 48),
    (145, 30, 180), (70, 240, 240), (240, 50, 230), (210, 245, 60), (250, 190, 212),
]


def find_model():
    """Local path of the GGUF: as given, then in models/, else downloaded."""
    for path in (Path(GGUF_FILE).expanduser(), MODELS_DIR / GGUF_FILE):
        if path.is_file():
            return str(path)
    from huggingface_hub import hf_hub_download  # only needed without a local model
    print(f"[sam3] {GGUF_FILE} not found in {MODELS_DIR}, downloading from {GGUF_REPO}", flush=True)
    return hf_hub_download(GGUF_REPO, GGUF_FILE)


class Sam3:
    def __init__(self):
        t0 = time.time()
        path = find_model()

        lib = C.CDLL(str(LIB_DIR / "libsam3shim.so"))
        lib.shim_load.argtypes = [C.c_char_p, C.c_int, C.c_int]
        lib.shim_load.restype = C.c_void_p
        lib.shim_backend.argtypes = [C.c_void_p]
        lib.shim_backend.restype = C.c_char_p
        lib.shim_segment.argtypes = [C.c_void_p, C.c_char_p, C.c_int, C.c_int, C.c_char_p, C.c_float]
        lib.shim_segment.restype = C.c_int
        lib.shim_fetch.argtypes = [C.c_void_p] * 4
        lib.shim_fetch.restype = None

        self.lib = lib
        self.engine = lib.shim_load(path.encode(), os.cpu_count() or 4, 1)  # 1 = GPU if built in, else CPU
        if not self.engine:
            raise RuntimeError(f"could not load {path} (see the log above)")
        self.lock = threading.Lock()  # the engine holds per-image state
        backend = lib.shim_backend(self.engine).decode()
        print(f"[sam3] {path} on {backend} ready in {time.time() - t0:.1f}s", flush=True)

    def _infer(self, image, prompt, threshold):
        """Returns (masks (N,H,W) bool, boxes xyxy list, scores list)."""
        w, h = image.size
        with self.lock:
            n = self.lib.shim_segment(self.engine, image.tobytes(), w, h,
                                      prompt.encode("utf-8"), float(threshold))
            if n < 0:
                raise RuntimeError("sam3 inference failed (see the server log)")
            scores = np.zeros(n, np.float32)
            boxes = np.zeros((n, 4), np.float32)
            masks = np.zeros((n, h, w), np.uint8)
            self.lib.shim_fetch(self.engine, scores.ctypes.data, boxes.ctypes.data, masks.ctypes.data)
        return masks.astype(bool), boxes.tolist(), scores.tolist()

    def segment(self, image, prompt, threshold):
        """image: PIL RGB; returns (annotated PIL, table rows, label ndarray)."""
        masks, boxes, scores = self._infer(image, prompt, threshold)

        # Highest score first -> '#' 0 is the best instance.
        order = sorted(range(len(scores)), key=lambda i: -scores[i])
        w, h = image.size
        dtype = np.uint8 if len(order) < 255 else np.uint16
        labels = np.zeros((h, w), dtype)
        rows = []
        # Paint worst-first so the best instance wins any overlap.
        for rank in reversed(range(len(order))):
            labels[masks[order[rank]]] = rank + 1
        overlay = np.array(image, dtype=np.float32)
        for rank, i in enumerate(order):
            color = np.array(_PALETTE[rank % len(_PALETTE)], dtype=np.float32)
            m = labels == rank + 1
            overlay[m] = 0.5 * overlay[m] + 0.5 * color
            x0, y0, x1, y1 = boxes[i]
            rows.append([rank, round(float(scores[i]), 4), round(x0, 1), round(y0, 1),
                         round(x1, 1), round(y1, 1)])
        annotated = Image.fromarray(overlay.clip(0, 255).astype(np.uint8))
        draw = ImageDraw.Draw(annotated)
        for rank, i in enumerate(order):
            color = _PALETTE[rank % len(_PALETTE)]
            draw.rectangle(boxes[i], outline=color, width=2)
            draw.text((boxes[i][0] + 3, boxes[i][1] + 3), f"{rank} {scores[i]:.2f}", fill=color)
        return annotated, rows, labels


def build_ui(engine):
    columns = ["#", "score", "x0", "y0", "x1", "y1"]

    def predict(image, prompt, threshold):
        if image is None:
            raise gr.Error("image is required")
        if not prompt or not str(prompt).strip():
            raise gr.Error("prompt is required")
        image = image.convert("RGB")
        annotated, rows, labels = engine.segment(image, str(prompt).strip(), threshold)
        tmp = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
        tmp.close()
        Image.fromarray(labels).save(tmp.name, format="PNG")  # lossless, mode L / I;16
        return annotated, pd.DataFrame(rows, columns=columns), tmp.name

    with gr.Blocks(title="SAM3") as demo:
        gr.Markdown(f"## SAM3 text-prompted segmentation  \n`{GGUF_REPO}/{GGUF_FILE}`")
        with gr.Row():
            with gr.Column():
                img = gr.Image(type="pil", label="image")
                prompt = gr.Textbox(label="prompt", placeholder="gear, red tray, ...")
                thr = gr.Slider(0.0, 1.0, value=0.45, step=0.01, label="threshold")
                btn = gr.Button("Segment", variant="primary")
            with gr.Column():
                out_img = gr.Image(label="annotated", type="filepath")
                out_tbl = gr.Dataframe(headers=columns, label="detections")
                out_lbl = gr.File(label="label image (PNG)")
        btn.click(
            predict,
            inputs=[img, prompt, thr],
            outputs=[out_img, out_tbl, out_lbl],
            api_name="segment",
        )
    demo.queue(default_concurrency_limit=8)
    return demo


if __name__ == "__main__":
    build_ui(Sam3()).launch(
        server_name=os.environ.get("SAM3_HOST", "127.0.0.1"),
        server_port=int(os.environ.get("SAM3_PORT", "7860")),
    )
