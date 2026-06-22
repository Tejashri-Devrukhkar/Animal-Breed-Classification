import base64
import html
import os
import tempfile
import traceback
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote


HOST = "127.0.0.1"
PORT = 8000
MODEL_PATH = Path("Best_Cattle_Breed.h5")
DATA_DIR = Path("data")
LABELS_PATH = Path("labels.txt")

model = None
tf = None
np = None
class_names = []
load_error = None


def try_load_model():
    global model, tf, np, class_names, load_error
    if model is not None or load_error is not None:
        return

    try:
        import numpy as numpy
        import tensorflow as tensorflow

        np = numpy
        tf = tensorflow
        model = tf.keras.models.load_model(MODEL_PATH)
        class_names = load_class_names()
    except Exception as exc:
        load_error = f"{type(exc).__name__}: {exc}"


def load_class_names():
    if LABELS_PATH.is_file():
        labels = [line.strip() for line in LABELS_PATH.read_text(encoding="utf-8").splitlines()]
        labels = [label for label in labels if label]
        if labels:
            return labels

    if DATA_DIR.is_dir():
        labels = sorted(path.name for path in DATA_DIR.iterdir() if path.is_dir())
        if labels:
            return labels

    output_shape = model.output_shape
    num_classes = output_shape[-1] if isinstance(output_shape, tuple) else output_shape[0][-1]
    return [f"Class {index}" for index in range(num_classes)]


def predict_image(image_path):
    try_load_model()
    if load_error:
        raise RuntimeError(
            "TensorFlow is not available, so the model cannot run. "
            f"Install it first with: python -m pip install tensorflow. Details: {load_error}"
        )

    from PIL import Image

    img = Image.open(image_path).convert("RGB").resize((224, 224))
    img = np.asarray(img, dtype=np.float32)
    img = tf.keras.applications.efficientnet_v2.preprocess_input(img)
    img = np.expand_dims(img, axis=0)
    preds = model.predict(img, verbose=0)
    class_id = int(np.argmax(preds[0]))
    confidence = float(preds[0][class_id] * 100)
    label = class_names[class_id] if class_id < len(class_names) else f"Class {class_id}"
    return label, confidence


def image_preview_data(image_path):
    from PIL import Image

    image = Image.open(image_path).convert("RGB")
    image.thumbnail((520, 360))
    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as preview_file:
        preview_path = Path(preview_file.name)
    try:
        image.save(preview_path, format="JPEG", quality=88)
        encoded = base64.b64encode(preview_path.read_bytes()).decode("ascii")
        return f"data:image/jpeg;base64,{encoded}"
    finally:
        preview_path.unlink(missing_ok=True)


def parse_upload(body, content_type):
    marker = "boundary="
    if marker not in content_type:
        raise ValueError("Missing multipart boundary.")

    boundary = ("--" + content_type.split(marker, 1)[1].strip().strip('"')).encode("utf-8")
    for part in body.split(boundary):
        if b'name="image"' not in part:
            continue
        if b"\r\n\r\n" not in part:
            continue

        headers, file_data = part.split(b"\r\n\r\n", 1)
        file_data = file_data.rsplit(b"\r\n", 1)[0]
        if not file_data:
            raise ValueError("No image was uploaded.")

        filename = "upload.jpg"
        for header in headers.decode("utf-8", "ignore").splitlines():
            if "filename=" in header:
                filename = unquote(header.split("filename=", 1)[1].strip().strip('"')) or filename

        suffix = Path(filename).suffix.lower()
        if suffix not in {".jpg", ".jpeg", ".png"}:
            suffix = ".jpg"

        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as upload_file:
            upload_file.write(file_data)
            return Path(upload_file.name)

    raise ValueError("Image field was not found in the upload.")


def render_page(result=None, error=None, preview=None):
    result_html = ""
    if result:
        label, confidence = result
        result_html = f"""
        <section class="result ok">
          <span class="eyebrow">Prediction result</span>
          <strong>{html.escape(label)}</strong>
          <small>{confidence:.2f}% confidence</small>
        </section>
        """
    elif error:
        result_html = f"""
        <section class="result error">
          <span class="eyebrow">Cannot predict yet</span>
          <strong>{html.escape(error)}</strong>
        </section>
        """

    preview_html = f'<img src="{preview}" alt="Selected cattle image preview">' if preview else ""
    status = "Model ready" if model is not None else "TensorFlow/model loads on prediction"

    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Cattle Breed Classifier</title>
  <style>
    :root {{
      color-scheme: light;
      font-family: Inter, Arial, Helvetica, sans-serif;
      background: #f6f3ec;
      color: #1d2420;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      min-height: 100vh;
      background:
        linear-gradient(120deg, rgba(31, 68, 58, .92), rgba(84, 105, 73, .76)),
        url("https://images.unsplash.com/photo-1500595046743-cd271d694d30?auto=format&fit=crop&w=1600&q=80");
      background-attachment: fixed;
      background-position: center;
      background-size: cover;
    }}
    main {{
      width: min(1120px, calc(100% - 32px));
      margin: 0 auto;
      padding: 28px 0;
    }}
    .topbar {{
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 16px;
      margin-bottom: 22px;
      color: #fff;
    }}
    .brand {{
      display: flex;
      align-items: center;
      gap: 10px;
      font-weight: 800;
    }}
    .brand-mark {{
      width: 38px;
      height: 38px;
      display: grid;
      place-items: center;
      border-radius: 8px;
      background: #f1b84b;
      color: #1f2b24;
      font-size: 21px;
    }}
    .status {{
      padding: 9px 12px;
      border: 1px solid rgba(255, 255, 255, .32);
      border-radius: 999px;
      background: rgba(255, 255, 255, .15);
      color: #fff;
      font-size: 13px;
      backdrop-filter: blur(8px);
      white-space: nowrap;
    }}
    .shell {{
      display: grid;
      grid-template-columns: minmax(280px, .84fr) minmax(0, 1.16fr);
      min-height: 650px;
      overflow: hidden;
      border: 1px solid rgba(255, 255, 255, .26);
      border-radius: 8px;
      background: rgba(255, 255, 255, .95);
      box-shadow: 0 24px 60px rgba(14, 25, 19, .24);
    }}
    .intro {{
      padding: 34px;
      background: #223d34;
      color: #fff;
      display: flex;
      flex-direction: column;
      justify-content: space-between;
      gap: 32px;
    }}
    .eyebrow {{
      display: block;
      margin-bottom: 10px;
      color: #d7b45b;
      font-size: 12px;
      font-weight: 800;
      letter-spacing: .08em;
      text-transform: uppercase;
    }}
    h1 {{
      margin: 0;
      max-width: 480px;
      font-size: clamp(34px, 5vw, 58px);
      line-height: 1;
      letter-spacing: 0;
    }}
    p {{
      margin: 0;
      color: #d9e2dc;
      line-height: 1.6;
    }}
    .feature-grid {{
      display: grid;
      gap: 12px;
    }}
    .feature {{
      padding: 14px;
      border: 1px solid rgba(255, 255, 255, .16);
      border-radius: 8px;
      background: rgba(255, 255, 255, .07);
    }}
    .feature strong {{
      display: block;
      margin-bottom: 4px;
      color: #fff;
      font-size: 14px;
    }}
    .workspace {{
      padding: 28px;
      display: grid;
      gap: 18px;
      align-content: start;
      background: #fbfaf7;
    }}
    .section-head {{
      display: flex;
      justify-content: space-between;
      align-items: start;
      gap: 18px;
    }}
    h2 {{
      margin: 0 0 6px;
      font-size: 24px;
      letter-spacing: 0;
    }}
    .hint {{
      color: #657268;
      font-size: 14px;
    }}
    form {{
      display: grid;
      grid-template-columns: minmax(0, 1fr) auto;
      gap: 12px;
      padding: 16px;
      border: 1px solid #e1ddd2;
      border-radius: 8px;
      background: #fff;
    }}
    input[type=file] {{
      width: 100%;
      padding: 11px;
      border: 1px solid #cbc7ba;
      border-radius: 6px;
      background: #faf8f2;
      color: #29352f;
    }}
    button {{
      min-height: 44px;
      border: 0;
      border-radius: 6px;
      padding: 0 20px;
      background: #c8782c;
      color: #fff;
      font-weight: 800;
      cursor: pointer;
    }}
    button:hover {{ background: #a96123; }}
    .content {{
      display: grid;
      grid-template-columns: minmax(0, 1fr) 280px;
      gap: 18px;
    }}
    .preview {{
      min-height: 365px;
      display: grid;
      place-items: center;
      overflow: hidden;
      border: 1px dashed #bdb6a6;
      border-radius: 8px;
      background: #f0eee7;
      color: #716b61;
      text-align: center;
    }}
    .preview img {{
      width: 100%;
      height: 100%;
      max-height: 500px;
      object-fit: contain;
      display: block;
      background: #ece8dd;
    }}
    .side {{
      display: grid;
      gap: 14px;
      align-content: start;
    }}
    .metric {{
      padding: 16px;
      border: 1px solid #e1ddd2;
      border-radius: 8px;
      background: #fff;
    }}
    .metric strong {{
      display: block;
      margin-top: 4px;
      color: #26382f;
      font-size: 24px;
    }}
    .result {{
      border-radius: 8px;
      padding: 18px;
      border: 1px solid;
      background: #fff;
    }}
    .result strong {{
      display: block;
      color: #1f2b24;
      font-size: 24px;
      line-height: 1.25;
      overflow-wrap: anywhere;
    }}
    .result small {{
      display: block;
      margin-top: 8px;
      color: #526259;
    }}
    .ok {{ border-color: #8dc3a2; background: #edf8f2; }}
    .error {{ border-color: #e4a396; background: #fff1ee; }}
    @media (max-width: 860px) {{
      .shell, .content, form {{ grid-template-columns: 1fr; }}
      .intro {{ padding: 26px; }}
      .workspace {{ padding: 22px; }}
      .preview {{ min-height: 280px; }}
    }}
    @media (max-width: 620px) {{
      main {{ width: min(100% - 20px, 1120px); padding: 16px 0; }}
      .topbar {{ align-items: start; flex-direction: column; }}
      .status {{ white-space: normal; }}
      button {{ width: 100%; }}
    }}
  </style>
</head>
<body>
  <main>
    <div class="topbar">
      <div class="brand"><span class="brand-mark">C</span><span>Cattle AI Studio</span></div>
      <div class="status">{html.escape(status)}</div>
    </div>
    <section class="shell">
      <aside class="intro">
        <div>
          <span class="eyebrow">Computer vision for livestock</span>
          <h1>Identify cattle breeds from a single image.</h1>
          <p>Upload a clear JPG or PNG photo and the saved EfficientNet model will return the most likely breed with confidence.</p>
        </div>
        <div class="feature-grid">
          <div class="feature"><strong>Fast upload flow</strong><p>Select an image, preview it, and run prediction from one screen.</p></div>
          <div class="feature"><strong>Local inference</strong><p>The app uses the model file included in this project folder.</p></div>
          <div class="feature"><strong>Research ready</strong><p>Useful for agriculture, livestock records, and student ML demos.</p></div>
        </div>
      </aside>
      <div class="workspace">
        <div class="section-head">
          <div>
            <h2>Breed Prediction</h2>
            <p class="hint">Use a front or side view cattle image for better results.</p>
          </div>
        </div>
        <form action="/predict" method="post" enctype="multipart/form-data">
          <input id="imageInput" name="image" type="file" accept=".jpg,.jpeg,.png,image/jpeg,image/png" required>
          <button type="submit">Predict Breed</button>
        </form>
        <div class="content">
          <div id="preview" class="preview">{preview_html or "No image selected"}</div>
          <div class="side">
            {result_html or '<div class="metric"><span class="eyebrow">Status</span><strong>Ready</strong><p class="hint">Upload an image to see the predicted breed and confidence score.</p></div>'}
            <div class="metric"><span class="eyebrow">Input</span><strong>224 x 224</strong><p class="hint">Images are resized before prediction.</p></div>
          </div>
        </div>
      </div>
    </section>
  </main>
  <script>
    const imageInput = document.getElementById("imageInput");
    const preview = document.getElementById("preview");

    imageInput.addEventListener("change", () => {{
      const file = imageInput.files && imageInput.files[0];
      if (!file) {{
        preview.textContent = "No image selected";
        return;
      }}

      const imageUrl = URL.createObjectURL(file);
      preview.innerHTML = "";

      const image = document.createElement("img");
      image.src = imageUrl;
      image.alt = "Selected cattle image preview";
      image.onload = () => URL.revokeObjectURL(imageUrl);
      preview.appendChild(image);
    }});
  </script>
</body>
</html>"""


class AppHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.respond(render_page())

    def do_POST(self):
        if self.path != "/predict":
            self.send_error(HTTPStatus.NOT_FOUND)
            return

        upload_path = None
        try:
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length)
            upload_path = parse_upload(body, self.headers.get("Content-Type", ""))
            preview = image_preview_data(upload_path)
            result = predict_image(upload_path)
            self.respond(render_page(result=result, preview=preview))
        except Exception as exc:
            details = str(exc) or traceback.format_exc(limit=1)
            preview = image_preview_data(upload_path) if upload_path and upload_path.exists() else None
            self.respond(render_page(error=details, preview=preview), HTTPStatus.BAD_REQUEST)
        finally:
            if upload_path:
                upload_path.unlink(missing_ok=True)

    def respond(self, content, status=HTTPStatus.OK):
        encoded = content.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def log_message(self, format, *args):
        print(f"{self.address_string()} - {format % args}")


if __name__ == "__main__":
    os.chdir(Path(__file__).resolve().parent)
    server = ThreadingHTTPServer((HOST, PORT), AppHandler)
    print(f"Open http://{HOST}:{PORT}")
    server.serve_forever()
