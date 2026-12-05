"""Classify freehand strokes with the two saved seed-17 models."""

import argparse
import json
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import torch

from main import DEVICE, LABELS, MODEL_NAMES, RESULTS, ROOT, input_tensor, make_cnn, render


def load_models():
    models = {}
    for name in MODEL_NAMES:
        weights = RESULTS / "seed_17" / (name.replace(" ", "_") + ".pt")
        model = make_cnn()
        model.load_state_dict(torch.load(weights, map_location=DEVICE, weights_only=True))
        models[name] = model.eval()
    return models


def read_strokes(data):
    strokes = json.loads(data)
    if not isinstance(strokes, list) or not 1 <= len(strokes) <= 256:
        raise ValueError("Use between 1 and 256 strokes.")
    for stroke in strokes:
        if not isinstance(stroke, list) or len(stroke) != 2:
            raise ValueError("Each stroke needs x and y coordinates.")
        xs, ys = stroke
        if not isinstance(xs, list) or not isinstance(ys, list) or not xs or len(xs) != len(ys):
            raise ValueError("Each x coordinate needs a matching y coordinate.")
        if any(type(v) is not int or not 0 <= v <= 511 for axis in stroke for v in axis):
            raise ValueError("Coordinates must be integers within the drawing area.")
    return strokes


@torch.inference_mode()
def classify(models, strokes):
    pixels = render(strokes, len(strokes))
    batch = input_tensor(torch.from_numpy(pixels.copy())[None])
    guesses = {}
    for name, model in models.items():
        score, index = model(batch).softmax(dim=1)[0].max(dim=0)
        guesses[name] = {"label": LABELS[index.item()], "score": score.item()}
    return guesses


class DrawingHandler(BaseHTTPRequestHandler):
    def reply(self, status, content, content_type):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(content)

    def do_GET(self):
        if self.path != "/":
            self.send_error(404)
            return
        self.reply(200, self.server.page, "text/html; charset=utf-8")

    def do_POST(self):
        if self.path != "/predict":
            self.send_error(404)
            return
        origin = self.headers.get("Origin")
        if self.headers.get("Host") != self.server.address or (origin and origin != "http://" + self.server.address):
            self.send_error(403)
            return
        if self.headers.get_content_type() != "application/json":
            self.send_error(415)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 512_000:
                self.send_error(413)
                return
            strokes = read_strokes(self.rfile.read(length))
        except (ValueError, RecursionError):
            self.send_error(400, "Invalid drawing")
            return
        guesses = classify(self.server.models, strokes)
        self.reply(200, json.dumps(guesses).encode(), "application/json")


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-browser", action="store_true", help="Print the URL without opening it.")
    args = parser.parse_args()
    torch.set_num_threads(min(3, torch.get_num_threads()))
    models = load_models()
    with ThreadingHTTPServer(("127.0.0.1", 0), DrawingHandler) as server:
        server.models = models
        server.page = (ROOT / "live_draw.html").read_bytes()
        server.address = f"127.0.0.1:{server.server_port}"
        url = "http://" + server.address
        print(f"Open {url} to draw. Press Ctrl+C to stop.", flush=True)
        if not args.no_browser:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    run()
