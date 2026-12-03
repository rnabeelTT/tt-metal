"""Gradio demo for a running LTX-2.5 server (``tt-model serve raahemnabeel/ltx-2.5``).

A thin client: it talks to the server's HTTP API, so it runs anywhere that can reach the port, outside the
container, with no TT dependencies.

    pip install "gradio>=4.44" requests
    python demo_gradio.py --url http://localhost:20000          # add --share for a public gradio.live link

``LTX_API_KEY`` is sent as a bearer token when set (match the server's). The controls follow the served
profile's ``/v1/capabilities``: the fast profile only offers its one canvas and length.
"""

from __future__ import annotations

import argparse
import base64
import os
import tempfile
import time
from pathlib import Path

import gradio as gr
import requests

EXAMPLES = [
    [
        "A red fox trotting through fresh snow at dawn, its breath steaming, soft crunching footsteps and distant birdsong"
    ],
    ["Ocean waves crashing on black volcanic rocks at sunset, spray in the air, roaring surf"],
    [
        "A street musician plays a saxophone under a neon-lit awning on a rainy night, rain pattering on the canvas, "
        "a smooth jazz melody"
    ],
    ["A hummingbird hovers in front of a red hibiscus flower, wings buzzing, shallow depth of field, garden ambience"],
    ["Close-up of a barista pouring steamed milk into a latte, forming a leaf pattern, the hiss of the steam wand"],
]


class Client:
    def __init__(self, url: str, api_key: str | None):
        self.url = url.rstrip("/")
        self.session = requests.Session()
        if api_key:
            self.session.headers["Authorization"] = f"Bearer {api_key}"

    def get(self, path: str, **kw):
        r = self.session.get(f"{self.url}{path}", timeout=30, **kw)
        r.raise_for_status()
        return r

    def post(self, path: str, body: dict):
        r = self.session.post(f"{self.url}{path}", json=body, timeout=60)
        if r.status_code >= 400:
            try:
                detail = r.json().get("detail")
            except ValueError:
                detail = r.text
            raise gr.Error(f"server refused the request ({r.status_code}): {detail}")
        return r.json()


def _b64(path: str) -> str:
    return base64.b64encode(Path(path).read_bytes()).decode()


def build(client: Client) -> gr.Blocks:
    caps = client.get("/v1/capabilities").json()
    tiers = caps["tiers"]
    default_tier = caps["default_tier"]
    aspects = list(tiers[default_tier]) or ["16:9"]
    default_aspect = caps.get("default_aspect_ratio")
    default_aspect = default_aspect if default_aspect in aspects else aspects[0]
    fps = caps["fps"]
    max_by_tier = caps["frames"]["max_by_tier"]
    warm = caps.get("warm_shapes") or []
    # A profile that serves one shape (the fast one) gets no canvas/length controls.
    fixed = len(tiers) == 1 and len(tiers[default_tier]) == 1 and len(warm) == 1
    max_s = max(max_by_tier.values()) / fps

    def generate(prompt, first_image, last_image, tier, aspect, auto_len, seconds, seed, progress=gr.Progress()):
        if not prompt or not prompt.strip():
            raise gr.Error("enter a prompt")
        body: dict = {"prompt": prompt.strip(), "seed": int(seed)}
        if fixed:
            shape = warm[0]
            body.update(width=shape["width"], height=shape["height"], num_frames=shape["num_frames"])
        else:
            body.update(resolution=tier, aspect_ratio=aspect)
            if not auto_len:
                body["duration_seconds"] = float(seconds)
        images = []
        if first_image:
            images.append({"image": _b64(first_image), "position": "first"})
        if last_image:
            images.append({"image": _b64(last_image), "position": "last"})
        if images:
            body["image_prompts"] = images

        job = client.post("/v1/videos/generations", body)
        job_id = job["id"]
        t0 = time.time()
        while True:
            s = client.get(f"/v1/videos/generations/{job_id}").json()
            if s["status"] in ("completed", "failed", "cancelled"):
                break
            where = f"queue position {s['queue_position']}" if s["status"] == "queued" else s["phase"]
            progress(s.get("progress") or 0.0, desc=f"{where} ({time.time() - t0:.0f} s)")
            time.sleep(0.5)
        if s["status"] != "completed":
            raise gr.Error(f"generation {s['status']}: {s.get('error')}")

        out = Path(tempfile.mkdtemp(prefix="ltx25_")) / f"{job_id}.mp4"
        out.write_bytes(client.get(f"/v1/videos/generations/{job_id}/download").content)
        res = s["result"]
        info = (
            f"{res['width']}x{res['height']}, {res['num_frames']} frames ({res['duration_s']} s) at {fps} fps, "
            f"seed {res['seed']}; server time {s['timings'].get('total_s', s['elapsed_s'])} s"
        )
        return str(out), info

    with gr.Blocks(title="LTX-2.5 on Tenstorrent") as demo:
        gr.Markdown(
            f"## LTX-2.5 distilled on Tenstorrent QuietBox 2\n"
            f"Text (and optional first/last frame) to video with a synchronized soundtrack. "
            f"Profile `{caps['profile']}` ({caps['precision']})."
        )
        with gr.Row():
            with gr.Column():
                prompt = gr.Textbox(
                    label="Prompt", lines=4, placeholder="Describe the scene, the motion and the sound."
                )
                with gr.Row():
                    first_image = gr.Image(label="First frame (optional)", type="filepath", height=160)
                    last_image = gr.Image(label="Last frame (optional)", type="filepath", height=160)
                with gr.Row(visible=not fixed):
                    tier = gr.Dropdown(list(tiers), value=default_tier, label="Resolution")
                    aspect = gr.Dropdown(aspects, value=default_aspect, label="Aspect ratio")
                with gr.Row(visible=not fixed):
                    auto_len = gr.Checkbox(value=True, label="Auto length (the model picks 2.7-4.4 s)")
                    seconds = gr.Slider(1.0, max_s, value=5.0, step=0.5, label="Length (s)", interactive=True)
                seed = gr.Number(value=10, precision=0, label="Seed")
                go = gr.Button("Generate", variant="primary")
            with gr.Column():
                video = gr.Video(label="Result", autoplay=True)
                info = gr.Markdown()
        tier.change(
            lambda t, a: gr.update(choices=list(tiers[t]), value=a if a in tiers[t] else next(iter(tiers[t]))),
            inputs=[tier, aspect],
            outputs=[aspect],
        )
        gr.Examples(EXAMPLES, inputs=[prompt])
        go.click(
            generate,
            inputs=[prompt, first_image, last_image, tier, aspect, auto_len, seconds, seed],
            outputs=[video, info],
            concurrency_limit=1,
        )
        gr.Markdown(
            "Describe the sound as well as the picture: quiet scenes come out near silent. "
            "One request runs at a time; others wait in the server's queue."
        )
    return demo


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default=os.environ.get("LTX_URL", "http://localhost:20000"), help="server base URL")
    ap.add_argument("--host", default="0.0.0.0", help="address the demo listens on")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--share", action="store_true", help="also publish a temporary gradio.live link")
    args = ap.parse_args()
    client = Client(args.url, os.environ.get("LTX_API_KEY"))
    health = client.get("/v1/health").json()
    if not health.get("ready"):
        raise SystemExit(f"server at {args.url} is not ready yet: {health.get('status')}")
    build(client).queue(max_size=8).launch(server_name=args.host, server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
