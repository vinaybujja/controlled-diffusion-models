"""Web server and interactive API for Controlled Image Synthesis with Diffusion Models.

Serves the interactive web interface and handles real-time diffusion generation requests.
"""

import base64
import io
import json
import os
import sys
from http.server import HTTPServer, SimpleHTTPRequestHandler
from urllib.parse import parse_qs, urlparse

try:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
except Exception:
    pass

import numpy as np
from PIL import Image
import torch

from diffusion.schedules import NoiseScheduler, get_noise_schedule
from diffusion.ddpm import ConditionalDDPM
from models.unet import ConditionalUNet
from models.rewards import BrightnessReward, ContrastReward, SymmetryReward
from utils.datasets import SyntheticShapesDataset, SYNTHETIC_CLASSES, get_class_names


# Global Model Cache
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[+] Server initializing on device: {DEVICE}", flush=True)

# Initialize model
DEMO_MODEL = ConditionalUNet(
    in_channels=1,
    out_channels=1,
    num_classes=5,
    channels=(32, 64, 96),
    emb_dim=96,
).to(DEVICE)

ckpt_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "checkpoints", "model_latest.pt")
if os.path.exists(ckpt_path):
    DEMO_MODEL.load_state_dict(torch.load(ckpt_path, map_location=DEVICE))
    print(f"[+] Loaded trained model weights from {ckpt_path}", flush=True)
else:
    print("[!] Checkpoint not found, using initialized model", flush=True)

DEMO_MODEL.eval()
print("[+] Interactive model ready with trained weights.", flush=True)


def tensor_to_base64_png(tensor: torch.Tensor) -> str:
    """Converts a (Channels, Height, Width) tensor in [-1, 1] to base64 PNG data URL."""
    # Scale to [0, 255]
    norm = torch.clamp((tensor + 1.0) / 2.0, 0.0, 1.0)
    arr = (norm.squeeze().cpu().numpy() * 255.0).astype(np.uint8)
    
    if len(arr.shape) == 2:
        img = Image.fromarray(arr, mode="L")
    else:
        img = Image.fromarray(arr.transpose(1, 2, 0), mode="RGB")
        
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
    return f"data:image/png;base64,{b64}"


class DiffusionRequestHandler(SimpleHTTPRequestHandler):
    """HTTP Request Handler serving static frontend assets and REST API endpoints."""

    def __init__(self, *args, **kwargs):
        # Serve static files from the 'web' subdirectory
        web_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "web")
        super().__init__(*args, directory=web_dir, **kwargs)

    def _send_json_response(self, data: dict, status_code: int = 200):
        response_bytes = json.dumps(data).encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(response_bytes)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()
        self.wfile.write(response_bytes)

    def do_OPTIONS(self):
        self.send_response(200)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path == "/api/status":
            self._send_json_response({
                "status": "online",
                "device": str(DEVICE),
                "classes": SYNTHETIC_CLASSES,
                "schedules": ["cosine", "linear", "sigmoid"],
                "rewards": ["none", "brightness", "contrast", "symmetry"],
            })
            return
        elif parsed.path == "/api/schedules":
            timesteps = 100
            t = np.arange(timesteps).tolist()
            schedules_data = {}
            for name in ["linear", "cosine", "sigmoid"]:
                sched = NoiseScheduler(num_timesteps=timesteps, schedule_type=name)
                betas = sched.betas.cpu().tolist()
                alphas_bar = sched.alphas_cumprod.cpu().tolist()
                snr_db = [
                    float(10.0 * np.log10(max(a / max(1.0 - a, 1e-12), 1e-12)))
                    for a in alphas_bar
                ]
                schedules_data[name] = {
                    "betas": betas,
                    "alphas_bar": alphas_bar,
                    "snr_db": snr_db,
                }
            self._send_json_response({"timesteps": t, "schedules": schedules_data})
            return

        super().do_GET()

    def do_POST(self):
        parsed = urlparse(self.path)
        content_length = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(content_length).decode("utf-8")
        params = json.loads(body) if body else {}

        if parsed.path == "/api/generate":
            self.handle_generate(params)
        elif parsed.path == "/api/compare_schedules":
            self.handle_compare_schedules(params)
        else:
            self._send_json_response({"error": f"Endpoint '{parsed.path}' not found"}, 404)

    def handle_generate(self, params: dict):
        schedule_type = params.get("schedule", "cosine")
        class_idx = int(params.get("class_idx", 0))
        cfg_scale = float(params.get("cfg_scale", 3.0))
        reward_type = params.get("reward_type", "none")
        reward_weight = float(params.get("reward_weight", 0.0))
        timesteps = max(20, min(int(params.get("timesteps", 60)), 300))
        seed = params.get("seed", None)
        return_trajectory = bool(params.get("return_trajectory", True))

        if seed is not None:
            torch.manual_seed(int(seed))

        scheduler = NoiseScheduler(num_timesteps=timesteps, schedule_type=schedule_type, device=str(DEVICE))
        ddpm = ConditionalDDPM(scheduler=scheduler).to(DEVICE)

        reward_fn = None
        if reward_type == "brightness":
            reward_fn = BrightnessReward(target_brightness=0.85)
        elif reward_type == "contrast":
            reward_fn = ContrastReward()
        elif reward_type == "symmetry":
            reward_fn = SymmetryReward()

        classes = torch.tensor([class_idx], device=DEVICE)
        shape = (1, 1, 28, 28)

        final_img, trajectory = ddpm.sample(
            model=DEMO_MODEL,
            shape=shape,
            classes=classes,
            cfg_scale=cfg_scale,
            reward_fn=reward_fn,
            reward_weight=reward_weight,
            return_all_timesteps=True,
            progress_bar=False,
        )

        final_b64 = tensor_to_base64_png(final_img[0])
        
        # Subsample trajectory frames for smooth client-side animation (e.g. 15 frames)
        num_frames = 16
        frame_indices = [int(i) for i in torch.linspace(0, len(trajectory) - 1, num_frames)]
        trajectory_frames = [
            {
                "step": int(timesteps * (1 - idx / (len(trajectory) - 1))),
                "image": tensor_to_base64_png(trajectory[idx][0]),
            }
            for idx in frame_indices
        ]

        self._send_json_response({
            "final_image": final_b64,
            "trajectory": trajectory_frames,
            "params": {
                "schedule": schedule_type,
                "class_idx": class_idx,
                "class_name": SYNTHETIC_CLASSES[class_idx],
                "cfg_scale": cfg_scale,
                "reward_type": reward_type,
                "reward_weight": reward_weight,
                "timesteps": timesteps,
            }
        })

    def handle_compare_schedules(self, params: dict):
        class_idx = int(params.get("class_idx", 0))
        cfg_scale = float(params.get("cfg_scale", 3.0))
        timesteps = max(20, min(int(params.get("timesteps", 50)), 200))
        
        # Use identical initial noise for fair side-by-side comparison
        torch.manual_seed(42)
        init_noise = torch.randn((1, 1, 28, 28), device=DEVICE)
        classes = torch.tensor([class_idx], device=DEVICE)

        results = {}
        for s_type in ["linear", "cosine", "sigmoid"]:
            scheduler = NoiseScheduler(num_timesteps=timesteps, schedule_type=s_type, device=str(DEVICE))
            ddpm = ConditionalDDPM(scheduler=scheduler).to(DEVICE)
            
            # Run sampling starting from the same noise tensor
            img = init_noise.clone()
            for t_int in reversed(range(0, timesteps)):
                img, _ = ddpm.p_sample(
                    model=DEMO_MODEL,
                    x=img,
                    t_int=t_int,
                    classes=classes,
                    cfg_scale=cfg_scale,
                )
            results[s_type] = tensor_to_base64_png(img[0])

        self._send_json_response({
            "class_name": SYNTHETIC_CLASSES[class_idx],
            "comparison": results,
        })


def run_server(port: int = 8000):
    server_address = ("", port)
    httpd = HTTPServer(server_address, DiffusionRequestHandler)
    print("\n" + "=" * 70, flush=True)
    print(f"  [+] CONTROLLED DIFFUSION WEB SERVER RUNNING AT: http://localhost:{port}", flush=True)
    print(f"  [+] Open your browser to interact with the diffusion engine in real time!", flush=True)
    print("=" * 70 + "\n", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n[+] Shutting down server...", flush=True)
        httpd.server_close()


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8000
    run_server(port)
