"""Serve the released checkpoint on one GPU through a loopback HTTP endpoint.

POST /generate with {"image_base64": "...", "instruction": "..."}.
The server always supplies the checkpoint's verified system prompt.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

MODEL_ID = "luca0621/appgen-qwen3-uedgrpo-ngc-amex-pbrs-v32r12-step100"
MODEL_REVISION = "58be2eec39b1f31291347b9153e55d7ccec91b5d"
PROMPT_SHA256 = "59ac91119c8b6f2aa92395b6a8507f5a6a82e407799b5104a7d3b82368f8caba"


def verified_prompt(model_dir: Path) -> str:
    prompt = (model_dir / "appgen_system_prompt.txt").read_bytes()
    if hashlib.sha256(prompt).hexdigest() != PROMPT_SHA256:
        raise ValueError("Checkpoint system prompt does not match the release pin")
    return prompt.decode("utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8027)
    parser.add_argument("--host", default="127.0.0.1",
                        help="Use 0.0.0.0 only inside a container with a loopback-only published port")
    parser.add_argument("--reserve-gib", type=int, default=0,
                        help="Reserve GPU memory while downloading, then release it after model load")
    args = parser.parse_args()
    import torch

    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expose exactly one GPU with CUDA_VISIBLE_DEVICES or Docker --gpus")
    reservation = None
    if args.reserve_gib:
        reservation = torch.empty(args.reserve_gib * 1024**3, dtype=torch.uint8, device="cuda:0")
    print(json.dumps({"event": "gpu_acquired", "visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
                      "gpu": torch.cuda.get_device_name(0), "reserved_gib": args.reserve_gib}), flush=True)
    from huggingface_hub import snapshot_download
    from PIL import Image
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    model_dir = Path(snapshot_download(MODEL_ID, revision=MODEL_REVISION))
    prompt = verified_prompt(model_dir)
    print(f"Loading pinned checkpoint from {model_dir}", flush=True)
    processor = AutoProcessor.from_pretrained(model_dir, local_files_only=True)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        model_dir, torch_dtype=torch.bfloat16, device_map="cuda:0",
        attn_implementation="sdpa", local_files_only=True,
    ).eval()
    model.config.text_config.use_cache = True
    model.generation_config.use_cache = True
    model.generation_config.do_sample = False
    model.generation_config.temperature = None
    model.generation_config.top_p = None
    model.generation_config.top_k = None
    del reservation
    torch.cuda.empty_cache()
    inference_lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def reply(self, status, payload):
            body = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path != "/health":
                return self.reply(404, {"error": "Use /health or POST /generate"})
            self.reply(200, {"ready": True, "model": MODEL_ID, "revision": MODEL_REVISION,
                             "prompt_sha256": PROMPT_SHA256, "device": "cuda:0",
                             "visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
                             "allocated_gib": torch.cuda.memory_allocated() / 1024**3})

        def do_POST(self):
            if self.path != "/generate":
                return self.reply(404, {"error": "Use POST /generate"})
            try:
                size = int(self.headers.get("Content-Length", 0))
                if not 0 < size <= 32 * 1024**2:
                    raise ValueError("Request must be between 1 byte and 32 MiB")
                payload = json.loads(self.rfile.read(size))
                image = Image.open(io.BytesIO(base64.b64decode(payload["image_base64"], validate=True))).convert("RGB")
                instruction = payload["instruction"]
                if not isinstance(instruction, str) or not instruction.strip():
                    raise ValueError("instruction must be a nonempty string")
                max_new_tokens = int(payload.get("max_new_tokens", 256))
                if not 1 <= max_new_tokens <= 4096:
                    raise ValueError("max_new_tokens must be in [1, 4096]")
                messages = [
                    {"role": "system", "content": prompt},
                    {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": instruction}]},
                ]
                with inference_lock, torch.inference_mode():
                    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                    inputs = processor(text=[text], images=[image], max_pixels=2629536,
                                       return_tensors="pt").to("cuda:0")
                    if inputs.input_ids.shape[1] > 8192:
                        raise ValueError("Input exceeds the 8192-token evaluation context")
                    output = model.generate(**inputs, max_new_tokens=max_new_tokens)
                    response = processor.batch_decode(output[:, inputs.input_ids.shape[1]:],
                                                       skip_special_tokens=True)[0]
                self.reply(200, {"response": response, "model_revision": MODEL_REVISION})
            except (KeyError, ValueError, TypeError, OSError) as exc:
                self.reply(400, {"error": str(exc)})
            except Exception as exc:
                self.reply(500, {"error": type(exc).__name__})
                raise

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(json.dumps({"event": "model_ready", "endpoint": f"http://{args.host}:{args.port}",
                      "revision": MODEL_REVISION}), flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
