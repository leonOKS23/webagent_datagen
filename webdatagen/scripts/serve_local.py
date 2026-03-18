#!/usr/bin/env python3
"""
Minimal OpenAI-compatible /v1/chat/completions server backed by a local
HuggingFace VL (vision-language) or text-only model.

Usage:
    python scripts/serve_local.py                                          # default: Qwen3-VL-8B
    python scripts/serve_local.py --model Qwen/Qwen2.5-VL-7B-Instruct     # smaller VL
    python scripts/serve_local.py --model Qwen/Qwen3-8B                    # text-only
    python scripts/serve_local.py --port 8234                              # custom port

The server implements just enough of the OpenAI API for webdatagen's engine.
Accepts multimodal messages (image_url with base64 data URIs).
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import sys
import time
import uuid
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any

DEFAULT_MODEL = "Qwen/Qwen3-VL-8B-Instruct"
DEFAULT_PORT = 8234


def _is_vl_model(name: str) -> bool:
    return "vl" in name.lower() or "vision" in name.lower()


def load_model(model_name: str) -> dict[str, Any]:
    """Load model + tokenizer/processor. Returns a dict with all needed objects."""
    import torch

    # Qwen2/3 VL models use Conv3D in their vision encoder.
    # Conv3D is not supported on MPS before PyTorch 2.3, so force CPU for those.
    _qwen_vl = any(x in model_name.lower() for x in ("qwen2.5-vl", "qwen2-vl", "qwen3-vl"))
    if torch.cuda.is_available():
        device_map = "auto"
        dtype = torch.float16
        device_label = f"CUDA ({torch.cuda.get_device_name(0)})"
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available() and not _qwen_vl:
        device_map = "mps"
        dtype = torch.float16
        device_label = "Apple MPS"
    else:
        device_map = "cpu"
        dtype = torch.float32
        device_label = "CPU" + (" (Qwen VL: Conv3D not on MPS < 2.3)" if _qwen_vl else " (slow!)")

    is_vl = _is_vl_model(model_name)
    print(f"Loading {'VL' if is_vl else 'text'} model: {model_name} → {device_label}, dtype={dtype}")

    if is_vl:
        from transformers import AutoProcessor, AutoModelForImageTextToText

        processor = AutoProcessor.from_pretrained(model_name, trust_remote_code=True, use_fast=False)
        model = AutoModelForImageTextToText.from_pretrained(
            model_name,
            torch_dtype=dtype,
            device_map=device_map,
            trust_remote_code=True,
        )
        model.eval()
        return {"model": model, "processor": processor, "is_vl": True}
    else:
        from transformers import AutoTokenizer, AutoModelForCausalLM

        tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=dtype,
            device_map=device_map,
            trust_remote_code=True,
        )
        model.eval()
        return {"model": model, "tokenizer": tokenizer, "is_vl": False}


# ---------------------------------------------------------------------------
# Image utilities
# ---------------------------------------------------------------------------

def _extract_images_from_messages(messages: list[dict[str, Any]]) -> list[Any]:
    """Extract PIL images from OpenAI-format messages with base64 image_url."""
    from PIL import Image

    images = []
    for msg in messages:
        content = msg.get("content")
        if not isinstance(content, list):
            continue
        for part in content:
            if part.get("type") != "image_url":
                continue
            url = part.get("image_url", {}).get("url", "")
            if url.startswith("data:"):
                # data:image/png;base64,<data>
                header, b64data = url.split(",", 1)
                img_bytes = base64.b64decode(b64data)
                images.append(Image.open(io.BytesIO(img_bytes)).convert("RGB"))
    return images


def _messages_to_qwen_vl(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert OpenAI multimodal messages to Qwen VL processor format."""
    out = []
    for msg in messages:
        content = msg.get("content")
        if isinstance(content, str):
            out.append({"role": msg["role"], "content": [{"type": "text", "text": content}]})
            continue
        if isinstance(content, list):
            parts = []
            for part in content:
                if part.get("type") == "text":
                    parts.append({"type": "text", "text": part["text"]})
                elif part.get("type") == "image_url":
                    # Qwen processor expects {"type": "image"} as a placeholder
                    parts.append({"type": "image"})
            out.append({"role": msg["role"], "content": parts})
            continue
        out.append(msg)
    return out


# ---------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------

def _chat_template_kwargs(processor_or_tokenizer: Any) -> dict[str, Any]:
    """Return extra kwargs for apply_chat_template (e.g. Qwen3's enable_thinking)."""
    import inspect
    sig = inspect.signature(processor_or_tokenizer.apply_chat_template)
    if "enable_thinking" in sig.parameters:
        return {"enable_thinking": False}
    return {}


def generate_vl(
    ctx: dict[str, Any],
    messages: list[dict[str, Any]],
    temperature: float,
    max_new_tokens: int,
) -> dict[str, Any]:
    """Generate with a VL model."""
    import torch

    model = ctx["model"]
    processor = ctx["processor"]
    images = _extract_images_from_messages(messages)
    qwen_msgs = _messages_to_qwen_vl(messages)

    text = processor.apply_chat_template(
        qwen_msgs, tokenize=False, add_generation_prompt=True,
        **_chat_template_kwargs(processor),
    )

    if images:
        inputs = processor(text=[text], images=images, padding=True, return_tensors="pt")
    else:
        inputs = processor(text=[text], padding=True, return_tensors="pt")
    inputs = inputs.to(model.device)
    prompt_tokens = inputs["input_ids"].shape[1]

    # Hard-truncate to model's max context to avoid OOM on long pages.
    max_ctx = getattr(model.config, "max_position_embeddings", 8192)
    safe_limit = max(256, max_ctx - max_new_tokens - 64)
    if prompt_tokens > safe_limit:
        print(f"  ⚠ Truncating prompt from {prompt_tokens} → {safe_limit} tokens (model max={max_ctx})")
        inputs["input_ids"] = inputs["input_ids"][:, -safe_limit:]
        if "attention_mask" in inputs:
            inputs["attention_mask"] = inputs["attention_mask"][:, -safe_limit:]
        if "pixel_values" not in inputs:
            pass  # text-only truncation is straightforward
        prompt_tokens = safe_limit

    gen_kwargs: dict[str, Any] = {"max_new_tokens": max_new_tokens}
    if temperature <= 0.01:
        gen_kwargs["do_sample"] = False
    else:
        gen_kwargs["do_sample"] = True
        gen_kwargs["temperature"] = temperature

    with torch.no_grad():
        output_ids = model.generate(**inputs, **gen_kwargs)

    new_ids = output_ids[0][prompt_tokens:]
    text_out = processor.decode(new_ids, skip_special_tokens=True)
    return _make_response(ctx, text_out, prompt_tokens, len(new_ids))


def generate_text(
    ctx: dict[str, Any],
    messages: list[dict[str, Any]],
    temperature: float,
    max_new_tokens: int,
) -> dict[str, Any]:
    """Generate with a text-only model."""
    import torch

    model = ctx["model"]
    tokenizer = ctx["tokenizer"]

    # Flatten multimodal messages to text-only (drop images)
    flat = []
    for msg in messages:
        content = msg.get("content")
        if isinstance(content, str):
            flat.append(msg)
        elif isinstance(content, list):
            texts = [p["text"] for p in content if p.get("type") == "text"]
            flat.append({"role": msg["role"], "content": "\n".join(texts)})
        else:
            flat.append(msg)

    text = tokenizer.apply_chat_template(
        flat, tokenize=False, add_generation_prompt=True,
        **_chat_template_kwargs(tokenizer),
    )
    inputs = tokenizer(text, return_tensors="pt").to(model.device)
    prompt_tokens = inputs["input_ids"].shape[1]

    gen_kwargs: dict[str, Any] = {"max_new_tokens": max_new_tokens}
    if temperature <= 0.01:
        gen_kwargs["do_sample"] = False
    else:
        gen_kwargs["do_sample"] = True
        gen_kwargs["temperature"] = temperature

    with torch.no_grad():
        output_ids = model.generate(**inputs, **gen_kwargs)

    new_ids = output_ids[0][prompt_tokens:]
    text_out = tokenizer.decode(new_ids, skip_special_tokens=True)
    return _make_response(ctx, text_out, prompt_tokens, len(new_ids))


def _make_response(ctx: dict[str, Any], text: str, prompt_tokens: int, completion_tokens: int) -> dict[str, Any]:
    name = ""
    if ctx.get("processor"):
        name = getattr(ctx["processor"], "name_or_path", "") or ""
    if not name and ctx.get("tokenizer"):
        name = getattr(ctx["tokenizer"], "name_or_path", "") or ""
    return {
        "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": name or "local",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens, "total_tokens": prompt_tokens + completion_tokens},
    }


# ---------------------------------------------------------------------------
# HTTP Server
# ---------------------------------------------------------------------------

class Handler(BaseHTTPRequestHandler):
    ctx: dict[str, Any] = {}

    def do_POST(self) -> None:
        if self.path.rstrip("/") not in ("/v1/chat/completions", "/chat/completions"):
            self._reply(404, {"error": "not found"})
            return

        try:
            length = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(length))
        except Exception as exc:
            self._reply(400, {"error": f"bad request: {exc}"})
            return

        messages = body.get("messages", [])
        temperature = float(body.get("temperature", 0))
        max_tokens = min(int(body.get("max_tokens", 512)), 512)

        has_images = any(
            isinstance(m.get("content"), list) and any(p.get("type") == "image_url" for p in m["content"])
            for m in messages
        )
        print(f"  → {len(messages)} msg(s), temp={temperature}, max_tok={max_tokens}, images={has_images}")
        start = time.time()

        try:
            if self.ctx.get("is_vl"):
                response = generate_vl(self.ctx, messages, temperature, max_tokens)
            else:
                response = generate_text(self.ctx, messages, temperature, max_tokens)
        except Exception as exc:
            import traceback
            traceback.print_exc()
            self._reply(500, {"error": str(exc)})
            return

        elapsed = time.time() - start
        comp_text = response["choices"][0]["message"]["content"]
        usage = response["usage"]
        print(
            f"  ✓ {usage['completion_tokens']} tok in {elapsed:.1f}s "
            f"({usage['completion_tokens']/max(elapsed,0.01):.0f} tok/s) "
            f"| {comp_text[:120]}..."
        )
        self._reply(200, response)

    def do_GET(self) -> None:
        if self.path.rstrip("/") in ("/v1/models", "/models"):
            self._reply(200, {"data": [{"id": "local", "object": "model"}]})
            return
        if self.path.rstrip("/") in ("/health", "/"):
            self._reply(200, {"status": "ok"})
            return
        self._reply(404, {"error": "not found"})

    def _reply(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, fmt: str, *args: Any) -> None:
        pass


def main() -> None:
    parser = argparse.ArgumentParser(description="Local OpenAI-compatible LLM server (text + vision)")
    parser.add_argument("--model", default=DEFAULT_MODEL, help=f"HuggingFace model ID (default: {DEFAULT_MODEL})")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help=f"Port (default: {DEFAULT_PORT})")
    parser.add_argument("--host", default="127.0.0.1")
    args = parser.parse_args()

    ctx = load_model(args.model)
    Handler.ctx = ctx

    server = HTTPServer((args.host, args.port), Handler)
    print(f"\nServing at http://{args.host}:{args.port}/v1/chat/completions")
    print("Press Ctrl+C to stop.\n")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down.")
        server.server_close()


if __name__ == "__main__":
    main()
