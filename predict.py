
from __future__ import annotations

import argparse
import json
from io import BytesIO
from pathlib import Path

import torch
from PIL import Image

from look_anything.inference import infer_image, load_model, load_processor

DEFAULT_CHECKPOINT = Path(__file__).resolve().parent / "checkpoints" / "LA-2B"
DEFAULT_CONFIG = Path(__file__).resolve().parent / "inference_config.json"
MAX_IMAGE_BYTES = 12 * 1024 * 1024
MAX_IMAGE_PIXELS = 16_000_000
MAX_PROMPT_CHARS = 4096
MAX_NEW_TOKENS = 512
OUTPUT_MODALITIES = frozenset({"heatmap", "head_mask", "query_point", "query_bbox", "text"})
TASKS = frozenset({"GTL", "GTL_POINT", "GTL_BOX", "GTL_B2P", "GTD", "GSL", "GSD", "GCD", "GDO", "GDR"})


def decode_image(data: bytes) -> Image.Image:
    if not data or len(data) > MAX_IMAGE_BYTES:
        raise ValueError(f"image must be between 1 and {MAX_IMAGE_BYTES} bytes")
    try:
        with Image.open(BytesIO(data)) as source:
            width, height = source.size
            if width * height > MAX_IMAGE_PIXELS:
                raise ValueError(f"image must have at most {MAX_IMAGE_PIXELS} pixels")
            return source.convert("RGB")
    except (OSError, Image.DecompressionBombError) as exc:
        raise ValueError("invalid image") from exc


class Predictor:
    def __init__(
        self,
        checkpoint: str | Path = DEFAULT_CHECKPOINT,
        *,
        device: str | None = None,
        dtype: str | None = None,
        min_pixels: int = 28 * 28 * 16,
        max_pixels: int = 28 * 28 * 576,
    ) -> None:
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        dtype = dtype or ("fp32" if self.device == "cpu" else "bf16")
        if dtype not in {"bf16", "fp16", "fp32"}:
            raise ValueError("dtype must be bf16, fp16 or fp32")
        if not 0 < min_pixels <= max_pixels:
            raise ValueError("min_pixels and max_pixels must be positive and ordered")
        self.processor = load_processor(checkpoint, min_pixels=min_pixels, max_pixels=max_pixels)
        self.model = load_model(
            checkpoint,
            device=self.device,
            dtype={"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[dtype],
        )

    def predict(
        self,
        image: Image.Image,
        prompt: str,
        *,
        task: str = "GTL_POINT",
        max_new_tokens: int = 128,
        include_heatmap: bool = False,
        output_modalities: list[str] | None = None,
    ) -> dict:
        if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > MAX_PROMPT_CHARS:
            raise ValueError(f"prompt must contain 1..{MAX_PROMPT_CHARS} characters")
        if not isinstance(task, str) or task.upper() not in TASKS:
            raise ValueError(f"task must be one of: {', '.join(sorted(TASKS))}")
        task = task.upper()
        if type(max_new_tokens) is not int or not 1 <= max_new_tokens <= MAX_NEW_TOKENS:
            raise ValueError(f"max_new_tokens must be between 1 and {MAX_NEW_TOKENS}")
        if type(include_heatmap) is not bool:
            raise ValueError("include_heatmap must be a boolean")
        if image.width * image.height > MAX_IMAGE_PIXELS:
            raise ValueError(f"image must have at most {MAX_IMAGE_PIXELS} pixels")
        if output_modalities is not None:
            if not isinstance(output_modalities, list) or not output_modalities or (
                any(not isinstance(modality, str) or modality not in OUTPUT_MODALITIES
                    for modality in output_modalities)
            ):
                raise ValueError("output_modalities must be a nonempty list of supported modalities")
            selected = set(output_modalities)
            if task not in {"GTL", "GTL_POINT", "GTL_BOX", "GTL_B2P"} and selected - {"text", "head_mask"}:
                raise ValueError(f"{task} only supports text and head_mask output")
        return infer_image(
            self.model, self.processor, image, prompt.strip(), task=task,
            device=self.device, max_new_tokens=max_new_tokens,
            include_heatmap=include_heatmap,
            output_modalities=tuple(output_modalities) if output_modalities is not None else None,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Single-image LookAnything inference")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="JSON settings (default: inference_config.json)")
    parser.add_argument("--image", type=Path, help="overrides image in the settings file")
    parser.add_argument("--prompt", help="overrides prompt in the settings file")
    parser.add_argument("--task", help="overrides task in the settings file")
    parser.add_argument("--checkpoint", type=Path, help="overrides checkpoint in the settings file")
    parser.add_argument("--device", help="cuda, cuda:N, cpu, or auto")
    parser.add_argument("--dtype", choices=("bf16", "fp16", "fp32", "auto"))
    parser.add_argument("--min-pixels", type=int)
    parser.add_argument("--max-pixels", type=int)
    parser.add_argument("--max-new-tokens", type=int)
    parser.add_argument("--include-heatmap", action=argparse.BooleanOptionalAction, default=None)
    args = parser.parse_args()
    config_path = args.config.expanduser().resolve()
    try:
        settings = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        parser.error(f"cannot read inference config {config_path}: {exc}")
    if not isinstance(settings, dict):
        parser.error("inference config must be a JSON object")
    allowed = {"image", "checkpoint", "device", "dtype", "task", "prompt",
               "min_pixels", "max_pixels", "max_new_tokens", "output_modalities",
               "include_heatmap"}
    unknown = set(settings) - allowed
    if unknown:
        parser.error(f"unknown inference config keys: {', '.join(sorted(unknown))}")

    def option(name: str, default=None):
        value = getattr(args, name, None)
        return value if value is not None else settings.get(name, default)

    def path_option(name: str, default=None) -> Path | None:
        value = getattr(args, name, None)
        if value is not None:
            return value.expanduser()
        raw = settings.get(name, default)
        if raw is None or raw == "":
            return None
        if not isinstance(raw, str):
            parser.error(f"{name} in the config must be a path string")
        path = Path(raw).expanduser()
        return path if path.is_absolute() else config_path.parent / path

    image_path = path_option("image")
    if image_path is None:
        parser.error("set image in inference_config.json or pass --image /path/to/image.jpg")
    if not image_path.is_file():
        parser.error(f"image not found: {image_path}")
    if image_path.stat().st_size > MAX_IMAGE_BYTES:
        parser.error(f"image must be at most {MAX_IMAGE_BYTES} bytes")
    image = decode_image(image_path.read_bytes())
    prompt = option("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        parser.error("set a nonempty prompt in the config or pass --prompt")
    device, dtype = option("device", "auto"), option("dtype", "auto")
    if device == "auto":
        device = None
    if dtype == "auto":
        dtype = None
    predictor = Predictor(
        path_option("checkpoint", "checkpoints/LA-2B") or DEFAULT_CHECKPOINT,
        device=device, dtype=dtype,
        min_pixels=option("min_pixels", 28 * 28 * 16),
        max_pixels=option("max_pixels", 28 * 28 * 576),
    )
    print(json.dumps(predictor.predict(
        image, prompt, task=option("task", "GTL_POINT"),
        max_new_tokens=option("max_new_tokens", 128),
        include_heatmap=option("include_heatmap", False),
        output_modalities=option("output_modalities"),
    ), ensure_ascii=False))


if __name__ == "__main__":
    main()
