
from __future__ import annotations

import json
import re
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoProcessor

from .modeling_attend_thing import AttendThingForGaze
from .processing_attend_thing import build_chat_text


_CONFIG_OVERRIDES = (
    "decoder_dim", "decoder_depth", "decoder_grid_size", "num_query_tokens_per_head",
    "world_knowledge_heads", "lambda_lm", "lambda_gaze_heatmap", "lambda_head_mask",
    "lambda_depth", "enable_query_localization", "lambda_point", "lambda_box",
    "lambda_gaze_direction", "lambda_lm_location", "gaze_direction_min_norm",
    "enable_heatmap_vision_cross_attn", "heatmap_cross_attn_depth",
    "lambda_heatmap_coord", "heatmap_coord_temperature", "heatmap_coordinate_mode",
    "gaze_heatmap_loss_type", "heatmap_decoder_type", "heatmap_conv_grid",
    "enable_heatmap_query_cross_attn", "heatmap_query_cross_attn_detach_head",
    "heatmap_vision_source", "point_loss_type", "point_huber_delta",
    "enable_point_vision_cross_attn", "point_cross_attn_depth",
    "allow_gaze_attend_head", "use_structured_attention", "share_queries",
    "enable_vision_lora", "vision_lora_rank", "vision_lora_alpha",
)
_LOCALIZATION_TASKS = {"GTL", "GTL_POINT", "GTL_BOX", "GTL_B2P"}
_POINT_PATTERN = re.compile(r"\(\s*(-?\d+)\s*,\s*(-?\d+)\s*\)")
_BOX_PATTERN = re.compile(r"\[\s*(-?\d+)\s*,\s*(-?\d+)\s*,\s*(-?\d+)\s*,\s*(-?\d+)\s*\]")


def _checkpoint_dirs(checkpoint: str | Path) -> tuple[Path, Path]:
    root = Path(checkpoint).expanduser().resolve()
    if root.name == "backbone":
        root = root.parent
    backbone = root / "backbone"
    if not backbone.is_dir() or not (root / "attend_thing_aux.pt").is_file():
        raise FileNotFoundError(
            f"checkpoint requires backbone/ and attend_thing_aux.pt under {root}"
        )
    return backbone, root


def load_processor(checkpoint: str | Path, *, min_pixels: int, max_pixels: int):
    backbone, root = _checkpoint_dirs(checkpoint)
    source = root if (root / "processor_config.json").is_file() or (
        root / "tokenizer_config.json"
    ).is_file() else backbone
    processor = AutoProcessor.from_pretrained(str(source), local_files_only=True)
    processor.tokenizer.padding_side = "left"
    if hasattr(processor.image_processor, "min_pixels"):
        processor.image_processor.min_pixels = min_pixels
        processor.image_processor.max_pixels = max_pixels
    return processor


def load_model(
    checkpoint: str | Path, *, device: str | torch.device = "cuda",
    dtype: torch.dtype = torch.bfloat16, attn_implementation: str = "sdpa",
) -> AttendThingForGaze:
    backbone, root = _checkpoint_dirs(checkpoint)
    config_path = root / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8")) if config_path.is_file() else {}
    overrides = {key: config[key] for key in _CONFIG_OVERRIDES if key in config}
    model = AttendThingForGaze.from_pretrained(
        str(backbone), dtype=dtype, attn_implementation=attn_implementation, **overrides,
    )
    if model.config.enable_vision_lora:
        model.ensure_vision_lora()
    state = torch.load(root / "attend_thing_aux.pt", map_location="cpu", weights_only=True)
    model.load_auxiliary_state_dict(state)
    model.to(device)
    model.eval()
    model.backbone.config.use_cache = True
    return model


def _point_text(point: list[float]) -> str:
    return f"({round(point[0] * 1000)},{round(point[1] * 1000)})"


def _box_text(box: list[float]) -> str:
    return "[" + ",".join(str(round(v * 1000)) for v in box) + "]"


def _heatmap_points(logits: torch.Tensor, mode: str) -> tuple[list[float], list[float]]:
    h, w = logits.shape
    y, x = divmod(int(logits.reshape(-1).argmax().item()), w)
    argmax = [x / float(w), y / float(h)]
    prob = torch.softmax(logits.float().reshape(-1), dim=0).reshape(h, w)
    if mode == "legacy":
        xs = torch.linspace(0.0, 1.0, w, device=prob.device, dtype=prob.dtype)
        ys = torch.linspace(0.0, 1.0, h, device=prob.device, dtype=prob.dtype)
    elif mode == "gazelle":
        xs = torch.arange(w, device=prob.device, dtype=prob.dtype) / float(w)
        ys = torch.arange(h, device=prob.device, dtype=prob.dtype) / float(h)
    else:
        raise ValueError(f"unknown heatmap_coordinate_mode: {mode}")
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
    expectation = [float((prob * grid_x).sum().item()), float((prob * grid_y).sum().item())]
    return argmax, expectation


def _encode_image(processor, image: Image.Image, prompt: str, device: str | torch.device):
    text = build_chat_text(processor, prompt)
    encoded = processor(text=[text], images=[image], return_tensors="pt")
    return {key: val.to(device) if hasattr(val, "to") else val for key, val in encoded.items()}


def _generate(model, processor, encoded: dict, max_new_tokens: int) -> str:
    generated = model.generate_answer(
        input_ids=encoded["input_ids"], attention_mask=encoded.get("attention_mask"),
        pixel_values=encoded.get("pixel_values"),
        image_grid_thw=encoded.get("image_grid_thw"),
        max_new_tokens=max_new_tokens,
        eos_token_id=processor.tokenizer.eos_token_id, use_cache=True,
    )
    return processor.tokenizer.decode(generated[0], skip_special_tokens=True)


@torch.inference_mode()
def infer_image(
    model: AttendThingForGaze, processor, image: Image.Image, prompt: str, *,
    task: str, device: str | torch.device, max_new_tokens: int,
    include_heatmap: bool = False, output_modalities: tuple[str, ...] | None = None,
) -> dict:
    image = image.convert("RGB")
    encoded = _encode_image(processor, image, prompt, device)
    selected = set(output_modalities) if output_modalities is not None else None
    result = {"task": task, "image_width": image.width, "image_height": image.height}
    need_aux = (
        task in _LOCALIZATION_TASKS and (
            selected is None or include_heatmap or bool(selected & {"heatmap", "head_mask", "query_point", "query_bbox"})
        )
    ) or (selected is not None and "head_mask" in selected)
    if need_aux:
        need_heatmap = task in _LOCALIZATION_TASKS and (
            selected is None or include_heatmap or "heatmap" in selected
        )
        outputs = model(
            input_ids=encoded["input_ids"],
            attention_mask=encoded.get("attention_mask"),
            pixel_values=encoded.get("pixel_values"),
            image_grid_thw=encoded.get("image_grid_thw"),
            answer_input_ids=None, compute_lm_loss=False,
            compute_auxiliary=True, compute_gaze_heatmap=need_heatmap,
            auxiliary_heads=tuple(
                head for head, enabled in (
                    ("heatmap", need_heatmap),
                    ("head_mask", selected is not None and "head_mask" in selected),
                    ("point", selected is None or "query_point" in selected),
                    ("box", selected is None or "query_bbox" in selected),
                ) if enabled
            ),
            return_predictions=True,
        )
        predictions = outputs.get("predictions") or {}
        head_logits = predictions.get("head_mask_logits")
        if head_logits is not None and selected is not None and "head_mask" in selected:
            result["head_mask"] = torch.sigmoid(head_logits[0, 0].float()).cpu().tolist()
        point = predictions.get("point")
        if point is not None and (selected is None or "query_point" in selected):
            xy = [float(v) for v in point[0].float().tolist()]
            result.update(query_point_xy01=xy, query_point_text=_point_text(xy))
        box = predictions.get("box")
        if box is not None and (selected is None or "query_bbox" in selected):
            xyxy = [float(v) for v in box[0].float().tolist()]
            result.update(query_box_xy01=xyxy, query_box_text=_box_text(xyxy))
        logits = predictions.get("gaze_heatmap_logits")
        if logits is not None and need_heatmap:
            argmax, expectation = _heatmap_points(
                logits[0, 0].float(),
                getattr(model.config, "heatmap_coordinate_mode", "legacy"),
            )
            result.update(
                heatmap_size=int(logits.shape[-1]),
                heatmap_argmax_xy01=argmax, heatmap_argmax_text=_point_text(argmax),
                heatmap_expectation_xy01=expectation,
                heatmap_expectation_text=_point_text(expectation),
            )
            if include_heatmap or selected is not None:
                result["heatmap"] = torch.sigmoid(logits[0, 0].float()).cpu().tolist()

    if selected is None or "text" in selected:
        answer = _generate(model, processor, encoded, max_new_tokens)
        result["prediction"] = answer
        if task in {"GTL", "GTL_POINT", "GTL_B2P"}:
            match = _POINT_PATTERN.search(answer)
            result["text_point_xy1000"] = [int(v) for v in match.groups()] if match else None
        elif task in {"GTL_BOX", "GSL"}:
            boxes = [list(map(int, match.groups())) for match in _BOX_PATTERN.finditer(answer)]
            result["text_bboxes_xy1000"] = boxes
            result["text_bbox_xy1000"] = boxes[0] if boxes else None
    return result
