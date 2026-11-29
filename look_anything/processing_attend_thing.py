
import re

BOX_OPEN, BOX_CLOSE = "<box>", "</box>"
_BOX_RE = re.compile(r"(.*?)\s*<box>\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*</box>", re.S)


def format_target(label: str, bbox_xywh, img_w: int, img_h: int) -> str:
    x, y, w, h = bbox_xywh
    x1 = round(1000 * x / img_w)
    y1 = round(1000 * y / img_h)
    x2 = round(1000 * (x + w) / img_w)
    y2 = round(1000 * (y + h) / img_h)
    clamp = lambda v: max(0, min(999, v))
    return f"{label} {BOX_OPEN}{clamp(x1)},{clamp(y1)},{clamp(x2)},{clamp(y2)}{BOX_CLOSE}"


def parse_answer(text: str):
    m = _BOX_RE.search(text)
    if not m:
        return text.strip(), None
    label = m.group(1).strip()
    box = [int(m.group(i)) for i in range(2, 6)]
    return label, box


def build_chat_text(processor, prompt: str, with_image: bool = True) -> str:
    content = ([{"type": "image"}] if with_image else []) + [
        {"type": "text", "text": prompt}
    ]
    messages = [{"role": "user", "content": content}]
    return processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


__all__ = ["format_target", "parse_answer", "build_chat_text", "BOX_OPEN", "BOX_CLOSE"]
