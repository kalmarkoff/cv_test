from pathlib import Path

import torch
from PIL import Image
from torchvision.ops import nms
from tqdm import tqdm
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

MODEL_ID = "IDEA-Research/grounding-dino-tiny"
PROMPT = "car. truck. bus. van."

BOX_THRESHOLD = 0.30
TEXT_THRESHOLD = 0.25
NMS_IOU = 0.5

IMAGES_DIR = Path("data/images")
LABELS_DIR = Path("data/labels")
SPLITS = ["train", "gap", "valid", "test"]
CLASS_ID = 0


def get_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


@torch.no_grad()
def detect(model, processor, image: Image.Image, device: str):
    inputs = processor(images=image, text=PROMPT, return_tensors="pt").to(device)
    outputs = model(**inputs)
    result = processor.post_process_grounded_object_detection(
        outputs,
        inputs.input_ids,
        threshold=BOX_THRESHOLD,
        text_threshold=TEXT_THRESHOLD,
        target_sizes=[image.size[::-1]],
    )[0]

    boxes, scores = result["boxes"].cpu(), result["scores"].cpu()
    if len(boxes):
        keep = nms(boxes, scores, NMS_IOU)
        boxes = boxes[keep]
    return boxes


def to_yolo_lines(boxes, w: int, h: int) -> list[str]:
    lines = []
    for x1, y1, x2, y2 in boxes.tolist():
        x1, x2 = max(0.0, x1), min(float(w), x2)
        y1, y2 = max(0.0, y1), min(float(h), y2)
        bw, bh = x2 - x1, y2 - y1
        if bw <= 0 or bh <= 0:
            continue
        xc, yc = x1 + bw / 2, y1 + bh / 2
        lines.append(f"{CLASS_ID} {xc / w:.6f} {yc / h:.6f} {bw / w:.6f} {bh / h:.6f}")
    return lines


def main():
    device = get_device()
    print(f"Loading {MODEL_ID} on {device}")
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(MODEL_ID).to(device).eval()

    for split in SPLITS:
        images = sorted((IMAGES_DIR / split).glob("*.jpg"))
        out_dir = LABELS_DIR / split
        out_dir.mkdir(parents=True, exist_ok=True)

        total_boxes = 0
        for img_path in tqdm(images, desc=split):
            image = Image.open(img_path).convert("RGB")
            boxes = detect(model, processor, image, device)
            lines = to_yolo_lines(boxes, *image.size)
            (out_dir / f"{img_path.stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
            total_boxes += len(lines)

        print(f"[{split}] images={len(images)}, boxes={total_boxes}")


if __name__ == "__main__":
    main()
