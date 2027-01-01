"""Image scoring with Smaug-AI-Image-Detector (Apache-2.0, Abacus.AI)."""
import functools
import math

import torch
from PIL import Image, ImageOps

from .device import pick_device

MODEL = "abacusai/Smaug-AI-Image-Detector"
REVISION = "c7c95951e04a87b884a4ad479401b1128c3903bd"

# These must match how the model was trained. The crop layout follows the
# model's own smaug_image_detect.py.
CROP, SHORT_SIDE, VISION_TOKENS = 528, 576, 140


def crops(img, count=3):
    """Square crops from the start, centre and end of the long side (or centre only)."""
    img = ImageOps.exif_transpose(img).convert("RGB")
    short = min(img.size)
    if short > SHORT_SIDE:
        scale, rounding, method = SHORT_SIDE / short, round, Image.Resampling.LANCZOS
    elif short < CROP:
        scale, rounding, method = CROP / short, math.ceil, Image.Resampling.BICUBIC
    else:
        scale = None
    if scale:
        img = img.resize([max(CROP, rounding(side * scale)) for side in img.size], method)

    w, h = img.size
    cx, cy = (w - CROP) // 2, (h - CROP) // 2
    if count == 1:
        corners = [(cx, cy)]
    elif w >= h:
        corners = [(x, cy) for x in (0, cx, w - CROP)]
    else:
        corners = [(cx, y) for y in (0, cy, h - CROP)]
    return [img.crop((x, y, x + CROP, y + CROP)) for x, y in corners]


@functools.cache
def _model():
    from sentence_transformers import SentenceTransformer
    from transformers.utils import logging

    logging.disable_progress_bar()
    device = pick_device()
    model = SentenceTransformer(
        MODEL,
        revision=REVISION,
        device=device,
        config_kwargs={"audio_config": None},
        # The model is unstable in fp16.
        model_kwargs={"dtype": torch.bfloat16 if device == "cuda" else torch.float32},
    )
    processor = model[0].processor.image_processor
    processor.max_soft_tokens = processor.image_seq_length = VISION_TOKENS
    return model


def score_images(images, crop_count=3):
    """Probability that each PIL image is AI-generated."""
    batch = [{"image": crop} for img in images for crop in crops(img, crop_count)]
    with torch.inference_mode():
        logits = _model().encode(batch, batch_size=4, convert_to_tensor=True, show_progress_bar=False)
    return torch.sigmoid(logits.float().view(len(images), crop_count).mean(1)).tolist()
