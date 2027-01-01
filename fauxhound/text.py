"""Text scoring with the Vanguard AI-text detector (MIT, Shantanu Thorat)."""
import functools

import torch

from .device import pick_device

MODEL = "ShantanuT01/vanguard-ai-text-detector"
REVISION = "823061be63b90f2b42f64ac1e1f82772e872533b"
CHUNK_TOKENS = 510  # plus two special tokens


@functools.cache
def _model():
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    from transformers.utils import logging

    logging.disable_progress_bar()
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL, revision=REVISION, dtype=torch.float32)
    return tokenizer, model.to(pick_device()).eval()


def score_text(text):
    """Probability that the text is AI-generated, averaged over ~400-word chunks."""
    tokenizer, model = _model()
    ids = tokenizer(text, add_special_tokens=False, verbose=False)["input_ids"]
    if not ids:
        raise ValueError("no text to check")
    total = 0.0
    for start in range(0, len(ids), CHUNK_TOKENS):
        chunk = ids[start : start + CHUNK_TOKENS]
        tokens = torch.tensor([[tokenizer.cls_token_id, *chunk, tokenizer.sep_token_id]], device=model.device)
        with torch.inference_mode():
            logit = model(input_ids=tokens, attention_mask=torch.ones_like(tokens)).logits[0, 0]
        total += torch.sigmoid(logit).item() * len(chunk)
    return total / len(ids)
