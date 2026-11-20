"""Task 3: load the pretrained checkpoint used for the decoding experiments
(glue — complete).

The assignment specifies EleutherAI/Pythia-160M and bans model.generate():
every decoding strategy drives generation through model.forward() itself
(src/part3/decoding.py).
"""
from __future__ import annotations

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "EleutherAI/Pythia-160M"


def load_model_and_tokenizer(device: torch.device | str | None = None) -> tuple[object, object]:
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID).to(device).eval()
    return model, tokenizer
