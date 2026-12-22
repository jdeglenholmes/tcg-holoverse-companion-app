from __future__ import annotations

from io import BytesIO
from typing import Callable

import requests
import streamlit as st

from db import load_cards_missing_clip, update_clip_score

MODEL_NAME = "ViT-B-32"
PRETRAINED = "laion2b_s34b_b79k"


@st.cache_resource(show_spinner="Loading OpenCLIP model...")
def load_clip_bundle():
    import open_clip
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, _, preprocess = open_clip.create_model_and_transforms(
        MODEL_NAME, pretrained=PRETRAINED
    )
    model = model.to(device)
    model.eval()
    tokenizer = open_clip.get_tokenizer(MODEL_NAME)
    return model, preprocess, tokenizer, device


def build_prompt(card: dict) -> str:
    """Construct the text prompt compared against the card art (match your old repo's prompt)."""
    name = (card.get("name") or "").strip()
    flavor = (card.get("flavor_text") or "").strip()
    supertype = (card.get("supertype") or "Pokemon").strip()
    if flavor:
        return f"Pokemon TCG card illustration of {name} ({supertype}). {flavor}"
    return f"Pokemon TCG card illustration of {name} ({supertype})"


def compute_single_alignment(card: dict, timeout: int = 15) -> float:
    import torch
    from PIL import Image

    image_url = card.get("image_url")
    if not image_url:
        raise ValueError(f"Card {card.get('card_id')} has no image_url.")

    model, preprocess, tokenizer, device = load_clip_bundle()
    resp = requests.get(image_url, timeout=timeout)
    resp.raise_for_status()
    img = Image.open(BytesIO(resp.content)).convert("RGB")

    image_input = preprocess(img).unsqueeze(0).to(device)
    text_tokens = tokenizer([build_prompt(card)]).to(device)

    with torch.no_grad():
        img_features = model.encode_image(image_input)
        txt_features = model.encode_text(text_tokens)
        img_features = img_features / img_features.norm(dim=-1, keepdim=True)
        txt_features = txt_features / txt_features.norm(dim=-1, keepdim=True)
        cosine = (img_features * txt_features).sum(dim=-1).item()

    return float(cosine)


def score_missing_cards(
    set_ids: list[str] | None = None,
    limit: int = 500,
    progress_cb: Callable[[int, int, str, float | None, str | None], None] | None = None,
) -> tuple[int, int]:
    """Score cards WHERE clip_text_alignment_score IS NULL only."""
    cards = load_cards_missing_clip(set_ids=set_ids, limit=limit)
    total = len(cards)
    if total == 0:
        return 0, 0

    # Fail fast once if torch/open_clip or pretrained weights cannot be loaded.
    load_clip_bundle()

    scored, failed = 0, 0
    for idx, card in enumerate(cards, start=1):
        cid = card["card_id"]
        try:
            score = compute_single_alignment(card)
            update_clip_score(cid, score)
            scored += 1
            if progress_cb:
                progress_cb(idx, total, cid, score, None)
        except Exception as exc:
            failed += 1
            if progress_cb:
                progress_cb(idx, total, cid, None, str(exc))

    return scored, failed