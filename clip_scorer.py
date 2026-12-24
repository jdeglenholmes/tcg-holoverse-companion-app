from __future__ import annotations

import logging
from dataclasses import dataclass
import math
import re
from io import BytesIO
from typing import Callable
from urllib.parse import urlparse

import requests
import streamlit as st
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

import db

logger = logging.getLogger(__name__)

# Exact match verified locally (cosine=1.00000 on dp5-61 in public.cards_embeddings)
MODEL_NAME = "ViT-B-32-quickgelu"
PRETRAINED = "openai"
EMBEDDING_DIM = 512
NORM_TOLERANCE = 1e-3

DEFAULT_TIMEOUT = 15
MAX_RETRIES = 3
MAX_IMAGE_BYTES = 20 * 1024 * 1024  # 20 MB safety cap
DEFAULT_HEADERS = {"User-Agent": "TCG-Holoverse-Labeller/1.0"}

ProgressCallback = Callable[[int, int, str, float | None, str | None], None]


@st.cache_resource(show_spinner="Loading OpenCLIP ViT-B-32-quickgelu (openai)...")
def load_clip_bundle():
    """Lazily load and cache the OpenCLIP model, preprocessor, tokenizer, and device."""
    import open_clip
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, _, preprocess = open_clip.create_model_and_transforms(
        MODEL_NAME,
        pretrained=PRETRAINED,
    )
    model = model.to(device)
    model.eval()
    tokenizer = open_clip.get_tokenizer(MODEL_NAME)
    return model, preprocess, tokenizer, device


def _clean_text(value: object, default: str = "") -> str:
    """Safely strip text fields, guarding against None and pandas NaN."""
    if value is None:
        return default
    if isinstance(value, float) and math.isnan(value):
        return default
    text = str(value).strip()
    return text if text else default


def build_prompt(card: dict) -> str:
    """Construct the text prompt compared against card artwork.

    Preserves clip_scorer_2.py's format while avoiding blank/double spaces.
    Verify against a scored card (e.g. dp5-61) if you want strict parity with
    historical clip_text_alignment_score values.
    """
    name = _clean_text(card.get("name"))
    flavor = _clean_text(card.get("flavor_text"))
    supertype = _clean_text(card.get("supertype"), default="Pokemon")

    if name:
        base = f"Pokemon TCG card illustration of {name} ({supertype})"
    else:
        base = f"Pokemon TCG card illustration ({supertype})"

    return f"{base}. {flavor}" if flavor else base


def _build_session() -> requests.Session:
    """Create a keep-alive HTTP session with retry/backoff for transient errors."""
    session = requests.Session()
    session.headers.update(DEFAULT_HEADERS)
    retry = Retry(
        total=MAX_RETRIES,
        connect=MAX_RETRIES,
        read=MAX_RETRIES,
        status=MAX_RETRIES,
        backoff_factor=0.5,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=("GET",),
        respect_retry_after_header=True,
        raise_on_status=False,
    )
    adapter = HTTPAdapter(max_retries=retry)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session


def _fetch_image(
    image_url: str,
    timeout: int | float = DEFAULT_TIMEOUT,
    session: requests.Session | None = None,
):
    """Download an http(s) card image safely and decode it as RGB."""
    from PIL import Image, UnidentifiedImageError

    if timeout <= 0:
        raise ValueError(f"timeout must be positive, got {timeout!r}")

    url = _clean_text(image_url)
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError(f"Invalid image_url: {url!r}")

    owns_session = session is None
    http = _build_session() if owns_session else session
    try:
        with http.get(url, timeout=timeout, stream=True) as resp:
            resp.raise_for_status()

            content_type = (
                (resp.headers.get("Content-Type") or "").lower().split(";", 1)[0].strip()
            )
            if content_type.startswith("text/") or content_type in {
                "application/json",
                "application/xml",
            }:
                raise ValueError(
                    f"Expected image from {url}, got Content-Type {content_type!r}"
                )

            content_length = (resp.headers.get("Content-Length") or "").strip()
            if content_length.isdigit() and int(content_length) > MAX_IMAGE_BYTES:
                raise ValueError(
                    f"Image from {url} exceeds {MAX_IMAGE_BYTES} bytes "
                    f"(Content-Length={content_length})"
                )

            chunks: list[bytes] = []
            total_bytes = 0
            for chunk in resp.iter_content(chunk_size=65536):
                if not chunk:
                    continue
                total_bytes += len(chunk)
                if total_bytes > MAX_IMAGE_BYTES:
                    raise ValueError(f"Image from {url} exceeds {MAX_IMAGE_BYTES} bytes")
                chunks.append(chunk)
    finally:
        if owns_session:
            http.close()

    payload = b"".join(chunks)
    if not payload:
        raise ValueError(f"Empty image response from {url}")

    try:
        with Image.open(BytesIO(payload)) as raw:
            raw.load()
            # Keep raw.convert("RGB") untouched to match the verified dp5-61 embedding.
            return raw.convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError(f"Failed to decode image from {url}: {exc}") from exc


def _validate_embedding(image_vec: list[float]) -> None:
    if len(image_vec) != EMBEDDING_DIM:
        raise ValueError(
            f"Expected {EMBEDDING_DIM}-d embedding, got {len(image_vec)}"
        )
    if not all(math.isfinite(v) for v in image_vec):
        raise ValueError("Computed image embedding contains NaN or Inf values")
    norm = math.sqrt(sum(v * v for v in image_vec))
    if abs(norm - 1.0) > NORM_TOLERANCE:
        raise ValueError(
            f"Image embedding is not unit-normalized (L2 norm={norm:.6f})"
        )

def parse_enrichment_targets(raw: str) -> tuple[list[str], list[str]]:
    """Split user input into deduplicated (set_ids, card_ids)."""
    tokens = [t.strip() for t in re.split(r"[\s,;]+", raw or "") if t.strip()]
    set_ids: list[str] = []
    card_ids: list[str] = []
    seen_sets: set[str] = set()
    seen_cards: set[str] = set()

    for tok in tokens:
        if "-" in tok:
            if tok not in seen_cards:
                seen_cards.add(tok)
                card_ids.append(tok)
        else:
            if tok not in seen_sets:
                seen_sets.add(tok)
                set_ids.append(tok)

    return set_ids, card_ids

@dataclass
class EnrichSummary:
    both: int = 0
    clip_only: int = 0
    halfvec_only: int = 0
    kept_existing: int = 0
    failed: int = 0

    @property
    def total_enriched(self) -> int:
        return self.both + self.clip_only + self.halfvec_only

    def format_line(self) -> str:
        parts = []
        if self.both:
            parts.append(f"{self.both} both")
        if self.clip_only:
            parts.append(f"{self.clip_only} CLIP only")
        if self.halfvec_only:
            parts.append(f"{self.halfvec_only} halfvec only")
        if self.kept_existing:
            parts.append(f"{self.kept_existing} kept existing")
        if self.failed:
            parts.append(f"{self.failed} failed")
        return " · ".join(parts) if parts else "0 changes"


def compute_image_embedding(
    card: dict,
    timeout: int | float = DEFAULT_TIMEOUT,
    *,
    session: requests.Session | None = None,
) -> list[float]:
    """Compute only the normalized 512-d image_embedding (skips encode_text)."""
    import torch

    cid = _clean_text(card.get("card_id")) or "<unknown>"
    image_url = _clean_text(card.get("image_url"))
    if not image_url:
        raise ValueError(f"Card {cid} has no image_url.")

    img = _fetch_image(image_url, timeout=timeout, session=session)
    model, preprocess, _, device = load_clip_bundle()
    image_input = preprocess(img).unsqueeze(0).to(device)

    with torch.inference_mode():
        img_features = model.encode_image(image_input).float()
        if img_features.ndim != 2 or img_features.shape[-1] != EMBEDDING_DIM:
            raise ValueError(
                f"Unexpected OpenCLIP image feature shape: {tuple(img_features.shape)}"
            )
        img_norm = img_features.norm(dim=-1, keepdim=True)
        norm_val = float(img_norm.item())
        if not math.isfinite(norm_val) or norm_val == 0.0:
            raise ValueError("Invalid (zero or non-finite) image feature norm from OpenCLIP")
        img_features = img_features / img_norm
        image_vec = [float(x) for x in img_features.squeeze(0).cpu().tolist()]

    _validate_embedding(image_vec)
    return image_vec


def enrich_cards(
    set_ids: list[str] | None = None,
    card_ids: list[str] | None = None,
    limit: int = 250,
    overwrite: bool = False,
    progress_cb: ProgressCallback | None = None,
    *,
    timeout: int | float = DEFAULT_TIMEOUT,
) -> EnrichSummary:
    """Cascade missing BOTH -> CLIP only -> halfvec only without overwriting existing data."""
    summary = EnrichSummary()
    if limit <= 0:
        return summary
    if timeout <= 0:
        raise ValueError(f"timeout must be positive, got {timeout!r}")

    cards = db.load_cards_for_media_enrichment(
        set_ids=set_ids or None,
        card_ids=card_ids or None,
        limit=limit,
        include_existing=overwrite,
    )
    total = len(cards)
    if total == 0:
        return summary

    load_clip_bundle()

    with _build_session() as session:
        for idx, card in enumerate(cards, start=1):
            cid = "<unknown>"
            clip_written = False
            vec_written = False
            score: float | None = None

            try:
                cid = _clean_text(card.get("card_id"))
                if not cid:
                    raise ValueError("Card record is missing card_id.")

                needs_clip = bool(overwrite or card.get("needs_clip", True))
                needs_halfvec = bool(overwrite or card.get("needs_halfvec", True))
                if not needs_clip and not needs_halfvec:
                    summary.kept_existing += 1
                    continue

                if needs_clip:
                    score, image_vec = compute_alignment_and_embedding(
                        card, timeout=timeout, session=session
                    )
                    if overwrite:
                        db.update_clip_score(cid, score)
                        clip_written = True
                    else:
                        clip_written = db.update_clip_score_if_null(cid, score)
                else:
                    image_vec = compute_image_embedding(
                        card, timeout=timeout, session=session
                    )

                if needs_halfvec:
                    emb_status = db.save_image_embedding(
                        cid, image_vec, overwrite=overwrite
                    )
                    vec_written = emb_status in {"updated", "inserted"}

                if clip_written and vec_written:
                    summary.both += 1
                elif clip_written:
                    summary.clip_only += 1
                elif vec_written:
                    summary.halfvec_only += 1
                else:
                    summary.kept_existing += 1
            except Exception as exc:
                summary.failed += 1
                if clip_written:
                    err_msg = f"CLIP saved, halfvec write failed: {exc}"
                elif vec_written:
                    err_msg = f"halfvec saved, CLIP write failed: {exc}"
                else:
                    err_msg = str(exc)
                logger.warning("Enrichment failed for %s: %s", cid, err_msg)
                if progress_cb is not None:
                    progress_cb(idx, total, cid, score if clip_written else None, err_msg)
                continue

            if progress_cb is not None:
                progress_cb(idx, total, cid, score, None)

    return summary
def _to_halfvec_literal(vec: list[float]) -> str:
    """Format a validated 512-d float list as a pgvector halfvec literal."""
    _validate_embedding(vec)
    return "[" + ",".join(f"{0.0 if v == 0.0 else float(v):.7f}" for v in vec) + "]"


def upsert_image_embedding(card_id: str, image_vec: list[float]) -> None:
    """Persist a 512-d OpenCLIP image embedding to public.cards_embeddings.

    Delegates to db.upsert_image_embedding(card_id, image_vec) when available.
    Otherwise falls back to UPDATE first (succeeds on existing rows even if
    text_embedding is NOT NULL), then UPSERT for brand-new card IDs.
    """
    cid = _clean_text(card_id)
    if not cid:
        raise ValueError("card_id is required to upsert image_embedding")
    _validate_embedding(image_vec)

    if hasattr(db, "upsert_image_embedding"):
        db.upsert_image_embedding(cid, image_vec)
        return

    literal = _to_halfvec_literal(image_vec)
    client = db.get_client()

    updated = (
        client.table("cards_embeddings")
        .update({"image_embedding": literal})
        .eq("card_id", cid)
        .execute()
    )
    if updated.data:
        return

    client.table("cards_embeddings").upsert(
        {"card_id": cid, "image_embedding": literal},
        on_conflict="card_id",
    ).execute()


def compute_alignment_and_embedding(
    card: dict,
    timeout: int | float = DEFAULT_TIMEOUT,
    *,
    session: requests.Session | None = None,
) -> tuple[float, list[float]]:
    """Compute (clip_text_alignment_score, 512-d image_embedding) in one pass."""
    import torch

    cid = _clean_text(card.get("card_id")) or "<unknown>"
    image_url = _clean_text(card.get("image_url"))
    if not image_url:
        raise ValueError(f"Card {cid} has no image_url.")

    img = _fetch_image(image_url, timeout=timeout, session=session)
    model, preprocess, tokenizer, device = load_clip_bundle()
    prompt = build_prompt(card)

    image_input = preprocess(img).unsqueeze(0).to(device)
    text_tokens = tokenizer([prompt]).to(device)

    with torch.inference_mode():
        img_features = model.encode_image(image_input).float()
        txt_features = model.encode_text(text_tokens).float()

        if img_features.ndim != 2 or img_features.shape[-1] != EMBEDDING_DIM:
            raise ValueError(
                f"Unexpected OpenCLIP image feature shape: {tuple(img_features.shape)}"
            )

        img_norm = img_features.norm(dim=-1, keepdim=True)
        txt_norm = txt_features.norm(dim=-1, keepdim=True)
        img_norm_val = float(img_norm.item())
        txt_norm_val = float(txt_norm.item())
        if (
            not math.isfinite(img_norm_val)
            or not math.isfinite(txt_norm_val)
            or img_norm_val == 0.0
            or txt_norm_val == 0.0
        ):
            raise ValueError("Invalid (zero or non-finite) feature norm from OpenCLIP")

        img_features = img_features / img_norm
        txt_features = txt_features / txt_norm

        raw_cosine = float((img_features * txt_features).sum(dim=-1).item())
        image_vec = [float(x) for x in img_features.squeeze(0).cpu().tolist()]

    if not math.isfinite(raw_cosine):
        raise ValueError(f"Non-finite alignment score computed: {raw_cosine!r}")

    score = round(max(-1.0, min(1.0, raw_cosine)), 6)
    _validate_embedding(image_vec)
    return score, image_vec


def compute_single_alignment(
    card: dict,
    timeout: int | float = DEFAULT_TIMEOUT,
) -> float:
    """Backwards-compatible single-card scorer returning only the float score."""
    score, _ = compute_alignment_and_embedding(card, timeout=timeout)
    return score


def score_missing_cards(
    set_ids: list[str] | None = None,
    limit: int = 500,
    progress_cb: ProgressCallback | None = None,
    *,
    timeout: int | float = DEFAULT_TIMEOUT,
    save_embeddings: bool = True,
) -> tuple[int, int]:
    """Score cards WHERE clip_text_alignment_score IS NULL and backfill embeddings.

    Keeps clip_scorer_2.py's exact positional/keyword signature and returns
    (scored_count, failed_count).
    """
    if limit <= 0:
        return 0, 0
    if timeout <= 0:
        raise ValueError(f"timeout must be positive, got {timeout!r}")

    cleaned_set_ids: list[str] | None = None
    if set_ids is not None:
        cleaned_set_ids = [
            s.strip() for s in set_ids if isinstance(s, str) and s.strip()
        ]
        if not cleaned_set_ids:
            return 0, 0

    cards = db.load_cards_missing_clip(set_ids=cleaned_set_ids, limit=limit)
    total = len(cards)
    if total == 0:
        return 0, 0

    # Fail fast once if torch/open_clip or pretrained weights cannot be loaded.
    load_clip_bundle()

    scored = 0
    failed = 0

    with _build_session() as session:
        for idx, card in enumerate(cards, start=1):
            cid = "<unknown>"
            score: float | None = None
            score_saved = False

            try:
                cid = _clean_text(card.get("card_id"))
                if not cid:
                    raise ValueError("Card record is missing card_id.")

                score, image_vec = compute_alignment_and_embedding(
                    card,
                    timeout=timeout,
                    session=session,
                )
                db.update_clip_score(cid, score)
                score_saved = True

                if save_embeddings:
                    upsert_image_embedding(cid, image_vec)

                scored += 1
            except Exception as exc:
                failed += 1
                err_msg = (
                    f"alignment saved, embedding upsert failed: {exc}"
                    if score_saved
                    else str(exc)
                )
                logger.warning("CLIP scoring failed for %s: %s", cid, err_msg)
                if progress_cb is not None:
                    progress_cb(idx, total, cid, score if score_saved else None, err_msg)
                continue

            if progress_cb is not None:
                progress_cb(idx, total, cid, score, None)

    return scored, failed