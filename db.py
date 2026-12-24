from __future__ import annotations
import math
from datetime import datetime, timezone
from typing import Any

import pandas as pd
import streamlit as st
from postgrest.exceptions import APIError
from supabase import Client, create_client

from config import (
    CARD_TABLE,
    COL_MAP,
    EDITABLE_COLUMNS,
    SET_TABLE,
    get_supabase_credentials,
)

_CLIP_CARD_COLS = (
    "card_id, set_id, name, supertype, illustrator, "
    "image_url, flavor_text, clip_text_alignment_score"
)

@st.cache_resource
def get_client() -> Client:
    url, key = get_supabase_credentials()
    return create_client(url, key)


def _utc_now_naive_iso() -> str:
    """Naive UTC timestamp matching public.cards_card_details.updated_at (timestamp without time zone)."""
    return datetime.now(timezone.utc).replace(tzinfo=None).isoformat()


def _fetch_all(query_builder, page_size: int = 1000) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    offset = 0
    while True:
        resp = query_builder.range(offset, offset + page_size - 1).execute()
        batch = resp.data or []
        rows.extend(batch)
        if len(batch) < page_size:
            break
        offset += page_size
    return rows


def _normalise_sets_df(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    for col in ("db_cards", "missing_clip", "with_cameo"):
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(int)
    for col in ("canonical_image_url", "canonical_card_name", "series", "release_date"):
        if col not in df.columns:
            df[col] = ""
        df[col] = df[col].fillna("").astype(str)
    return df.sort_values(
        by=["release_date", "set_id"],
        ascending=[False, True],
        na_position="last",
    ).reset_index(drop=True)


def _load_sets_python_fallback(sb: Client) -> pd.DataFrame:
    sets_data = _fetch_all(
        sb.table(SET_TABLE)
        .select("set_id, name, release_date, series, total_cards")
        .order("set_id")
    )
    cards_data = _fetch_all(
        sb.table(CARD_TABLE)
        .select(
            f"card_id, set_id, name, image_url, market_price, cardmarket_price, "
            f"clip_text_alignment_score, {COL_MAP['cameo_pokemon']}, {COL_MAP['human_cameo']}"
        )
        .order("card_id")
    )
    df_sets = pd.DataFrame(sets_data)
    if df_sets.empty:
        return df_sets

    df_cards = pd.DataFrame(cards_data)
    if df_cards.empty:
        df_sets["db_cards"] = 0
        df_sets["missing_clip"] = 0
        df_sets["with_cameo"] = 0
        df_sets["canonical_image_url"] = ""
        df_sets["canonical_card_name"] = ""
        return _normalise_sets_df(df_sets)

    df_cards["missing_clip"] = df_cards["clip_text_alignment_score"].isna()
    df_cards["has_cameo"] = (
        df_cards[COL_MAP["cameo_pokemon"]].apply(
            lambda x: isinstance(x, list) and len(x) > 0
        )
        | df_cards[COL_MAP["human_cameo"]].fillna(False).astype(bool)
    )
    agg = df_cards.groupby("set_id", as_index=False).agg(
        db_cards=("set_id", "size"),
        missing_clip=("missing_clip", "sum"),
        with_cameo=("has_cameo", "sum"),
    )

    valid_img = df_cards[
        df_cards["image_url"].fillna("").astype(str).str.strip().ne("")
    ].copy()
    if not valid_img.empty:
        mp = pd.to_numeric(valid_img["market_price"], errors="coerce").fillna(0.0)
        cm = pd.to_numeric(valid_img["cardmarket_price"], errors="coerce").fillna(0.0)
        valid_img["_rank_price"] = pd.concat([mp, cm], axis=1).max(axis=1)
        canonical = (
            valid_img.sort_values(
                by=["set_id", "_rank_price", "card_id"],
                ascending=[True, False, True],
            )
            .drop_duplicates(subset=["set_id"], keep="first")[
                ["set_id", "image_url", "name"]
            ]
            .rename(
                columns={
                    "image_url": "canonical_image_url",
                    "name": "canonical_card_name",
                }
            )
        )
    else:
        canonical = pd.DataFrame(
            columns=["set_id", "canonical_image_url", "canonical_card_name"]
        )

    merged = df_sets.merge(agg, on="set_id", how="left").merge(
        canonical, on="set_id", how="left"
    )
    return _normalise_sets_df(merged)


@st.cache_data(ttl=300, max_entries=4)
def load_sets_with_progress() -> pd.DataFrame:
    """Single-round-trip RPC summary with automatic Python fallback."""
    sb = get_client()
    try:
        resp = sb.rpc("get_labeller_set_summary", {}).execute()
        return _normalise_sets_df(pd.DataFrame(resp.data or []))
    except APIError:
        return _load_sets_python_fallback(sb)


@st.cache_data(ttl=300, max_entries=16)
def load_cards_for_set(set_id: str) -> list[dict[str, Any]]:
    sb = get_client()
    base_cols = [
        "card_id",
        "set_id",
        "name",
        "supertype",
        "rarity",
        "illustrator",
        "image_url",
        "clip_text_alignment_score",
    ]
    select_cols = list(dict.fromkeys(base_cols + list(EDITABLE_COLUMNS)))
    return _fetch_all(
        sb.table(CARD_TABLE)
        .select(",".join(select_cols))
        .eq("set_id", set_id)
        .order("card_id")
    )


def load_cards_missing_clip(
    set_ids: list[str] | None = None, limit: int = 500
) -> list[dict[str, Any]]:
    sb = get_client()
    q = (
        sb.table(CARD_TABLE)
        .select("card_id, set_id, name, supertype, illustrator, image_url")
        .is_("clip_text_alignment_score", "null")
        .not_.is_("image_url", "null")
        .order("set_id", desc=True)
        .order("card_id")
        .limit(limit)
    )
    if set_ids:
        q = q.in_("set_id", set_ids)
    return q.execute().data or []


def update_card_labels(card_id: str, payload: dict[str, Any]) -> None:
    """Narrow allowlisted update for manual labelling fields only."""
    illegal = set(payload.keys()) - EDITABLE_COLUMNS
    if illegal:
        raise ValueError(f"Blocked write to non-editable column(s): {sorted(illegal)}")
    clean_payload = {**payload, "updated_at": _utc_now_naive_iso()}
    get_client().table(CARD_TABLE).update(clean_payload).eq("card_id", card_id).execute()


def update_clip_score(card_id: str, score: float) -> None:
    get_client().table(CARD_TABLE).update(
        {
            "clip_text_alignment_score": round(float(score), 6),
            "updated_at": _utc_now_naive_iso(),
        }
    ).eq("card_id", card_id).execute()


def refresh_all_marts() -> None:
    get_client().rpc("refresh_all_marts", {}).execute()
    load_sets_with_progress.clear()




def _chunked(items: list[str], size: int = 100):
    for i in range(0, len(items), size):
        yield items[i : i + size]


def load_cards_for_clip(
    set_ids: list[str] | None = None,
    card_ids: list[str] | None = None,
    limit: int = 250,
    include_existing: bool = False,
) -> list[dict]:
    """Fetch cards for CLIP enrichment, supporting blank (all), set IDs, or card IDs.

    Paginates with .range() so limits above PostgREST's 1,000-row cap still work.
    """
    if limit <= 0:
        return []

    client = get_client()
    results: list[dict] = []
    seen: set[str] = set()

    def _append_unique(rows: list[dict]) -> None:
        for row in rows:
            cid = row.get("card_id")
            if cid and cid not in seen:
                seen.add(cid)
                results.append(row)
                if len(results) >= limit:
                    return

    # 1. Explicit card IDs (fetched first so they aren't truncated behind full sets)
    if card_ids:
        for chunk in _chunked(card_ids, size=100):
            if len(results) >= limit:
                break
            q = (
                client.table("cards_card_details")
                .select(_CLIP_CARD_COLS)
                .in_("card_id", chunk)
                .not_.is_("image_url", "null")
            )
            if not include_existing:
                q = q.is_("clip_text_alignment_score", "null")
            _append_unique(q.execute().data or [])

    # 2. Set IDs (if provided) — or all cards if neither card_ids nor set_ids were given
    if len(results) < limit and (set_ids or not card_ids):
        set_groups = list(_chunked(set_ids, size=100)) if set_ids else [None]
        for group in set_groups:
            offset = 0
            while len(results) < limit:
                page_size = min(500, limit - len(results))
                q = (
                    client.table("cards_card_details")
                    .select(_CLIP_CARD_COLS)
                    .not_.is_("image_url", "null")
                )
                if group is not None:
                    q = q.in_("set_id", group)
                if not include_existing:
                    q = q.is_("clip_text_alignment_score", "null")
                q = q.order("set_id", desc=True).order("card_id", desc=False)
                batch = q.range(offset, offset + page_size - 1).execute().data or []
                if not batch:
                    break
                _append_unique(batch)
                if len(batch) < page_size:
                    break
                offset += page_size

    return results


def save_image_embedding(
    card_id: str,
    image_vec: list[float],
    overwrite: bool = False,
) -> str:
    """Safely save a 512-d image_embedding using UPDATE -> INSERT (no blind upsert).

    Returns 'updated', 'inserted', or 'skipped'. Never touches text_embedding.
    """
    if len(image_vec) != 512 or not all(math.isfinite(v) for v in image_vec):
        raise ValueError("Refusing to write invalid image_embedding vector.")

    literal = "[" + ",".join(f"{0.0 if v == 0.0 else float(v):.7f}" for v in image_vec) + "]"
    client = get_client()

    upd = client.table("cards_embeddings").update({"image_embedding": literal}).eq("card_id", card_id)
    if not overwrite:
        upd = upd.is_("image_embedding", "null")
    if upd.execute().data:
        return "updated"

    if not overwrite:
        existing = (
            client.table("cards_embeddings")
            .select("card_id")
            .eq("card_id", card_id)
            .limit(1)
            .execute()
            .data
        )
        if existing:
            return "skipped"

    client.table("cards_embeddings").insert(
        {"card_id": card_id, "image_embedding": literal}
    ).execute()
    return "inserted"