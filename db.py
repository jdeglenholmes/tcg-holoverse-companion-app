from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

import pandas as pd
import streamlit as st
from supabase import Client, create_client

from config import (
    CARD_TABLE,
    COL_MAP,
    EDITABLE_COLUMNS,
    SET_TABLE,
    get_supabase_credentials,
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


@st.cache_data(ttl=120, max_entries=4)
def load_sets_with_progress() -> pd.DataFrame:
    sb = get_client()
    sets_data = _fetch_all(
        sb.table(SET_TABLE)
        .select("set_id, name, release_date, series, total_cards")
        .order("set_id")
    )
    # Lightweight scan for completion badges
    cards_data = _fetch_all(
        sb.table(CARD_TABLE)
        .select(
            f"set_id, clip_text_alignment_score, {COL_MAP['rotation_angle']}, "
            f"{COL_MAP['cameo_pokemon']}, {COL_MAP['human_cameo']}"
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
        return df_sets

    df_cards["missing_clip"] = df_cards["clip_text_alignment_score"].isna()
    df_cards["has_cameo"] = (
        df_cards[COL_MAP["cameo_pokemon"]].apply(
            lambda x: isinstance(x, (list, dict)) and len(x) > 0
        )
        | df_cards[COL_MAP["human_cameo"]].fillna(False).astype(bool)
    )
    agg = (
        df_cards.groupby("set_id", as_index=False)
        .agg(
            db_cards=("set_id", "size"),
            missing_clip=("missing_clip", "sum"),
            with_cameo=("has_cameo", "sum"),
        )
    )
    merged = df_sets.merge(agg, on="set_id", how="left")
    merged[["db_cards", "missing_clip", "with_cameo"]] = (
        merged[["db_cards", "missing_clip", "with_cameo"]].fillna(0).astype(int)
    )
    return merged.sort_values("release_date", ascending=False, na_position="last")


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