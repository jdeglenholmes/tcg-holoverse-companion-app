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
    "image_url, clip_text_alignment_score"
)

@st.cache_resource
def get_client() -> Client:
    url, key = get_supabase_credentials()
    return create_client(url, key)


def _utc_now_naive_iso() -> str:
    """Naive UTC timestamp matching public.CARD_TABLE.updated_at (timestamp without time zone)."""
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
                client.table("CARD_TABLE")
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
                    client.table("CARD_TABLE")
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

def update_clip_score_if_null(card_id: str, score: float) -> bool:
    """Write clip_text_alignment_score ONLY if currently NULL.

    Returns True if updated, False if an existing score was preserved.
    """
    resp = (
        get_client()
        .table(CARD_TABLE)
        .update(
            {
                "clip_text_alignment_score": round(float(score), 6),
                "updated_at": _utc_now_naive_iso(),
            }
        )
        .eq("card_id", card_id)
        .is_("clip_text_alignment_score", "null")
        .execute()
    )
    return bool(resp.data)


def _fetch_embedded_card_ids(sb: Client, card_ids: list[str] | None = None) -> set[str]:
    """Return card_ids that already have a non-null image_embedding (IDs only, no vectors)."""
    embedded: set[str] = set()
    if card_ids is not None:
        for chunk in _chunked(card_ids, size=100):
            rows = (
                sb.table("cards_embeddings")
                .select("card_id")
                .in_("card_id", chunk)
                .not_.is_("image_embedding", "null")
                .execute()
                .data
                or []
            )
            embedded.update(r["card_id"] for r in rows if r.get("card_id"))
        return embedded

    rows = _fetch_all(
        sb.table("cards_embeddings")
        .select("card_id")
        .not_.is_("image_embedding", "null")
        .order("card_id")
    )
    return {r["card_id"] for r in rows if r.get("card_id")}


def _load_scoped_cards_fallback(
    sb: Client,
    set_ids: list[str] | None = None,
    card_ids: list[str] | None = None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()

    def _add(batch: list[dict[str, Any]]) -> None:
        for r in batch:
            cid = r.get("card_id")
            img = (r.get("image_url") or "").strip()
            if cid and img and cid not in seen:
                seen.add(cid)
                rows.append(r)

    if card_ids:
        for chunk in _chunked(card_ids, size=100):
            data = (
                sb.table(CARD_TABLE)
                .select(_CLIP_CARD_COLS)
                .in_("card_id", chunk)
                .not_.is_("image_url", "null")
                .execute()
                .data
                or []
            )
            _add(data)

    if set_ids:
        for chunk in _chunked(set_ids, size=100):
            data = _fetch_all(
                sb.table(CARD_TABLE)
                .select(_CLIP_CARD_COLS)
                .in_("set_id", chunk)
                .not_.is_("image_url", "null")
                .order("card_id")
            )
            _add(data)

    if not card_ids and not set_ids:
        data = _fetch_all(
            sb.table(CARD_TABLE)
            .select(_CLIP_CARD_COLS)
            .not_.is_("image_url", "null")
            .order("card_id")
        )
        _add(data)

    return rows


@st.cache_data(ttl=120, max_entries=16)
def get_enrichment_backlog_counts(
    set_ids: tuple[str, ...] | None = None,
    card_ids: tuple[str, ...] | None = None,
) -> dict[str, int]:
    """Counts of missing (both, clip_only, halfvec_only, total_missing)."""
    sb = get_client()
    try:
        resp = sb.rpc(
            "get_enrichment_backlog_counts",
            {
                "p_set_ids": list(set_ids) if set_ids else None,
                "p_card_ids": list(card_ids) if card_ids else None,
            },
        ).execute()
        row = (resp.data or [{}])[0]
        return {
            "missing_both": int(row.get("missing_both") or 0),
            "missing_clip_only": int(row.get("missing_clip_only") or 0),
            "missing_halfvec_only": int(row.get("missing_halfvec_only") or 0),
            "total_missing": int(row.get("total_missing") or 0),
        }
    except APIError:
        s_list = list(set_ids) if set_ids else None
        c_list = list(card_ids) if card_ids else None
        cards = _load_scoped_cards_fallback(sb, set_ids=s_list, card_ids=c_list)
        all_ids = [c["card_id"] for c in cards] if (s_list or c_list) else None
        embedded_ids = _fetch_embedded_card_ids(sb, card_ids=all_ids)

        both = clip_only = halfvec_only = 0
        for c in cards:
            needs_clip = c.get("clip_text_alignment_score") is None
            needs_vec = c["card_id"] not in embedded_ids
            if needs_clip and needs_vec:
                both += 1
            elif needs_clip:
                clip_only += 1
            elif needs_vec:
                halfvec_only += 1
        return {
            "missing_both": both,
            "missing_clip_only": clip_only,
            "missing_halfvec_only": halfvec_only,
            "total_missing": both + clip_only + halfvec_only,
        }


def load_cards_for_media_enrichment(
    set_ids: list[str] | None = None,
    card_ids: list[str] | None = None,
    limit: int = 250,
    include_existing: bool = False,
) -> list[dict[str, Any]]:
    """Return cards prioritized: both missing -> CLIP only -> halfvec only."""
    if limit <= 0:
        return []

    sb = get_client()
    try:
        resp = sb.rpc(
            "get_cards_for_media_enrichment",
            {
                "p_set_ids": set_ids or None,
                "p_card_ids": card_ids or None,
                "p_limit": limit,
                "p_include_existing": include_existing,
            },
        ).execute()
        return resp.data or []
    except APIError:
        cards = _load_scoped_cards_fallback(sb, set_ids=set_ids, card_ids=card_ids)
        all_ids = [c["card_id"] for c in cards] if (set_ids or card_ids) else None
        embedded_ids = _fetch_embedded_card_ids(sb, card_ids=all_ids)
        explicit_set = set(card_ids or [])

        enriched_rows: list[dict[str, Any]] = []
        for c in cards:
            missing_clip = c.get("clip_text_alignment_score") is None
            missing_vec = c["card_id"] not in embedded_ids
            if not include_existing and not (missing_clip or missing_vec):
                continue
            enriched_rows.append(
                {
                    **c,
                    "needs_clip": include_existing or missing_clip,
                    "needs_halfvec": include_existing or missing_vec,
                    "_m_clip": missing_clip,
                    "_m_vec": missing_vec,
                }
            )

        def _sort_key(r: dict[str, Any]):
            explicit_rank = 0 if r["card_id"] in explicit_set else 1
            if r["_m_clip"] and r["_m_vec"]:
                tier = 0
            elif r["_m_clip"]:
                tier = 1
            elif r["_m_vec"]:
                tier = 2
            else:
                tier = 3
            return (explicit_rank, tier, r.get("set_id") or "", r["card_id"])

        # Sort set_id descending while keeping explicit_rank, tier, card_id ascending
        enriched_rows.sort(key=lambda r: r["card_id"])
        enriched_rows.sort(key=lambda r: r.get("set_id") or "", reverse=True)
        enriched_rows.sort(key=lambda r: (_sort_key(r)[0], _sort_key(r)[1]))

        out = enriched_rows[:limit]
        for r in out:
            r.pop("_m_clip", None)
            r.pop("_m_vec", None)
        return out