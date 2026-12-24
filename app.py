from __future__ import annotations

import hmac
import html
import math
import subprocess
import sys

import pandas as pd
import streamlit as st

from clip_scorer import (
    compute_alignment_and_embedding,
    enrich_cards,
    parse_enrichment_targets,
)

from config import (
    COL_MAP,
    FETCH_SCRIPT,
    REPO_ROOT,
    WRITE_HUMAN_CAMEO_COUNT,
    get_admin_passcode,
)

from db import (
    get_enrichment_backlog_counts, 
    load_cards_for_set,
    load_sets_with_progress,
    refresh_all_marts,
    save_image_embedding,    
    update_card_labels,
    update_clip_score,
)

st.set_page_config(
    page_title="TCG Holoverse — Companion Studio",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ---------- TCG Holoverse Design System (pure CSS, zero JS) ----------
# Brand shimmer matches utils/themeShimmer.ts:
#   dark (active):     #38bdf8 -> #bae6fd -> #f0f9ff
#   monodark (swap):   #ec4899 -> #f472b6 -> #fce7f3
STUDIO_CSS = """
<style>
  @keyframes holoshimmer {
    0%   { background-position: 0% 50%; }
    50%  { background-position: 100% 50%; }
    100% { background-position: 0% 50%; }
  }

  .stApp {
    background:
      radial-gradient(960px 420px at 14% -8%, rgba(56, 189, 248, 0.10), transparent 62%),
      radial-gradient(840px 380px at 88% -6%, rgba(14, 165, 233, 0.08), transparent 60%),
      #060b14;
  }

  /* High-contrast text on #38bdf8 primary CTAs */
  button[kind="primary"],
  button[data-testid="stBaseButton-primary"],
  button[data-testid="stBaseButton-primaryFormSubmit"] {
    background: linear-gradient(135deg, #38bdf8 0%, #7dd3fc 100%) !important;
    color: #082f49 !important;
    font-weight: 700 !important;
    border: 1px solid rgba(186, 230, 253, 0.55) !important;
    box-shadow: 0 0 18px rgba(56, 189, 248, 0.22);
    transition: transform 0.12s ease, box-shadow 0.15s ease, filter 0.15s ease;
  }
  button[kind="primary"]:hover,
  button[data-testid="stBaseButton-primary"]:hover,
  button[data-testid="stBaseButton-primaryFormSubmit"]:hover {
    filter: brightness(1.06);
    box-shadow: 0 0 24px rgba(56, 189, 248, 0.36);
  }

  /* Sleek secondary buttons */
  button[data-testid="stBaseButton-secondary"],
  button[data-testid="stBaseButton-secondaryFormSubmit"] {
    background: rgba(15, 23, 42, 0.85) !important;
    border: 1px solid #1e293b !important;
    color: #e2e8f0 !important;
    transition: border-color 0.15s ease, background 0.15s ease;
  }
  button[data-testid="stBaseButton-secondary"]:hover,
  button[data-testid="stBaseButton-secondaryFormSubmit"]:hover {
    border-color: rgba(56, 189, 248, 0.55) !important;
    background: rgba(30, 41, 59, 0.92) !important;
    color: #f0f9ff !important;
  }

  /* Subtle dark-slate cards for st.container(border=True) */
  div[data-testid="stVerticalBlockBorderWrapper"] {
    background: rgba(15, 23, 42, 0.72);
    border: 1px solid rgba(148, 163, 184, 0.14) !important;
    border-radius: 0.875rem !important;
    transition: border-color 0.16s ease, box-shadow 0.16s ease;
  }
  div[data-testid="stVerticalBlockBorderWrapper"]:hover {
    border-color: rgba(56, 189, 248, 0.36) !important;
    box-shadow: 0 10px 28px rgba(2, 6, 23, 0.48);
  }

  /* Keep drawer content clear of Community Cloud's floating bottom-right pill */
  div[data-testid="stDialog"] div[role="dialog"] > div:last-child {
    padding-bottom: 4.5rem;
  }

  /* Compact spacing inside gallery/set grids */
  .hv-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 12px;
    padding: 14px 18px;
    margin-bottom: 12px;
    background: linear-gradient(180deg, rgba(15, 23, 42, 0.88), rgba(15, 23, 42, 0.66));
    border: 1px solid rgba(56, 189, 248, 0.20);
    border-radius: 14px;
    backdrop-filter: blur(12px);
    box-shadow: 0 8px 30px rgba(2, 6, 23, 0.42);
  }
  .hv-brand {
    font-size: 1.55rem;
    font-weight: 800;
    letter-spacing: -0.025em;
    color: #f0f9ff;
    line-height: 1.1;
  }
  .hv-holo {
    display: inline-block;
    padding: 0 2px;
    margin: 0 -2px;
    background: linear-gradient(110deg, #38bdf8 0%, #bae6fd 36%, #f0f9ff 52%, #bae6fd 68%, #38bdf8 100%);
    background-size: 220% 220%;
    -webkit-background-clip: text;
    background-clip: text;
    -webkit-text-fill-color: transparent;
    color: transparent;
    animation: holoshimmer 5.5s ease-in-out infinite;
  }
  .hv-studio-pill {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 4px 10px;
    border-radius: 999px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.7rem;
    font-weight: 600;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #bae6fd;
    background: rgba(56, 189, 248, 0.12);
    border: 1px solid rgba(56, 189, 248, 0.30);
  }
  .hv-dot {
    width: 6px;
    height: 6px;
    border-radius: 999px;
    background: #38bdf8;
    box-shadow: 0 0 8px #38bdf8;
  }
  .hv-header-sub {
    font-size: 0.8rem;
    color: #94a3b8;
    margin-top: 2px;
  }

  /* KPI strip */
  .hv-kpi-row {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 10px;
    margin-bottom: 14px;
  }
  .hv-kpi {
    padding: 11px 14px;
    border-radius: 12px;
    background: rgba(15, 23, 42, 0.65);
    border: 1px solid rgba(148, 163, 184, 0.14);
  }
  .hv-kpi-label {
    font-size: 0.69rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.07em;
    color: #94a3b8;
  }
  .hv-kpi-value {
    font-size: 1.32rem;
    font-weight: 700;
    color: #f0f9ff;
    line-height: 1.25;
    margin-top: 2px;
    font-variant-numeric: tabular-nums;
  }
  .hv-kpi-accent { color: #38bdf8; }
  .hv-kpi-warn   { color: #fbbf24; }
  .hv-kpi-ok     { color: #34d399; }

  /* Canonical set banner card */
  .hv-set-banner {
    position: relative;
    height: 144px;
    border-radius: 10px;
    overflow: hidden;
    background: linear-gradient(135deg, #0b1220 0%, #172554 100%);
    border: 1px solid rgba(148, 163, 184, 0.16);
    margin-bottom: 10px;
  }
  .hv-set-banner-bg {
    position: absolute;
    inset: 0;
    width: 100%;
    height: 100%;
    object-fit: cover;
    object-position: 50% 25%;
    filter: blur(16px) brightness(0.32) saturate(1.35);
    transform: scale(1.22);
  }
  .hv-set-banner-scrim {
    position: absolute;
    inset: 0;
    background: linear-gradient(90deg, rgba(6, 11, 20, 0.90) 0%, rgba(6, 11, 20, 0.56) 56%, rgba(6, 11, 20, 0.24) 100%);
  }
  .hv-set-banner-card {
    position: absolute;
    right: 14px;
    top: 50%;
    height: 120px;
    width: auto;
    aspect-ratio: 63 / 88;
    object-fit: cover;
    border-radius: 6px;
    transform: translateY(-50%) rotate(4deg);
    box-shadow: 0 12px 24px rgba(0, 0, 0, 0.65), 0 0 0 1px rgba(186, 230, 253, 0.22);
  }
  .hv-set-banner-meta {
    position: relative;
    z-index: 2;
    height: 100%;
    padding: 12px 104px 12px 13px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
  }
  .hv-set-id {
    display: inline-block;
    width: fit-content;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.68rem;
    font-weight: 600;
    color: #bae6fd;
    background: rgba(56, 189, 248, 0.16);
    border: 1px solid rgba(56, 189, 248, 0.32);
    border-radius: 6px;
    padding: 2px 7px;
  }
  .hv-set-title {
    font-size: 1.0rem;
    font-weight: 700;
    color: #f8fafc;
    line-height: 1.22;
    display: -webkit-box;
    -webkit-line-clamp: 2;
    -webkit-box-orient: vertical;
    overflow: hidden;
  }
  .hv-set-date {
    font-size: 0.72rem;
    color: #cbd5e1;
    font-family: 'JetBrains Mono', monospace;
  }
  .hv-progress-wrap {
    margin: 2px 0 8px 0;
  }
  .hv-progress-top {
    display: flex;
    justify-content: space-between;
    font-size: 0.68rem;
    color: #94a3b8;
    margin-bottom: 4px;
    font-variant-numeric: tabular-nums;
  }
  .hv-progress-track {
    height: 5px;
    border-radius: 999px;
    background: rgba(148, 163, 184, 0.16);
    overflow: hidden;
  }
  .hv-progress-fill {
    height: 100%;
    border-radius: 999px;
    background: linear-gradient(90deg, #0284c7 0%, #38bdf8 65%, #bae6fd 100%);
  }
  .hv-progress-fill-done {
    background: linear-gradient(90deg, #10b981 0%, #34d399 100%);
  }
  .hv-stat-chips {
    display: flex;
    flex-wrap: wrap;
    gap: 5px;
    margin-bottom: 8px;
  }
  .hv-chip {
    display: inline-flex;
    align-items: center;
    gap: 4px;
    padding: 2px 8px;
    border-radius: 999px;
    font-size: 0.69rem;
    font-weight: 500;
    line-height: 1.35;
    border: 1px solid rgba(148, 163, 184, 0.22);
    background: rgba(15, 23, 42, 0.78);
    color: #cbd5e1;
    white-space: nowrap;
    font-variant-numeric: tabular-nums;
  }
  .hv-chip-sky   { color: #bae6fd; border-color: rgba(56, 189, 248, 0.34); background: rgba(56, 189, 248, 0.11); }
  .hv-chip-warn  { color: #fde68a; border-color: rgba(251, 191, 36, 0.35); background: rgba(251, 191, 36, 0.10); }
  .hv-chip-ok    { color: #a7f3d0; border-color: rgba(52, 211, 153, 0.35); background: rgba(52, 211, 153, 0.10); }
  .hv-chip-pink  { color: #fbcfe8; border-color: rgba(244, 114, 182, 0.35); background: rgba(236, 72, 153, 0.11); }
  .hv-chip-mono  { font-family: 'JetBrains Mono', monospace; font-size: 0.67rem; }

  /* Gallery mini set hero */
  .hv-set-hero {
    display: flex;
    align-items: center;
    gap: 14px;
    padding: 10px 14px;
    border-radius: 12px;
    background: linear-gradient(90deg, rgba(15, 23, 42, 0.88), rgba(15, 23, 42, 0.56));
    border: 1px solid rgba(56, 189, 248, 0.20);
  }
  .hv-set-hero img {
    height: 54px;
    width: auto;
    aspect-ratio: 63 / 88;
    border-radius: 5px;
    object-fit: cover;
    box-shadow: 0 4px 12px rgba(0, 0, 0, 0.5);
  }

  /* Gallery card tile */
  .hv-card-thumb {
    position: relative;
    width: 100%;
    aspect-ratio: 63 / 88;
    display: flex;
    align-items: center;
    justify-content: center;
    background: radial-gradient(circle at 50% 30%, rgba(56, 189, 248, 0.08), rgba(6, 11, 20, 0.92));
    border-radius: 9px;
    overflow: hidden;
    margin-bottom: 7px;
  }
  .hv-card-thumb img {
    width: 100%;
    height: 100%;
    object-fit: contain;
    border-radius: 7px;
    transition: transform 0.16s ease;
  }
  .hv-card-thumb img.hv-rot-side {
    width: 88%;
    height: 88%;
  }
  .hv-card-name {
    font-size: 0.80rem;
    font-weight: 600;
    color: #f1f5f9;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
    margin-bottom: 4px;
  }
  .hv-card-sub {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 6px;
    margin-bottom: 6px;
    min-height: 20px;
  }

  /* Drawer card slab pedestal */
  .hv-pedestal {
    display: flex;
    align-items: center;
    justify-content: center;
    padding: 18px;
    border-radius: 14px;
    min-height: 390px;
    background:
      radial-gradient(circle at 50% 25%, rgba(56, 189, 248, 0.16), transparent 62%),
      linear-gradient(180deg, #0b1220 0%, #060b14 100%);
    border: 1px solid rgba(56, 189, 248, 0.22);
    box-shadow: inset 0 1px 0 rgba(240, 249, 255, 0.06), 0 16px 38px rgba(0, 0, 0, 0.55);
    margin-bottom: 10px;
  }
  .hv-pedestal img {
    max-width: 100%;
    max-height: 410px;
    border-radius: 10px;
    box-shadow: 0 18px 34px rgba(0, 0, 0, 0.65);
    transition: transform 0.18s ease;
  }
  .hv-section-label {
    font-size: 0.72rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: #7dd3fc;
    margin: 10px 0 4px 0;
    padding-bottom: 3px;
    border-bottom: 1px solid rgba(56, 189, 248, 0.14);
  }
  .hv-auth-wrap {
    max-width: 440px;
    margin: 8vh auto 0 auto;
    text-align: center;
    padding: 28px 26px 14px 26px;
    border-radius: 16px 16px 0 0;
    background: linear-gradient(180deg, rgba(15, 23, 42, 0.90), rgba(15, 23, 42, 0.65));
    border: 1px solid rgba(56, 189, 248, 0.22);
    border-bottom: none;
  }
  @media (max-width: 900px) {
    .hv-kpi-row { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  }
</style>
"""


def _esc(val: object) -> str:
    return html.escape("" if val is None else str(val), quote=True)


def _brand_header_html(subtitle: str, pill: str = "Companion Studio") -> str:
    return (
        '<div class="hv-header">'
        '  <div>'
        '    <div class="hv-brand">TCG <span class="hv-holo">Holo</span>verse</div>'
        f'    <div class="hv-header-sub">{_esc(subtitle)}</div>'
        '  </div>'
        f'  <span class="hv-studio-pill"><span class="hv-dot"></span>{_esc(pill)}</span>'
        '</div>'
    )


def _parse_csv_tags(raw: str) -> list[str]:
    return [item.strip() for item in raw.split(",") if item.strip()]


def _has_cameo_record(card: dict) -> bool:
    cameos = card.get(COL_MAP["cameo_pokemon"])
    return bool(isinstance(cameos, list) and len(cameos) > 0) or bool(
        card.get(COL_MAP["human_cameo"])
    )


# ---------- Fast Session-State Data Store (Zero redundant SELECTs) ----------
def _get_sets_df() -> pd.DataFrame:
    if "sets_df" not in st.session_state:
        st.session_state["sets_df"] = load_sets_with_progress().copy(deep=True)
    return st.session_state["sets_df"]


def _get_set_cards(set_id: str) -> list[dict]:
    cache: dict[str, list[dict]] = st.session_state.setdefault("cards_cache", {})
    if set_id not in cache:
        cache[set_id] = [dict(row) for row in load_cards_for_set(set_id)]
    return cache[set_id]


def _apply_local_card_patch(
    set_id: str,
    card_id: str,
    updates: dict,
) -> None:
    """Update cached card dict + set summary counts in place (no SELECT round-trips)."""
    cards = st.session_state.get("cards_cache", {}).get(set_id, [])
    old_missing_clip = None
    old_has_cameo = None
    target = None

    for c in cards:
        if c["card_id"] == card_id:
            old_missing_clip = c.get("clip_text_alignment_score") is None
            old_has_cameo = _has_cameo_record(c)
            c.update(updates)
            target = c
            break

    if target is not None and "sets_df" in st.session_state:
        df = st.session_state["sets_df"]
        mask = df["set_id"] == set_id
        if mask.any():
            new_missing_clip = target.get("clip_text_alignment_score") is None
            new_has_cameo = _has_cameo_record(target)
            if new_missing_clip != old_missing_clip:
                delta = 1 if new_missing_clip else -1
                df.loc[mask, "missing_clip"] = (df.loc[mask, "missing_clip"] + delta).clip(lower=0)
            if new_has_cameo != old_has_cameo:
                delta = 1 if new_has_cameo else -1
                df.loc[mask, "with_cameo"] = (df.loc[mask, "with_cameo"] + delta).clip(lower=0)

    # Mark server-side caches stale for future reloads without re-fetching now
    load_cards_for_set.clear()
    load_sets_with_progress.clear()


def _reset_all_caches() -> None:
    st.session_state.pop("sets_df", None)
    st.session_state.pop("cards_cache", None)
    load_sets_with_progress.clear()
    load_cards_for_set.clear()
    get_enrichment_backlog_counts.clear()  


# ---------- Single-operator passcode gate (fail-closed) ----------
def require_admin_auth() -> None:
    expected = get_admin_passcode()
    if not expected:
        st.error("LABELLER_PASSCODE is not configured in Streamlit Secrets or .env.local.")
        st.stop()
    if st.session_state.get("admin_authed"):
        return

    _, mid, _ = st.columns([1, 1.15, 1])
    with mid:
        st.html(
            '<div class="hv-auth-wrap">'
            '  <div class="hv-brand" style="font-size:2.05rem;">TCG <span class="hv-holo">Holo</span>verse</div>'
            '  <div style="margin-top:8px;"><span class="hv-studio-pill"><span class="hv-dot"></span>Labeller Studio</span></div>'
            '  <div class="hv-header-sub" style="margin-top:12px;">Enter your operator passcode to unlock card labelling and CLIP scoring.</div>'
            '</div>'
        )
        with st.container(border=True):
            with st.form("auth_form"):
                pw = st.text_input("Admin passcode", type="password", placeholder="••••••••••••")
                submitted = st.form_submit_button("Unlock Studio", type="primary", width="stretch")
            if submitted:
                if hmac.compare_digest(pw, expected):
                    st.session_state["admin_authed"] = True
                    st.rerun()
                else:
                    st.error("Invalid passcode.")
    st.stop()


def _close_editor() -> None:
    st.session_state["editor_open"] = False
    st.session_state["selected_card_id"] = None


# ---------- Side-drawer Card Editor (Zero-SELECT Save & Next) ----------
@st.dialog(
    "Edit Card Labels",
    width=980,
    position="right",
    dismissible=True,
    on_dismiss=_close_editor,
)
def open_card_editor() -> None:
    set_id = st.session_state.get("selected_set_id")
    card_id = st.session_state.get("selected_card_id")
    active_ids: list[str] = st.session_state.get("active_card_ids", [])

    if not set_id or not card_id or card_id not in active_ids:
        st.warning("Card is no longer in the current filter.")
        if st.button("Close", width="stretch"):
            _close_editor()
            st.rerun(scope="app")
        return

    cards = _get_set_cards(set_id)
    card = next((c for c in cards if c["card_id"] == card_id), None)
    if card is None:
        st.warning("Card not found in cached set data.")
        return

    idx = active_ids.index(card_id)
    prev_id = active_ids[idx - 1] if idx > 0 else None
    next_id = active_ids[idx + 1] if idx < len(active_ids) - 1 else None

    def k(name: str) -> str:
        return f"{name}__{card_id}"

    # Top navigation strip (always above the fold, clear of floating Manage app pill)
    n_pos, n_prev, n_next, n_close = st.columns([2.2, 1.0, 1.0, 0.85])
    n_pos.markdown(
        f'<div style="display:flex;align-items:center;gap:8px;padding-top:6px;">'
        f'<span class="hv-chip hv-chip-sky hv-chip-mono">{_esc(card_id)}</span>'
        f'<span style="font-weight:700;color:#f8fafc;">{_esc(card.get("name", ""))}</span>'
        f'<span style="color:#64748b;font-size:0.78rem;font-family:\'JetBrains Mono\',monospace;">'
        f'{idx + 1}/{len(active_ids)}</span></div>',
        unsafe_allow_html=True,
    )
    if n_prev.button("← Prev", disabled=prev_id is None, key=k("top_prev"), width="stretch"):
        st.session_state["selected_card_id"] = prev_id
        st.rerun(scope="fragment")
    if n_next.button("Next →", disabled=next_id is None, key=k("top_next"), width="stretch"):
        st.session_state["selected_card_id"] = next_id
        st.rerun(scope="fragment")
    if n_close.button("Close", key=k("top_close"), width="stretch"):
        _close_editor()
        st.rerun(scope="app")

    img_col, form_col = st.columns([1.0, 1.32], gap="large")

    with img_col:
        current_angle = int(card.get(COL_MAP["rotation_angle"]) or 0)
        preview_url = card.get("image_url") or ""
        if preview_url:
            st.html(
                f'<div class="hv-pedestal">'
                f'  <img src="{_esc(preview_url)}" loading="eager" decoding="async" '
                f'       style="transform:rotate({current_angle}deg);" />'
                f'</div>'
            )

        meta_chips = [
            f'<span class="hv-chip">{_esc(card.get("supertype") or "—")}</span>',
            f'<span class="hv-chip">{_esc(card.get("illustrator") or "Unknown artist")}</span>',
            f'<span class="hv-chip hv-chip-sky">{_esc(card.get("rarity") or "—")}</span>',
        ]
        st.html(f'<div class="hv-stat-chips">{"".join(meta_chips)}</div>')

        existing_cameos = card.get(COL_MAP["cameo_pokemon"]) or []
        existing_humans = card.get(COL_MAP["human_cameo_entities"]) or []
        tag_chips = [f'<span class="hv-chip hv-chip-sky">🐾 {_esc(p)}</span>' for p in existing_cameos]
        tag_chips += [f'<span class="hv-chip hv-chip-pink">🧑 {_esc(h)}</span>' for h in existing_humans]
        if tag_chips:
            st.html(f'<div class="hv-stat-chips">{"".join(tag_chips)}</div>')

        clip_val = card.get("clip_text_alignment_score")
        cs1, cs2 = st.columns([1.15, 1.0])
        if clip_val is not None:
            cs1.html(
                f'<div class="hv-kpi" style="padding:8px 12px;">'
                f'  <div class="hv-kpi-label">CLIP Alignment</div>'
                f'  <div class="hv-kpi-value hv-kpi-ok" style="font-size:1.1rem;font-family:\'JetBrains Mono\',monospace;">{clip_val:.4f}</div>'
                f'</div>'
            )
        else:
            cs1.html(
                '<div class="hv-kpi" style="padding:8px 12px;">'
                '  <div class="hv-kpi-label">CLIP Alignment</div>'
                '  <div class="hv-kpi-value hv-kpi-warn" style="font-size:1.0rem;">Unscored</div>'
                '</div>'
            )
        with cs2:
            st.markdown('<div style="height:6px;"></div>', unsafe_allow_html=True)
            if st.button("Recompute CLIP", key=k("reclip"), width="stretch"):
                clip_saved = False
                try:
                    new_score, image_vec = compute_alignment_and_embedding(card)
                    update_clip_score(card_id, new_score)
                    clip_saved = True
                    _apply_local_card_patch(
                        set_id, card_id, {"clip_text_alignment_score": new_score}
                    )
                    get_enrichment_backlog_counts.clear()
                    emb_status = save_image_embedding(
                        card_id, image_vec, overwrite=False
                    )
                    st.toast(f"Saved CLIP: {new_score:.4f} (halfvec: {emb_status})")
                    st.rerun(scope="fragment")
                except Exception as exc:
                    if clip_saved:
                        st.error(
                            f"CLIP score saved ({new_score:.4f}), halfvec write failed: {exc}"
                        )
                    else:
                        st.error(f"CLIP error: {exc}")

    with form_col:
        with st.form(key=k("edit_form")):
            st.html('<div class="hv-section-label">Core Flags &amp; Orientation</div>')
            c1, c2 = st.columns([1, 1])
            raw_is_trainer = card.get(COL_MAP["is_trainer"])
            is_trainer = c1.checkbox(
                "Trainer card",
                value=(
                    bool(raw_is_trainer)
                    if raw_is_trainer is not None
                    else (card.get("supertype") == "Trainer")
                ),
                key=k("is_trainer"),
                help="DB column: is_trainer",
            )
            is_shiny = c2.checkbox(
                "Shiny artwork",
                value=bool(card.get(COL_MAP["is_shiny"]) or False),
                key=k("is_shiny"),
                help="DB column: is_shiny",
            )

            default_angle = current_angle if current_angle in (0, 90, 180, 270) else 0
            rot_choice = st.segmented_control(
                "Rotation",
                options=[0, 90, 180, 270],
                default=default_angle,
                format_func=lambda a: f"{a}°",
                key=k("rotation_angle"),
                help="DB column: rotation_angle",
            )
            rotation_angle = int(default_angle if rot_choice is None else rot_choice)

            st.html('<div class="hv-section-label">Pokémon Cameos</div>')
            p1, p2 = st.columns([2.2, 0.9])
            cameo_pokemon_raw = p1.text_input(
                "Cameo species (comma-separated)",
                value=", ".join(existing_cameos),
                placeholder="e.g. Pikachu, Eevee",
                key=k("cameo_pokemon"),
                help="DB column: cameo_pokemon (blank saves as SQL NULL)",
            )
            cameo_frequency = p2.number_input(
                "Count",
                min_value=0,
                step=1,
                value=int(card.get(COL_MAP["cameo_frequency"]) or 0),
                key=k("cameo_frequency"),
                help="DB column: cameo_frequency",
            )

            st.html('<div class="hv-section-label">Mythical · Legendary · Sublegendary</div>')
            b1, b2, b3 = st.columns(3)
            is_myth = b1.checkbox(
                "Primary Mythical",
                value=bool(card.get(COL_MAP["is_primary_mythical"]) or False),
                key=k("is_myth"),
                help="DB: is_primary_mythical",
            )
            is_leg = b2.checkbox(
                "Primary Legendary",
                value=bool(card.get(COL_MAP["is_primary_legendary"]) or False),
                key=k("is_leg"),
                help="DB: is_primary_legendary",
            )
            is_sub = b3.checkbox(
                "Primary Sublegend.",
                value=bool(card.get(COL_MAP["is_primary_sublegendary"]) or False),
                key=k("is_sub"),
                help="DB: is_primary_sublegendary",
            )

            n1, n2, n3 = st.columns(3)
            myth_cnt = n1.number_input(
                "Mythical cameos",
                min_value=0,
                step=1,
                value=int(card.get(COL_MAP["mythical_cameo_count"]) or 0),
                key=k("myth_cnt"),
                help="DB: mythical_cameo_count",
            )
            leg_cnt = n2.number_input(
                "Legendary cameos",
                min_value=0,
                step=1,
                value=int(card.get(COL_MAP["legendary_cameo_count"]) or 0),
                key=k("leg_cnt"),
                help="DB: legendary_cameo_count",
            )
            sub_cnt = n3.number_input(
                "Sublegend. cameos",
                min_value=0,
                step=1,
                value=int(card.get(COL_MAP["sublegendary_cameo_count"]) or 0),
                key=k("sub_cnt"),
                help="DB: sublegendary_cameo_count",
            )

            st.html('<div class="hv-section-label">Human Cameos</div>')
            h1, h2 = st.columns([0.85, 2.25])
            human_cameo = h1.checkbox(
                "Human cameo",
                value=bool(card.get(COL_MAP["human_cameo"]) or False),
                key=k("human_cameo"),
                help="DB: human_cameo (auto-enabled if entities are filled)",
            )
            human_entities_raw = h2.text_input(
                "Human entities (comma-separated)",
                value=", ".join(existing_humans),
                placeholder="e.g. Iono, Team Rocket Grunt",
                key=k("human_entities"),
                help="DB column: human_cameo_entities (blank saves as [])",
            )

            st.markdown('<div style="height:6px;"></div>', unsafe_allow_html=True)
            s1, s2 = st.columns(2)
            save_only = s1.form_submit_button("Save & Close", width="stretch")
            save_next = s2.form_submit_button(
                "Save & Next Card →" if next_id else "Save Card",
                type="primary",
                width="stretch",
            )

        if save_only or save_next:
            cameo_list = _parse_csv_tags(cameo_pokemon_raw)
            human_list = _parse_csv_tags(human_entities_raw)
            payload = {
                COL_MAP["is_trainer"]: is_trainer,
                COL_MAP["is_shiny"]: is_shiny,
                COL_MAP["rotation_angle"]: int(rotation_angle),
                COL_MAP["cameo_pokemon"]: cameo_list or None,
                COL_MAP["cameo_frequency"]: int(cameo_frequency),
                COL_MAP["is_primary_mythical"]: is_myth,
                COL_MAP["is_primary_legendary"]: is_leg,
                COL_MAP["is_primary_sublegendary"]: is_sub,
                COL_MAP["mythical_cameo_count"]: int(myth_cnt),
                COL_MAP["legendary_cameo_count"]: int(leg_cnt),
                COL_MAP["sublegendary_cameo_count"]: int(sub_cnt),
                COL_MAP["human_cameo"]: human_cameo or bool(human_list),
                COL_MAP["human_cameo_entities"]: human_list,
            }
            if WRITE_HUMAN_CAMEO_COUNT:
                payload[COL_MAP["human_cameo_count"]] = len(human_list)

            update_card_labels(card_id, payload)
            _apply_local_card_patch(set_id, card_id, payload)
            st.toast(f"Saved {card_id}")

            if save_next and next_id:
                st.session_state["selected_card_id"] = next_id
                st.rerun(scope="fragment")
            else:
                _close_editor()
                st.rerun(scope="app")


# ---------- Fragment: Set Browser with Canonical Chase-Card Banners ----------
@st.fragment
def _render_set_browser() -> None:
    df_all = _get_sets_df()
    if df_all.empty:
        st.info("No sets found in Supabase.")
        return

    total_sets = len(df_all)
    total_cards = int(df_all["db_cards"].sum())
    total_missing = int(df_all["missing_clip"].sum())
    total_cameos = int(df_all["with_cameo"].sum())
    st.html(
        '<div class="hv-kpi-row">'
        f'  <div class="hv-kpi"><div class="hv-kpi-label">Sets</div><div class="hv-kpi-value">{total_sets:,}</div></div>'
        f'  <div class="hv-kpi"><div class="hv-kpi-label">Cards Indexed</div><div class="hv-kpi-value hv-kpi-accent">{total_cards:,}</div></div>'
        f'  <div class="hv-kpi"><div class="hv-kpi-label">Missing CLIP</div><div class="hv-kpi-value {"hv-kpi-warn" if total_missing else "hv-kpi-ok"}">{total_missing:,}</div></div>'
        f'  <div class="hv-kpi"><div class="hv-kpi-label">Cameos Tagged</div><div class="hv-kpi-value hv-kpi-ok">{total_cameos:,}</div></div>'
        '</div>'
    )

    f1, f2, f3, f4, f5 = st.columns([2.1, 1.35, 1.15, 1.1, 0.68])
    q = f1.text_input(
        "Search sets",
        placeholder="Search set name or ID (e.g. me6, Prismatic)...",
        label_visibility="collapsed",
        key="set_search_q",
    )
    series_opts = ["All eras"] + sorted(
        s for s in df_all["series"].unique().tolist() if s
    )
    selected_series = f2.selectbox(
        "Era",
        series_opts,
        label_visibility="collapsed",
        key="set_era_filter",
    )
    sort_mode = f3.selectbox(
        "Sort",
        ["Newest", "Most missing CLIP", "Most cards", "Most cameos"],
        label_visibility="collapsed",
        key="set_sort_mode",
    )
    only_missing_clip = f4.toggle(
        "Missing CLIP",
        value=False,
        key="set_missing_toggle",
    )
    if f5.button("↻ Sync", help="Re-fetch fresh set stats from Supabase", width="stretch"):
        _reset_all_caches()
        st.rerun(scope="fragment")

    df_sets = df_all
    if q:
        q_low = q.strip().lower()
        mask = (
            df_sets["name"].fillna("").str.lower().str.contains(q_low, regex=False)
            | df_sets["set_id"].fillna("").str.lower().str.contains(q_low, regex=False)
        )
        df_sets = df_sets[mask]
    if selected_series != "All eras":
        df_sets = df_sets[df_sets["series"] == selected_series]
    if only_missing_clip:
        df_sets = df_sets[df_sets["missing_clip"] > 0]

    if sort_mode == "Most missing CLIP":
        df_sets = df_sets.sort_values(["missing_clip", "release_date"], ascending=[False, False])
    elif sort_mode == "Most cards":
        df_sets = df_sets.sort_values(["db_cards", "release_date"], ascending=[False, False])
    elif sort_mode == "Most cameos":
        df_sets = df_sets.sort_values(["with_cameo", "release_date"], ascending=[False, False])
    else:
        df_sets = df_sets.sort_values(["release_date", "set_id"], ascending=[False, True])

    if df_sets.empty:
        st.info("No sets match the current filters.")
        return

    per_page = 20
    total_pages = max(1, math.ceil(len(df_sets) / per_page))
    page = min(st.session_state.get("sets_page", 1), total_pages)
    st.session_state["sets_page"] = page

    p1, p2, p3 = st.columns([4, 0.9, 0.9])
    p1.caption(f"Showing {len(df_sets)} set(s) · page {page} of {total_pages}")
    if p2.button("← Prev", key="sets_prev_top", disabled=page <= 1, width="stretch"):
        st.session_state["sets_page"] = page - 1
        st.rerun(scope="fragment")
    if p3.button("Next →", key="sets_next_top", disabled=page >= total_pages, width="stretch"):
        st.session_state["sets_page"] = page + 1
        st.rerun(scope="fragment")

    page_rows = df_sets.iloc[(page - 1) * per_page : page * per_page].to_dict("records")
    cols_per_row = 4
    for start in range(0, len(page_rows), cols_per_row):
        cols = st.columns(cols_per_row, gap="medium")
        for col, row in zip(cols, page_rows[start : start + cols_per_row]):
            set_id = row["set_id"]
            db_cards = int(row["db_cards"])
            missing_clip = int(row["missing_clip"])
            with_cameo = int(row["with_cameo"])
            scored = max(0, db_cards - missing_clip)
            pct = round((scored / db_cards) * 100) if db_cards > 0 else 0
            canon_url = row.get("canonical_image_url") or ""
            canon_name = row.get("canonical_card_name") or ""
            rel_date = row.get("release_date") or "—"

            img_html = (
                f'<img class="hv-set-banner-bg" src="{_esc(canon_url)}" loading="lazy" decoding="async" alt="" />'
                f'<div class="hv-set-banner-scrim"></div>'
                f'<img class="hv-set-banner-card" src="{_esc(canon_url)}" loading="lazy" decoding="async" '
                f'title="Canonical chase card: {_esc(canon_name)}" alt="{_esc(canon_name)}" />'
                if canon_url
                else '<div class="hv-set-banner-scrim"></div>'
            )
            clip_chip = (
                f'<span class="hv-chip hv-chip-warn">{missing_clip} no CLIP</span>'
                if missing_clip > 0
                else '<span class="hv-chip hv-chip-ok">✓ CLIP done</span>'
            )
            fill_cls = "hv-progress-fill hv-progress-fill-done" if missing_clip == 0 and db_cards > 0 else "hv-progress-fill"

            with col.container(border=True):
                st.html(
                    f'<div class="hv-set-banner">'
                    f'  {img_html}'
                    f'  <div class="hv-set-banner-meta">'
                    f'    <span class="hv-set-id">{_esc(set_id)}</span>'
                    f'    <div>'
                    f'      <div class="hv-set-title" title="{_esc(row.get("name", set_id))}">{_esc(row.get("name", set_id))}</div>'
                    f'      <div class="hv-set-date">{_esc(rel_date)}</div>'
                    f'    </div>'
                    f'  </div>'
                    f'</div>'
                    f'<div class="hv-progress-wrap">'
                    f'  <div class="hv-progress-top"><span>CLIP Coverage</span><span>{pct}% ({scored}/{db_cards})</span></div>'
                    f'  <div class="hv-progress-track"><div class="{fill_cls}" style="width:{pct}%;"></div></div>'
                    f'</div>'
                    f'<div class="hv-stat-chips">'
                    f'  <span class="hv-chip hv-chip-sky">{db_cards} cards</span>'
                    f'  {clip_chip}'
                    f'  <span class="hv-chip">{with_cameo} cameos</span>'
                    f'</div>'
                )
                if st.button("Open Gallery", key=f"open_{set_id}", width="stretch"):
                    st.session_state["selected_set_id"] = set_id
                    st.session_state["gallery_page"] = 1
                    st.session_state["editor_open"] = False
                    st.session_state["selected_card_id"] = None
                    st.rerun()

    if total_pages > 1:
        b1, b2, b3 = st.columns([4, 0.9, 0.9])
        b1.caption(f"Page {page} of {total_pages}")
        if b2.button("← Prev", key="sets_prev_bot", disabled=page <= 1, width="stretch"):
            st.session_state["sets_page"] = page - 1
            st.rerun(scope="fragment")
        if b3.button("Next →", key="sets_next_bot", disabled=page >= total_pages, width="stretch"):
            st.session_state["sets_page"] = page + 1
            st.rerun(scope="fragment")


# ---------- Fragment: Card Gallery for Selected Set ----------
@st.fragment
def _render_gallery(selected_set: str) -> None:
    df_sets = _get_sets_df()
    row_match = df_sets[df_sets["set_id"] == selected_set]
    set_meta = row_match.iloc[0].to_dict() if not row_match.empty else {"name": selected_set, "set_id": selected_set}

    top_back, top_hero, top_marts = st.columns([0.95, 3.6, 1.2])
    if top_back.button("← All Sets", width="stretch"):
        st.session_state["selected_set_id"] = None
        _close_editor()
        st.rerun()

    canon_url = set_meta.get("canonical_image_url") or ""
    hero_img = f'<img src="{_esc(canon_url)}" loading="eager" decoding="async" />' if canon_url else ""
    top_hero.html(
        f'<div class="hv-set-hero">'
        f'  {hero_img}'
        f'  <div style="min-width:0;">'
        f'    <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">'
        f'      <span style="font-size:1.05rem;font-weight:700;color:#f8fafc;">{_esc(set_meta.get("name", selected_set))}</span>'
        f'      <span class="hv-set-id">{_esc(selected_set)}</span>'
        f'      <span class="hv-set-date">{_esc(set_meta.get("release_date") or "—")}</span>'
        f'    </div>'
        f'    <div style="font-size:0.76rem;color:#94a3b8;margin-top:3px;font-variant-numeric:tabular-nums;">'
        f'      {int(set_meta.get("db_cards", 0))} cards · '
        f'      {int(set_meta.get("missing_clip", 0))} missing CLIP · '
        f'      {int(set_meta.get("with_cameo", 0))} with cameos'
        f'    </div>'
        f'  </div>'
        f'</div>'
    )
    if top_marts.button("Refresh Gold Marts", width="stretch"):
        with st.spinner("Refreshing marts..."):
            refresh_all_marts()
        st.toast("Gold marts refreshed.")

    cards = _get_set_cards(selected_set)

    fc1, fc2, fc3 = st.columns([2.0, 2.25, 1.0])
    search_card = fc1.text_input(
        "Filter cards",
        label_visibility="collapsed",
        placeholder="Search card name, ID, or artist...",
        key=f"card_search_{selected_set}",
    )
    quick_filter = fc2.segmented_control(
        "Quick filter",
        options=["All", "Missing CLIP", "No cameos", "Shinies"],
        default="All",
        label_visibility="collapsed",
        key=f"card_qfilter_{selected_set}",
    ) or "All"
    sort_cards = fc3.selectbox(
        "Sort",
        ["Card ID", "CLIP ↑", "CLIP ↓"],
        label_visibility="collapsed",
        key=f"card_sort_{selected_set}",
    )

    filtered = cards
    if search_card:
        needle = search_card.strip().lower()
        filtered = [
            c
            for c in filtered
            if needle in (c.get("name") or "").lower()
            or needle in c["card_id"].lower()
            or needle in (c.get("illustrator") or "").lower()
        ]
    if quick_filter == "Missing CLIP":
        filtered = [c for c in filtered if c.get("clip_text_alignment_score") is None]
    elif quick_filter == "No cameos":
        filtered = [c for c in filtered if not _has_cameo_record(c)]
    elif quick_filter == "Shinies":
        filtered = [c for c in filtered if c.get(COL_MAP["is_shiny"])]

    if sort_cards == "CLIP ↑":
        filtered = sorted(
            filtered,
            key=lambda c: (c.get("clip_text_alignment_score") is None, c.get("clip_text_alignment_score") or 0.0),
        )
    elif sort_cards == "CLIP ↓":
        filtered = sorted(
            filtered,
            key=lambda c: (c.get("clip_text_alignment_score") is None, -(c.get("clip_text_alignment_score") or 0.0)),
        )

    st.session_state["active_card_ids"] = [c["card_id"] for c in filtered]

    per_page = 25
    total_pages = max(1, math.ceil(len(filtered) / per_page))
    page = min(st.session_state.get("gallery_page", 1), total_pages)
    st.session_state["gallery_page"] = page

    p1, p2, p3 = st.columns([4, 0.9, 0.9])
    p1.caption(f"Showing {len(filtered)} of {len(cards)} card(s) · page {page} of {total_pages}")
    if p2.button("← Prev page", key="gal_prev_top", disabled=page <= 1, width="stretch"):
        st.session_state["gallery_page"] = page - 1
        st.session_state["editor_open"] = False
        st.rerun(scope="fragment")
    if p3.button("Next page →", key="gal_next_top", disabled=page >= total_pages, width="stretch"):
        st.session_state["gallery_page"] = page + 1
        st.session_state["editor_open"] = False
        st.rerun(scope="fragment")

    page_cards = filtered[(page - 1) * per_page : page * per_page]
    cols_per_row = 5
    for start in range(0, len(page_cards), cols_per_row):
        cols = st.columns(cols_per_row, gap="small")
        for col, card in zip(cols, page_cards[start : start + cols_per_row]):
            cid = card["card_id"]
            angle = int(card.get(COL_MAP["rotation_angle"]) or 0)
            rot_cls = "hv-rot-side" if angle in (90, 270) else ""
            img_url = card.get("image_url") or ""
            clip_val = card.get("clip_text_alignment_score")

            clip_chip = (
                f'<span class="hv-chip hv-chip-sky hv-chip-mono">{clip_val:.2f}</span>'
                if clip_val is not None
                else '<span class="hv-chip hv-chip-warn">no CLIP</span>'
            )
            icons = []
            if card.get(COL_MAP["is_shiny"]):
                icons.append("✨")
            if card.get(COL_MAP["human_cameo"]):
                icons.append("🧑")
            cameos = card.get(COL_MAP["cameo_pokemon"])
            if isinstance(cameos, list) and cameos:
                icons.append(f"🐾{len(cameos)}")
            if angle:
                icons.append(f"↻{angle}°")
            icon_str = " ".join(icons)

            thumb_html = (
                f'<div class="hv-card-thumb">'
                f'  <img class="{rot_cls}" src="{_esc(img_url)}" loading="lazy" decoding="async" '
                f'       style="transform:rotate({angle}deg);" alt="{_esc(card.get("name", cid))}" />'
                f'</div>'
                if img_url
                else '<div class="hv-card-thumb"><span style="color:#475569;font-size:0.75rem;">No image</span></div>'
            )

            with col.container(border=True):
                st.html(
                    f'{thumb_html}'
                    f'<div class="hv-card-name" title="{_esc(card.get("name", cid))}">{_esc(card.get("name", cid))}</div>'
                    f'<div class="hv-card-sub">'
                    f'  <span class="hv-chip hv-chip-mono">{_esc(cid)}</span>'
                    f'  {clip_chip}'
                    f'</div>'
                )
                btn_label = f"Edit · {icon_str}" if icon_str else "Edit Card"
                if st.button(btn_label, key=f"card_{cid}", width="stretch"):
                    st.session_state["selected_card_id"] = cid
                    st.session_state["editor_open"] = True

    if total_pages > 1:
        b1, b2, b3 = st.columns([4, 0.9, 0.9])
        b1.caption(f"Page {page} of {total_pages}")
        if b2.button("← Prev page", key="gal_prev_bot", disabled=page <= 1, width="stretch"):
            st.session_state["gallery_page"] = page - 1
            st.session_state["editor_open"] = False
            st.rerun(scope="fragment")
        if b3.button("Next page →", key="gal_next_bot", disabled=page >= total_pages, width="stretch"):
            st.session_state["gallery_page"] = page + 1
            st.session_state["editor_open"] = False
            st.rerun(scope="fragment")

    if st.session_state.get("editor_open") and st.session_state.get("selected_card_id"):
        open_card_editor()


# ---------- Tab 1: Labelling Mode ----------
def render_labelling_tab() -> None:
    selected_set = st.session_state.get("selected_set_id")
    if not selected_set:
        _render_set_browser()
    else:
        _render_gallery(selected_set)


# ---------- Tab 2: Fetch New Sets + Auto CLIP ----------
def render_ingest_tab() -> None:
    with st.container(border=True):
        st.subheader("Fetch New Sets & Compute CLIP Alignment")
        st.caption(
            "Calls `unified_fetch_cards_enrich.py` with `--stages sets,cards,prices,marts` only "
            "(`--allow-metadata-updates` is never passed)."
        )

        c1, c2, c3 = st.columns(3)
        apply_changes = c1.toggle("Apply DB writes (--apply)", value=False)
        only_missing = c2.toggle("Prices: only missing (--only-missing)", value=True)
        auto_clip = c3.toggle("Auto-score missing CLIP after --apply", value=True)

        target_sets = st.text_input(
            "Optional --sets filter (comma-separated, blank = scan all missing sets)",
            placeholder="e.g. sv9,sv10",
        ).strip()

        fetch_available = FETCH_SCRIPT.exists()
        cmd = [sys.executable, str(FETCH_SCRIPT), "--stages", "sets,cards,prices,marts"]
        if target_sets:
            cmd.extend(["--sets", target_sets])
        if only_missing:
            cmd.append("--only-missing")
        if apply_changes:
            cmd.append("--apply")

        if fetch_available:
            st.code(" ".join(cmd), language="bash")
        else:
            st.info(
                f"`{FETCH_SCRIPT.name}` is not present in this repository. "
                "Run set fetches locally and use this deployed app for labelling."
            )

        if st.button("Run Fetch Pipeline", type="primary", disabled=not fetch_available):
            log_box = st.empty()
            lines: list[str] = []
            with st.status("Running unified_fetch_cards_enrich.py...", expanded=True) as status:
                proc = subprocess.Popen(
                    cmd,
                    cwd=str(REPO_ROOT),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    bufsize=1,
                )
                assert proc.stdout is not None
                for line in proc.stdout:
                    lines.append(line.rstrip())
                    log_box.code("\n".join(lines[-80:]), language="text")
                rc = proc.wait()

                if rc == 0:
                    status.update(label="Fetch finished.", state="complete")
                    _reset_all_caches()
                else:
                    status.update(label=f"Fetch exited with code {rc}.", state="error")
                    return

            if apply_changes and auto_clip:
                st.markdown("#### Auto-enriching missing CLIP & halfvec rows")
                auto_sets = [s.strip() for s in target_sets.split(",") if s.strip()]
                auto_prog = st.progress(0.0)
                auto_status = st.empty()
                auto_errors: list[tuple[str, str]] = []

                def _on_auto_progress(
                    i: int, total: int, cid: str, score: float | None, err: str | None
                ) -> None:
                    auto_prog.progress(i / max(total, 1))
                    auto_status.caption(f"{i} / {total} · {cid}")
                    if err:
                        auto_errors.append((cid, err))

                auto_result = enrich_cards(
                    set_ids=auto_sets or None,
                    card_ids=None,
                    limit=500,
                    overwrite=False,
                    progress_cb=_on_auto_progress,
                )

                auto_prog.empty()
                auto_status.empty()
                _reset_all_caches()

                auto_msg = f"Auto-enrich: {auto_result.format_line()}"
                (st.warning if auto_result.failed else st.success)(auto_msg)
                if auto_errors:
                    with st.expander(f"Auto-enrich failed cards ({len(auto_errors)})"):
                        for cid, err in auto_errors:
                            st.markdown(f"- **`{cid}`** — {err}")

    with st.container(border=True):
        st.markdown("### CLIP & Embedding Enrichment")
        st.caption(
            "Fills cards missing both CLIP score and halfvec first, then cascades to "
            "single-missing rows without overwriting existing data."
        )

        target_raw = st.text_input(
            "Set IDs or card IDs",
            placeholder="Leave blank to check all cards — e.g. sv8, sv8pt5 or dp5-61, bw2-65",
            key="clip_enrich_targets",
        )
        set_ids, card_ids = parse_enrichment_targets(target_raw)

        set_ids, card_ids = parse_enrichment_targets(target_raw)

        count_slot = st.empty()

        def _render_backlog_caption() -> None:
            counts = get_enrichment_backlog_counts(
                set_ids=tuple(sorted(set_ids)) or None,
                card_ids=tuple(sorted(card_ids)) or None,
            )
            scope_prefix = "All cards" if not (set_ids or card_ids) else "Target"
            if counts["total_missing"] == 0:
                count_slot.caption(
                    f"{scope_prefix}: no missing CLIP scores or halfvec embeddings."
                )
            else:
                count_slot.caption(
                    f"{scope_prefix} missing: **{counts['missing_both']:,}** both · "
                    f"**{counts['missing_clip_only']:,}** CLIP only · "
                    f"**{counts['missing_halfvec_only']:,}** halfvec only"
                )

        _render_backlog_caption()

        enrich_clicked = st.button("Enrich", type="primary", key="clip_enrich_btn")

        with st.expander("Options"):
            max_cards = int(
                st.number_input(
                    "Max cards",
                    min_value=1,
                    max_value=2000,
                    value=250,
                    step=50,
                    key="clip_enrich_limit",
                )
            )
            overwrite = st.checkbox(
                "Re-enrich existing cards",
                value=False,
                key="clip_enrich_overwrite",
                help="When unchecked, existing scores and non-null embeddings are never overwritten.",
            )

        if enrich_clicked:
            if overwrite and not set_ids and not card_ids:
                st.warning(
                    "Enter specific set IDs or card IDs before enabling "
                    "**Re-enrich existing cards**."
                )
                return

            prog = st.progress(0.0)
            status = st.empty()
            errors: list[tuple[str, str]] = []

            def _on_progress(
                i: int, total: int, cid: str, score: float | None, err: str | None
            ) -> None:
                prog.progress(i / max(total, 1))
                status.caption(f"{i} / {total} · {cid}")
                if err:
                    errors.append((cid, err))

            result = enrich_cards(
                set_ids=set_ids or None,
                card_ids=card_ids or None,
                limit=max_cards,
                overwrite=overwrite,
                progress_cb=_on_progress,
            )

            prog.empty()
            status.empty()
            _reset_all_caches()
            _render_backlog_caption()

            if result.total_enriched == 0 and result.kept_existing == 0 and result.failed == 0:
                if (set_ids or card_ids) and not overwrite:
                    st.info(
                        "No missing CLIP scores or embeddings matched those IDs. Enable "
                        "**Re-enrich existing cards** under Options to overwrite them."
                    )
                else:
                    st.info("No cards matched your selection.")
            else:
                (st.warning if result.failed else st.success)(result.format_line())
                if errors:
                    with st.expander(f"Failed cards ({len(errors)})"):
                        for cid, err in errors:
                            st.markdown(f"- **`{cid}`** — {err}")


def main() -> None:
    st.html(STUDIO_CSS)
    require_admin_auth()
    st.html(
        _brand_header_html(
            "Curate cameos, orientation, shiny flags & CLIP alignment scores.",
            pill="Labeller Studio",
        )
    )
    tab_lab, tab_ingest = st.tabs(["Labelling Mode", "Fetch Sets & CLIP"])
    with tab_lab:
        render_labelling_tab()
    with tab_ingest:
        render_ingest_tab()


if __name__ == "__main__":
    main()