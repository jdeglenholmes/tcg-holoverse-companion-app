from __future__ import annotations

import hmac
import html
import math
import subprocess
import sys

import streamlit as st

from clip_scorer import compute_single_alignment, score_missing_cards
from config import (
    COL_MAP,
    FETCH_SCRIPT,
    REPO_ROOT,
    WRITE_HUMAN_CAMEO_COUNT,
    get_admin_passcode,
)
from db import (
    load_cards_for_set,
    load_sets_with_progress,
    refresh_all_marts,
    update_card_labels,
    update_clip_score,
)

st.set_page_config(page_title="TCG Holoverse Labeller", layout="wide")


# ---------- Single-operator passcode gate (fail-closed) ----------
def require_admin_auth() -> None:
    expected = get_admin_passcode()
    if not expected:
        st.error("LABELLER_PASSCODE is not configured in Streamlit Secrets or .env.local.")
        st.stop()
    if st.session_state.get("admin_authed"):
        return
    st.title("TCG Holoverse Labeller")
    pw = st.text_input("Admin passcode", type="password")
    if st.button("Unlock", type="primary"):
        if hmac.compare_digest(pw, expected):
            st.session_state["admin_authed"] = True
            st.rerun()
        else:
            st.error("Invalid passcode.")
    st.stop()


def _parse_csv_tags(raw: str) -> list[str]:
    return [item.strip() for item in raw.split(",") if item.strip()]


def _close_editor() -> None:
    st.session_state["editor_open"] = False
    st.session_state["selected_card_id"] = None


# ---------- Side-drawer Card Editor ----------
@st.dialog(
    "Edit Card Labels",
    width="large",
    position="right",
    dismissible=True,
    on_dismiss=_close_editor,
)
def open_card_editor(cards: list[dict], card_id: str) -> None:
    idx_map = {c["card_id"]: i for i, c in enumerate(cards)}
    if card_id not in idx_map:
        st.warning("Card no longer in current filter.")
        return

    idx = idx_map[card_id]
    card = cards[idx]
    prev_id = cards[idx - 1]["card_id"] if idx > 0 else None
    next_id = cards[idx + 1]["card_id"] if idx < len(cards) - 1 else None

    def k(name: str) -> str:
        return f"{name}__{card_id}"  # isolated widget keys per card

    img_col, form_col = st.columns([1, 1.35], gap="large")

    with img_col:
        current_angle = int(card.get(COL_MAP["rotation_angle"]) or 0)
        preview_url = card.get("image_url") or ""
        if preview_url:
            safe_url = html.escape(preview_url, quote=True)
            st.markdown(
                f"""
                <div style="display:flex;justify-content:center;align-items:center;
                            padding:12px;background:#111;border-radius:10px;min-height:360px;">
                  <img src="{safe_url}"
                       style="max-width:100%;max-height:460px;border-radius:8px;
                              transform:rotate({current_angle}deg);transition:transform 0.15s;" />
                </div>
                """,
                unsafe_allow_html=True,
            )
        st.caption(f"`{card_id}` · **{card.get('name', '')}**")
        st.caption(
            f"Supertype: `{card.get('supertype')}` | Illustrator: `{card.get('illustrator')}` | "
            f"Rarity: `{card.get('rarity')}`"
        )
        clip_val = card.get("clip_text_alignment_score")
        st.metric(
            "CLIP Alignment Score",
            f"{clip_val:.4f}" if clip_val is not None else "Unscored",
        )
        if st.button("Recompute CLIP score for this card", key=k("reclip")):
            try:
                new_score = compute_single_alignment(card)
                update_clip_score(card_id, new_score)
                load_sets_with_progress.clear()
                card["clip_text_alignment_score"] = new_score
                st.toast(f"Saved CLIP score: {new_score:.4f}")
                st.rerun()
            except Exception as exc:
                st.error(f"CLIP error: {exc}")

    with form_col:
        with st.form(key=k("edit_form")):
            st.markdown("#### Core Flags & Orientation")
            c1, c2, c3 = st.columns(3)
            raw_is_trainer = card.get(COL_MAP["is_trainer"])
            is_trainer = c1.checkbox(
                "is_trainer",
                value=(
                    bool(raw_is_trainer)
                    if raw_is_trainer is not None
                    else (card.get("supertype") == "Trainer")
                ),
                key=k("is_trainer"),
            )
            is_shiny = c2.checkbox(
                "is_shiny",
                value=bool(card.get(COL_MAP["is_shiny"]) or False),
                key=k("is_shiny"),
            )
            rotation_angle = c3.selectbox(
                "rotation_angle",
                options=[0, 90, 180, 270],
                index=[0, 90, 180, 270].index(current_angle)
                if current_angle in (0, 90, 180, 270)
                else 0,
                key=k("rotation_angle"),
            )

            st.markdown("#### Pokémon Cameos")
            existing_cameos = card.get(COL_MAP["cameo_pokemon"]) or []
            cameo_pokemon_raw = st.text_input(
                "cameo_pokemon [] (comma-separated)",
                value=", ".join(existing_cameos),
                key=k("cameo_pokemon"),
            )
            cameo_frequency = st.number_input(
                "cameo_frequency",
                min_value=0,
                step=1,
                value=int(card.get(COL_MAP["cameo_frequency"]) or 0),
                key=k("cameo_frequency"),
            )

            st.markdown("#### Mythical / Legendary / Sublegendary")
            b1, b2, b3 = st.columns(3)
            is_myth = b1.checkbox(
                "is_primary_mythical",
                value=bool(card.get(COL_MAP["is_primary_mythical"]) or False),
                key=k("is_myth"),
            )
            is_leg = b2.checkbox(
                "is_primary_legendary",
                value=bool(card.get(COL_MAP["is_primary_legendary"]) or False),
                key=k("is_leg"),
            )
            is_sub = b3.checkbox(
                "is_primary_sublegendary",
                value=bool(card.get(COL_MAP["is_primary_sublegendary"]) or False),
                key=k("is_sub"),
            )

            n1, n2, n3 = st.columns(3)
            myth_cnt = n1.number_input(
                "mythical_cameo_count",
                min_value=0,
                step=1,
                value=int(card.get(COL_MAP["mythical_cameo_count"]) or 0),
                key=k("myth_cnt"),
            )
            leg_cnt = n2.number_input(
                "legendary_cameo_count",
                min_value=0,
                step=1,
                value=int(card.get(COL_MAP["legendary_cameo_count"]) or 0),
                key=k("leg_cnt"),
            )
            sub_cnt = n3.number_input(
                "sublegendary_cameo_count",
                min_value=0,
                step=1,
                value=int(card.get(COL_MAP["sublegendary_cameo_count"]) or 0),
                key=k("sub_cnt"),
            )

            st.markdown("#### Human Cameos")
            human_cameo = st.checkbox(
                "human_cameo",
                value=bool(card.get(COL_MAP["human_cameo"]) or False),
                key=k("human_cameo"),
            )
            existing_humans = card.get(COL_MAP["human_cameo_entities"]) or []
            human_entities_raw = st.text_input(
                "human_cameo_entities [] (comma-separated)",
                value=", ".join(existing_humans),
                key=k("human_entities"),
            )

            s1, s2 = st.columns(2)
            save_only = s1.form_submit_button("Save", width="stretch")
            save_next = s2.form_submit_button(
                "Save & Next Card", type="primary", width="stretch"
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
            load_sets_with_progress.clear()
            st.toast(f"Saved {card_id}")

            if save_next and next_id:
                st.session_state["selected_card_id"] = next_id
                st.session_state["editor_open"] = True
            else:
                _close_editor()
            st.rerun()

        nav1, nav2, nav3 = st.columns(3)
        if nav1.button("← Prev", disabled=prev_id is None, key=k("prev"), width="stretch"):
            st.session_state["selected_card_id"] = prev_id
            st.rerun()
        nav2.button("Close", key=k("close"), on_click=_close_editor, width="stretch")
        if nav3.button("Next →", disabled=next_id is None, key=k("next"), width="stretch"):
            st.session_state["selected_card_id"] = next_id
            st.rerun()


# ---------- Tab 1: Fetch New Sets + Auto CLIP ----------
def render_ingest_tab() -> None:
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
                load_sets_with_progress.clear()
            else:
                status.update(label=f"Fetch exited with code {rc}.", state="error")
                return

        if apply_changes and auto_clip:
            st.divider()
            st.markdown("#### Auto-calculating `clip_text_alignment_score` (NULL rows only)")
            set_list = [s.strip() for s in target_sets.split(",") if s.strip()] or None
            prog = st.progress(0.0)
            msg = st.empty()

            def _cb(i: int, total: int, cid: str, score: float | None, err: str | None) -> None:
                prog.progress(i / max(total, 1))
                if err:
                    msg.warning(f"[{i}/{total}] {cid} failed: {err}")
                else:
                    msg.info(f"[{i}/{total}] {cid} -> {score:.4f}")

            try:
                scored, failed = score_missing_cards(set_ids=set_list, limit=500, progress_cb=_cb)
                load_sets_with_progress.clear()
                if scored == 0 and failed == 0:
                    prog.empty()
                    st.info("No newly inserted cards were missing CLIP scores.")
                else:
                    st.success(f"CLIP batch finished: {scored} scored, {failed} failed.")
            except Exception as exc:
                prog.empty()
                st.error(f"CLIP batch aborted: {exc}")

    st.divider()
    st.markdown("#### Standalone CLIP Backfill (NULL rows only)")
    b1, b2 = st.columns([2, 1])
    clip_sets_raw = b1.text_input("Limit to set_id(s) (blank = latest missing)", key="clip_only_sets")
    clip_limit = int(b2.number_input("Max cards per batch", min_value=1, max_value=2000, value=100))
    if st.button("Score Missing CLIP Rows"):
        set_list = [s.strip() for s in clip_sets_raw.split(",") if s.strip()] or None
        prog = st.progress(0.0)
        msg = st.empty()
        try:
            scored, failed = score_missing_cards(
                set_ids=set_list,
                limit=clip_limit,
                progress_cb=lambda i, t, cid, sc, er: (
                    prog.progress(i / max(t, 1)),
                    msg.warning(f"{cid}: {er}") if er else msg.info(f"[{i}/{t}] {cid}: {sc:.4f}"),
                ),
            )
            load_sets_with_progress.clear()
            if scored == 0 and failed == 0:
                prog.empty()
                st.info("No cards missing CLIP scores matched that filter.")
            else:
                st.success(f"Done: {scored} scored, {failed} failed.")
        except Exception as exc:
            prog.empty()
            st.error(f"CLIP batch aborted: {exc}")


# ---------- Tab 2: Labelling Mode (Sets -> Gallery -> Side Drawer) ----------
def render_labelling_tab() -> None:
    selected_set = st.session_state.get("selected_set_id")

    if not selected_set:
        st.subheader("Select a Set to Label")
        df_sets = load_sets_with_progress()
        if df_sets.empty:
            st.info("No sets found in Supabase.")
            return

        f1, f2 = st.columns([2, 1])
        q = f1.text_input("Search set name or ID", placeholder="sv10, Prismatic, etc.")
        only_missing_clip = f2.checkbox("Only sets with missing CLIP scores")

        if q:
            mask = df_sets["name"].str.contains(q, case=False, na=False) | df_sets["set_id"].str.contains(
                q, case=False, na=False
            )
            df_sets = df_sets[mask]
        if only_missing_clip:
            df_sets = df_sets[df_sets["missing_clip"] > 0]

        cols_per_row = 4
        rows_list = df_sets.to_dict("records")
        for start in range(0, len(rows_list), cols_per_row):
            cols = st.columns(cols_per_row)
            for col, row in zip(cols, rows_list[start : start + cols_per_row]):
                with col.container(border=True):
                    st.markdown(f"**{row.get('name', row['set_id'])}**")
                    st.caption(f"`{row['set_id']}` · {row.get('release_date') or '—'}")
                    st.caption(
                        f"Cards: **{row['db_cards']}** · Missing CLIP: **{row['missing_clip']}** · "
                        f"Cameos tagged: **{row['with_cameo']}**"
                    )
                    if st.button("Open Gallery", key=f"open_{row['set_id']}", width="stretch"):
                        st.session_state["selected_set_id"] = row["set_id"]
                        st.session_state["gallery_page"] = 1
                        st.rerun()
        return

    # Gallery view for selected set
    top1, top2, top3, top4 = st.columns([1.2, 2.5, 1.5, 1.3])
    if top1.button("← All Sets"):
        st.session_state["selected_set_id"] = None
        _close_editor()
        st.rerun()

    cards = load_cards_for_set(selected_set)
    search_card = top2.text_input(
        "Filter card name or ID",
        label_visibility="collapsed",
        placeholder="Search card...",
    )
    quick_filter = top3.selectbox(
        "Filter",
        ["All cards", "Missing CLIP", "No cameos yet", "Shinies only"],
        label_visibility="collapsed",
    )
    if top4.button("Refresh Gold Marts", width="stretch"):
        with st.spinner("Calling refresh_all_marts()..."):
            refresh_all_marts()
        st.toast("Gold marts refreshed.")

    filtered = cards
    if search_card:
        needle = search_card.lower()
        filtered = [
            c
            for c in filtered
            if needle in (c.get("name") or "").lower() or needle in c["card_id"].lower()
        ]
    if quick_filter == "Missing CLIP":
        filtered = [c for c in filtered if c.get("clip_text_alignment_score") is None]
    elif quick_filter == "No cameos yet":
        filtered = [
            c
            for c in filtered
            if not (c.get(COL_MAP["cameo_pokemon"]) or []) and not c.get(COL_MAP["human_cameo"])
        ]
    elif quick_filter == "Shinies only":
        filtered = [c for c in filtered if c.get(COL_MAP["is_shiny"])]

    per_page = 25
    total_pages = max(1, math.ceil(len(filtered) / per_page))
    page = min(st.session_state.get("gallery_page", 1), total_pages)
    p1, p2, p3 = st.columns([3, 1, 1])
    p1.caption(f"Set `{selected_set}` — showing {len(filtered)} of {len(cards)} card(s)")
    if p2.button("Prev page", disabled=page <= 1):
        st.session_state["gallery_page"] = page - 1
        st.rerun()
    if p3.button("Next page", disabled=page >= total_pages):
        st.session_state["gallery_page"] = page + 1
        st.rerun()

    page_cards = filtered[(page - 1) * per_page : page * per_page]
    cols_per_row = 5
    for start in range(0, len(page_cards), cols_per_row):
        cols = st.columns(cols_per_row)
        for col, card in zip(cols, page_cards[start : start + cols_per_row]):
            with col.container(border=True):
                if card.get("image_url"):
                    st.image(card["image_url"], width="stretch")
                clip_val = card.get("clip_text_alignment_score")
                badges = []
                if card.get(COL_MAP["is_shiny"]):
                    badges.append("✨")
                if card.get(COL_MAP["human_cameo"]):
                    badges.append("🧑")
                if card.get(COL_MAP["cameo_pokemon"]):
                    badges.append(f"🐾{len(card[COL_MAP['cameo_pokemon']])}")
                angle = int(card.get(COL_MAP["rotation_angle"]) or 0)
                if angle:
                    badges.append(f"↻{angle}°")
                clip_label = f"{clip_val:.2f}" if clip_val is not None else "no-CLIP"
                label = f"{card['card_id']} · {clip_label}" + (f" {' '.join(badges)}" if badges else "")
                if st.button(label, key=f"card_{card['card_id']}", width="stretch"):
                    st.session_state["selected_card_id"] = card["card_id"]
                    st.session_state["editor_open"] = True
                    st.rerun()

    if st.session_state.get("editor_open") and st.session_state.get("selected_card_id"):
        open_card_editor(filtered, st.session_state["selected_card_id"])


def main() -> None:
    require_admin_auth()
    st.title("TCG Holoverse — Companion Studio")
    tab_lab, tab_ingest = st.tabs(["Labelling Mode", "Fetch Sets & CLIP"])
    with tab_lab:
        render_labelling_tab()
    with tab_ingest:
        render_ingest_tab()


if __name__ == "__main__":
    main()