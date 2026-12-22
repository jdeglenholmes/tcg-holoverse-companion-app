from __future__ import annotations

import os
from pathlib import Path
from dotenv import load_dotenv

def _find_repo_root() -> Path:
    here = Path(__file__).resolve().parent
    for candidate in (here, *here.parents):
        if (candidate / "scripts" / "fetch_data" / "unified_fetch_cards_enrich.py").exists():
            return candidate
    return here

REPO_ROOT = _find_repo_root()
FETCH_SCRIPT = REPO_ROOT / "scripts" / "fetch_data" / "unified_fetch_cards_enrich.py"

# Load root .env then .env.local (local overrides root, matching Next.js convention)
for env_name in (".env", ".env.local"):
    env_path = REPO_ROOT / env_name
    if env_path.exists():
        load_dotenv(env_path, override=(env_name == ".env.local"))

CARD_TABLE = "cards_card_details"
SET_TABLE = "cards_set_details"

# Map logical fields -> exact DB column names in public.cards_card_details
COL_MAP = {
    "is_trainer": "is_trainer",                         # verify vs. supertype = 'Trainer'
    "cameo_frequency": "cameo_frequency",               # verify vs. pokemon_cameo_count
    "cameo_pokemon": "cameo_pokemon",                   # verify vs. cameo_pokemon_entities
    "rotation_angle": "rotation_angle",
    "is_shiny": "is_shiny",
    "is_primary_mythical": "is_primary_mythical",
    "is_primary_legendary": "is_primary_legendary",
    "is_primary_sublegendary": "is_primary_sublegendary",
    "mythical_cameo_count": "mythical_cameo_count",
    "legendary_cameo_count": "legendary_cameo_count",
    "sublegendary_cameo_count": "sublegendary_cameo_count",
    "human_cameo": "human_cameo",
    "human_cameo_entities": "human_cameo_entities",
    # Optional companion count column (toggle True only if present in your table)
    "human_cameo_count": "human_cameo_count",
}
WRITE_HUMAN_CAMEO_COUNT = True

# Hard allowlist for manual editor updates (prices/images are structurally unreachable)
EDITABLE_COLUMNS: frozenset[str] = frozenset(
    v for k, v in COL_MAP.items() if k != "human_cameo_count" or WRITE_HUMAN_CAMEO_COUNT
)

def _read_setting(*names: str) -> str:
    for name in names:
        val = os.getenv(name)
        if val and val.strip():
            return val.strip()
    try:
        import streamlit as st
        for name in names:
            val = st.secrets.get(name)
            if val and str(val).strip():
                return str(val).strip()
    except Exception:
        pass
    return ""

def get_supabase_credentials() -> tuple[str, str]:
    """Resolve URL and privileged write key across env vars and st.secrets."""
    url = _read_setting("SUPABASE_URL", "NEXT_PUBLIC_SUPABASE_URL")
    key = _read_setting("SUPABASE_SECRET_KEY", "SUPABASE_SERVICE_ROLE_KEY")
    if not url or not key:
        raise RuntimeError(
            "Missing SUPABASE_URL / SUPABASE_SERVICE_ROLE_KEY (or SUPABASE_SECRET_KEY) "
            "in .env, .env.local, or Streamlit Secrets."
        )
    return url, key

def get_admin_passcode() -> str:
    return _read_setting("LABELLER_PASSCODE")