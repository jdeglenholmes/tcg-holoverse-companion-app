# scripts/fetch_data/unified_fetch_cards_enrich.py
from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from urllib.parse import quote

import requests
from dotenv import find_dotenv, load_dotenv
from requests.adapters import HTTPAdapter
from supabase import Client, create_client
from urllib3.util.retry import Retry

try:
    from tqdm import tqdm
    from tqdm.contrib.logging import logging_redirect_tqdm

    HAS_TQDM = True
except ImportError:
    HAS_TQDM = False

logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s | %(message)s")
logger = logging.getLogger("HoloversePipeline")
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)

# ---------------------------------------------------------------------------
# Endpoints & Constants
# ---------------------------------------------------------------------------
CARDDEX_BASE = "https://api.carddex.dev/compat/pokemontcg/v2"
PTCG_BASE = "https://api.pokemontcg.io/v2"
TCGDEX_BASE = "https://api.tcgdex.net/v2/en"
FRANKFURTER_URL = "https://api.frankfurter.app/latest?from=USD&to=EUR"

SET_TABLE = "cards_set_details"
CARD_TABLE = "cards_card_details"
POKEDEX_TABLE = "videogame_pokedex_details"

# Canonical Pokédex bounds (1 <= pokedex_number < 10001).
# Rows with NULL, < 1, or >= 10001 contain alternate forms and polluted/card data.
CANONICAL_DEX_MIN = 1
CANONICAL_DEX_MAX_EXCLUSIVE = 10001

INSERT_BATCH_SIZE = 200
RPC_BATCH_SIZE = 250
ALL_STAGES = ("sets", "cards", "audit", "tera", "prices", "marts")
DEFAULT_STAGES = ("sets", "cards", "prices", "marts")

BAD_IMAGE_PATTERNS = re.compile(
    r"(cardback|/back\.|_back\.|reverse_back|placeholder|no-image|missing)",
    re.IGNORECASE,
)
TERA_WORD_PATTERN = re.compile(r"\btera\b", re.IGNORECASE)
TERA_RULE_PATTERN = re.compile(
    r"(As long as this Pokémon is on your Bench, prevent all damage done to this Pokémon by attacks|\bTera\b)",
    re.IGNORECASE,
)
RARE_PATTERN = re.compile(
    r"(rare|holo|secret|ultra|gold|shiny|ace|radiant|illustration)",
    re.IGNORECASE,
)
TRAINER_OWNER_PREFIX = re.compile(r"^[A-Za-zÀ-ÿ0-9.\- ]+?'s\s+", re.IGNORECASE)
# Allow hyphen for EX/GX/V/VMAX/VSTAR/V-UNION/LV.X; require whitespace for short tags so Nidoran-M stays intact
CARD_MECHANIC_SUFFIX = re.compile(
    r"(?:(?:\s+|-)(?:ex|GX|VMAX|VSTAR|V-UNION|V|LV\.X)(?=\s|$)|\s+(?:BREAK|Prime|LEGEND|Tag Team|FB|SP|GL|E4|C|G|M|◇|★)(?=\s|$)).*$",
    re.IGNORECASE,
)
CARD_PREFIX_STRIP = re.compile(
    r"^(?:Radiant|Shining|Dark|Light|Mega|M|Alolan|Galarian|Hisuian|Paldean|Flying|Surfing|Team Rocket's)\s+",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# Generic Parsing & Formatting Helpers
# ---------------------------------------------------------------------------
def _safe_int(val: Any) -> int | None:
    """Safely convert ints, numeric strings, or integral floats to int; reject bool/None."""
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, int):
        return val
    try:
        s = str(val).strip()
        if not s:
            return None
        f = float(s)
        return int(f) if f.is_integer() else None
    except (TypeError, ValueError):
        return None


def _parse_pos_float(raw: Any) -> float | None:
    if raw is None or isinstance(raw, bool):
        return None
    try:
        val = round(float(raw), 2)
        return val if val > 0 else None
    except (TypeError, ValueError):
        return None


def is_pos_price(val: Any) -> bool:
    if val is None or isinstance(val, bool):
        return False
    try:
        return float(val) > 0
    except (TypeError, ValueError):
        return False


def prices_differ(old_val: Any, new_val: float) -> bool:
    if not is_pos_price(old_val):
        return True
    return abs(round(float(old_val), 2) - new_val) >= 0.01


def sql_literal(val: Any) -> str:
    if val is None:
        return "NULL"
    if isinstance(val, bool):
        return "TRUE" if val else "FALSE"
    if isinstance(val, (int, float)):
        return str(val)
    return "'" + str(val).replace("'", "''") + "'"


def sql_text_array(values: list[str]) -> str:
    if not values:
        return "ARRAY[]::text[]"
    escaped = ["'" + v.replace("'", "''") + "'" for v in values]
    return f"ARRAY[{', '.join(escaped)}]::text[]"


def sql_jsonb(val: Any) -> str:
    raw = json.dumps(val, ensure_ascii=False).replace("'", "''")
    return f"'{raw}'::jsonb"


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows and not fieldnames:
        return
    cols = fieldnames or list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        writer.writeheader()
        for r in rows:
            serialized = {
                k: (json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v)
                for k, v in r.items()
            }
            writer.writerow(serialized)


# ---------------------------------------------------------------------------
# Concurrency, Rate Limiting & Circuit Breaker
# ---------------------------------------------------------------------------
class HostRateLimiter:
    """Thread-safe minimum-interval limiter per upstream API host."""

    def __init__(self, rpm_limits: dict[str, int]) -> None:
        self._lock = threading.Lock()
        self._next_allowed: dict[str, float] = {}
        self._min_intervals = {
            host: (60.0 / rpm if rpm > 0 else 0.0) for host, rpm in rpm_limits.items()
        }

    def wait(self, host: str) -> None:
        interval = self._min_intervals.get(host, 0.25)
        if interval <= 0:
            return
        with self._lock:
            now = time.monotonic()
            scheduled = max(now, self._next_allowed.get(host, 0.0))
            self._next_allowed[host] = scheduled + interval
            sleep_for = scheduled - now
        if sleep_for > 0:
            time.sleep(sleep_for)


class CircuitBreaker:
    """Stops hammering deprecated/unavailable APIs (e.g., pokemontcg.io post-shutdown)."""

    def __init__(self, name: str, max_failures: int = 3, disabled: bool = False) -> None:
        self.name = name
        self.max_failures = max_failures
        self._failures = 0
        self._open = disabled
        self._lock = threading.Lock()

    @property
    def is_open(self) -> bool:
        with self._lock:
            return self._open

    def record_success(self) -> None:
        with self._lock:
            self._failures = 0

    def record_failure(self, reason: str, trip_immediately: bool = False) -> None:
        with self._lock:
            if self._open:
                return
            self._failures += 1
            if trip_immediately or self._failures >= self.max_failures:
                self._open = True
                logger.warning(
                    "Circuit breaker OPEN for %s (%s). Skipping remaining calls to this host.",
                    self.name,
                    reason,
                )


class HttpClient:
    """Shared retry-aware HTTP client with thread-local sessions & host rate limits."""

    def __init__(
        self,
        carddex_key: str,
        ptcg_key: str,
        limiter: HostRateLimiter,
        ptcg_breaker: CircuitBreaker,
    ) -> None:
        self.carddex_key = carddex_key
        self.ptcg_key = ptcg_key
        self.limiter = limiter
        self.ptcg_breaker = ptcg_breaker
        self._local = threading.local()

    def _session(self) -> requests.Session:
        sess = getattr(self._local, "session", None)
        if sess is None:
            sess = requests.Session()
            retries = Retry(
                total=4,
                backoff_factor=1.0,
                status_forcelist=[429, 500, 502, 503, 504],
                allowed_methods=["GET", "HEAD"],
                respect_retry_after_header=True,
            )
            adapter = HTTPAdapter(max_retries=retries)
            sess.mount("https://", adapter)
            sess.mount("http://", adapter)
            self._local.session = sess
        return sess

    def get_json(
        self,
        host: str,
        url: str,
        params: dict[str, Any] | None = None,
        timeout: int = 20,
    ) -> dict[str, Any] | list[Any] | None:
        if host == "ptcg" and self.ptcg_breaker.is_open:
            return None

        headers: dict[str, str] = {"Accept": "application/json"}
        if host == "carddex" and self.carddex_key:
            headers["X-API-Key"] = self.carddex_key
        elif host == "ptcg" and self.ptcg_key:
            headers["X-Api-Key"] = self.ptcg_key

        self.limiter.wait(host)
        try:
            resp = self._session().get(url, params=params, headers=headers, timeout=timeout)
            if resp.status_code == 200:
                if host == "ptcg":
                    self.ptcg_breaker.record_success()
                return resp.json()
            if host == "ptcg" and resp.status_code in (401, 403, 410):
                self.ptcg_breaker.record_failure(f"HTTP {resp.status_code}", trip_immediately=True)
            elif host == "ptcg" and resp.status_code >= 500:
                self.ptcg_breaker.record_failure(f"HTTP {resp.status_code}")
            elif resp.status_code != 404:
                logger.warning("HTTP %s from %s (%s)", resp.status_code, host, url)
            return None
        except requests.RequestException as exc:
            if host == "ptcg":
                self.ptcg_breaker.record_failure(type(exc).__name__)
            else:
                logger.warning("Request error on %s (%s): %s", host, url, exc)
            return None

    def head(self, url: str, timeout: int = 6) -> requests.Response:
        return self._session().head(url, timeout=timeout, allow_redirects=True)


# ---------------------------------------------------------------------------
# Environment & Supabase Helpers
# ---------------------------------------------------------------------------
def load_env_and_clients() -> tuple[Client, str, str]:
    local_env = find_dotenv(".env.local")
    prod_env = find_dotenv(".env.production")
    if local_env:
        load_dotenv(local_env, override=False)
    if prod_env:
        load_dotenv(prod_env, override=False)

    sb_url = os.getenv("SUPABASE_URL") or os.getenv("NEXT_PUBLIC_SUPABASE_URL")
    sb_key = os.getenv("SUPABASE_SECRET_KEY") or os.getenv("SUPABASE_SERVICE_ROLE_KEY")
    if not sb_url or not sb_key:
        logger.error("Missing SUPABASE_URL or SUPABASE_SECRET_KEY in environment.")
        sys.exit(1)

    return (
        create_client(sb_url, sb_key),
        os.getenv("CARDDEX_API_KEY", "").strip(),
        os.getenv("POKEMONTCG_API_KEY", "").strip(),
    )


def fetch_all_rows(
    sb: Client,
    table: str,
    columns: str,
    order_col: str,
    page_size: int = 1000,
) -> list[dict[str, Any]]:
    """Deterministically paginate a table ordered by its PK to bypass PostgREST's 1,000-row cap."""
    rows: list[dict[str, Any]] = []
    offset = 0
    while True:
        res = (
            sb.table(table)
            .select(columns)
            .order(order_col)
            .range(offset, offset + page_size - 1)
            .execute()
        )
        batch = res.data or []
        rows.extend(batch)
        if len(batch) < page_size:
            break
        offset += page_size
    return rows


def fetch_canonical_pokedex(sb: Client, page_size: int = 1000) -> list[dict[str, Any]]:
    """Fetch only canonical Pokédex species (1 <= pokedex_number < 10001), ordered by PK."""
    rows: list[dict[str, Any]] = []
    offset = 0
    while True:
        res = (
            sb.table(POKEDEX_TABLE)
            .select("pokedex_number, pokemon_name, is_mythical, is_legendary, is_sublegendary")
            .gte("pokedex_number", CANONICAL_DEX_MIN)
            .lt("pokedex_number", CANONICAL_DEX_MAX_EXCLUSIVE)
            .order("pokemon_name")
            .range(offset, offset + page_size - 1)
            .execute()
        )
        batch = res.data or []
        rows.extend(batch)
        if len(batch) < page_size:
            break
        offset += page_size
    return rows


# ---------------------------------------------------------------------------
# Normalization & Canonical Pokédex Index
# ---------------------------------------------------------------------------
def normalize_date(raw: str | None) -> str | None:
    if not raw:
        return None
    cleaned = str(raw).strip().replace("/", "-")
    m = re.match(r"^(\d{4}-\d{2}-\d{2})", cleaned)
    return m.group(1) if m else None


def normalize_supertype(raw: str | None) -> str:
    val = (raw or "").strip().lower()
    if val in ("pokémon", "pokemon"):
        return "Pokemon"
    if val == "trainer":
        return "Trainer"
    if val == "energy":
        return "Energy"
    return (raw or "").strip() or "Pokemon"


def normalize_subtypes(raw: Any) -> list[str]:
    if not raw:
        return []
    if isinstance(raw, str):
        items = [s.strip() for s in raw.strip("{}").split(",") if s.strip()]
    elif isinstance(raw, list):
        items = [str(s).strip() for s in raw if str(s).strip()]
    else:
        return []

    mapping = {
        "stage1": "Stage 1",
        "stage2": "Stage 2",
        "basic": "Basic",
        "tera": "Tera",
        "tag team": "Tag Team",
        "ace spec": "ACE SPEC",
        "gold star": "Gold Star",
        "prism star": "Prism Star",
        "v-union": "V-UNION",
        "vmax": "VMAX",
        "vstar": "VSTAR",
        "lv.x": "LV.X",
        "break": "BREAK",
    }
    normalized = [mapping.get(item.lower(), item) for item in items]
    return list(dict.fromkeys(normalized))


class PokedexIndex:
    """In-memory index over canonical public.videogame_pokedex_details (1 <= dex < 10001)."""

    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self.by_num: dict[int, dict[str, Any]] = {}
        self.by_name_lower: dict[str, dict[str, Any]] = {}
        skipped_out_of_range = 0
        collisions: list[str] = []

        for row in rows:
            num = _safe_int(row.get("pokedex_number"))
            name = (row.get("pokemon_name") or "").strip()

            if (
                num is None
                or not (CANONICAL_DEX_MIN <= num < CANONICAL_DEX_MAX_EXCLUSIVE)
                or not name
            ):
                skipped_out_of_range += 1
                continue

            normalized_row = {**row, "pokedex_number": num, "pokemon_name": name}

            if num in self.by_num:
                existing = self.by_num[num]
                collisions.append(f"#{num}: '{existing['pokemon_name']}' vs '{name}'")
                # Keep shorter canonical species name if polluted/card text shares a canonical ID
                if len(name) < len(existing["pokemon_name"]):
                    self.by_num[num] = normalized_row
            else:
                self.by_num[num] = normalized_row

        # Build name index strictly from deduplicated by_num so both indexes stay 1:1 and non-NULL
        for row in self.by_num.values():
            self.by_name_lower[row["pokemon_name"].lower()] = row

        if skipped_out_of_range:
            logger.warning(
                "Ignored %d non-canonical/NULL row(s) from %s outside [%d, %d).",
                skipped_out_of_range,
                POKEDEX_TABLE,
                CANONICAL_DEX_MIN,
                CANONICAL_DEX_MAX_EXCLUSIVE,
            )
        if collisions:
            sample = "; ".join(collisions[:10])
            suffix = f" (+{len(collisions) - 10} more)" if len(collisions) > 10 else ""
            logger.warning(
                "Duplicate pokedex_number found inside [%d, %d) — kept shortest name: %s%s",
                CANONICAL_DEX_MIN,
                CANONICAL_DEX_MAX_EXCLUSIVE,
                sample,
                suffix,
            )

        logger.info(
            "Loaded %d canonical Pokédex species (%d <= pokedex_number < %d).",
            len(self.by_num),
            CANONICAL_DEX_MIN,
            CANONICAL_DEX_MAX_EXCLUSIVE,
        )

        # Longest-first matching ensures 'Porygon-Z' matches before 'Porygon';
        # (?<!\w)...(?!\w) handles trailing punctuation/symbols (e.g. 'Mime Jr.', 'Nidoran♀').
        sorted_names = sorted(self.by_name_lower.keys(), key=len, reverse=True)
        self._pattern = (
            re.compile(
                r"(?<!\w)(" + "|".join(re.escape(n) for n in sorted_names) + r")(?!\w)",
                re.IGNORECASE,
            )
            if sorted_names
            else None
        )

    def resolve(
        self,
        card_name: str,
        supertype: str,
        api_dex_numbers: list[Any] | None = None,
    ) -> tuple[int | None, dict[str, Any] | None, str]:
        """Returns (canonical_pokedex_number, pokedex_row, match_source)."""
        if api_dex_numbers:
            for candidate in api_dex_numbers:
                num = _safe_int(candidate)
                if num is not None and num in self.by_num:
                    return num, self.by_num[num], "api_dex"

        if supertype != "Pokemon" or not card_name:
            return None, None, "non_pokemon"

        cleaned = card_name.strip()
        left = cleaned.split(" & ")[0].strip()
        stripped = TRAINER_OWNER_PREFIX.sub("", left)
        stripped = CARD_PREFIX_STRIP.sub("", stripped)
        stripped = CARD_MECHANIC_SUFFIX.sub("", stripped).strip()

        for cand in (left.lower(), stripped.lower()):
            if cand in self.by_name_lower:
                row = self.by_name_lower[cand]
                return row["pokedex_number"], row, "name_exact"

        if self._pattern:
            match = self._pattern.search(left)
            if match:
                row = self.by_name_lower[match.group(1).lower()]
                return row["pokedex_number"], row, "name_regex"

        return None, None, "unresolved"


# ---------------------------------------------------------------------------
# Upstream API Fetchers
# ---------------------------------------------------------------------------
def tcgdex_id_candidates(card_id: str) -> list[str]:
    """Translates pokemontcg.io IDs to likely TCGdex IDs (e.g., sv3pt5-1 -> sv03.5-001)."""
    cands = [card_id]
    pt_id = card_id.replace("pt5", ".5")
    if pt_id != card_id:
        cands.append(pt_id)

    m = re.match(r"^([a-z]+)(\d+)(\.\d+)?-(.+)$", pt_id, re.IGNORECASE)
    if m:
        prefix, num, sub, local = m.groups()
        padded_set = f"{prefix}{int(num):02d}{sub or ''}"
        padded_local = local.zfill(3) if local.isdigit() else local
        cands.extend(
            [
                f"{padded_set}-{local}",
                f"{padded_set}-{padded_local}",
                f"{pt_id.split('-')[0]}-{padded_local}",
            ]
        )

    return list(dict.fromkeys(cands))


def fetch_upstream_sets(http: HttpClient, include_ptcg: bool = True) -> dict[str, dict[str, Any]]:
    """Fetches canonical sets from CardDex compat v2, optionally supplementing gaps from PTCG v2."""
    sets_by_id: dict[str, dict[str, Any]] = {}

    def _collect(host: str, base_url: str, source_tag: str) -> None:
        page = 1
        while True:
            payload = http.get_json(
                host,
                f"{base_url}/sets",
                params={"page": page, "pageSize": 250},
            )
            if not isinstance(payload, dict):
                break
            batch = payload.get("data") or []
            for s in batch:
                sid = (s.get("id") or "").strip()
                if not sid or sid in sets_by_id:
                    continue
                sets_by_id[sid] = {
                    "set_id": sid,
                    "name": (s.get("name") or sid).strip(),
                    "series": (s.get("series") or "Unknown").strip(),
                    "release_date": normalize_date(s.get("releaseDate")),
                    "total_cards": _safe_int(s.get("printedTotal")) or _safe_int(s.get("total")),
                    "pseudo_total_cards": _safe_int(s.get("total")) or _safe_int(s.get("printedTotal")),
                    "_source": source_tag,
                }
            total = payload.get("totalCount")
            if not batch or len(batch) < 250 or (isinstance(total, int) and page * 250 >= total):
                break
            page += 1

    _collect("carddex", CARDDEX_BASE, "carddex_v2")
    if include_ptcg:
        _collect("ptcg", PTCG_BASE, "ptcg_v2")

    return sets_by_id


def fetch_set_cards_compat(
    http: HttpClient,
    host: str,
    base_url: str,
    set_id: str,
    include_prices: bool = True,
) -> dict[str, dict[str, Any]]:
    """Paginates all cards for a single set using pokemontcg.io v2 compatible schema."""
    fields = [
        "id",
        "name",
        "artist",
        "supertype",
        "subtypes",
        "types",
        "hp",
        "convertedRetreatCost",
        "rarity",
        "set",
        "images",
        "rules",
        "nationalPokedexNumbers",
    ]
    if include_prices:
        fields.extend(["tcgplayer", "cardmarket"])

    cards_by_id: dict[str, dict[str, Any]] = {}
    page = 1
    while True:
        payload = http.get_json(
            host,
            f"{base_url}/cards",
            params={
                "q": f"set.id:{set_id}",
                "page": page,
                "pageSize": 250,
                "select": ",".join(fields),
            },
        )
        if not isinstance(payload, dict):
            break
        batch = payload.get("data") or []
        for c in batch:
            cid = (c.get("id") or "").strip()
            if cid:
                cards_by_id[cid] = c
        total = payload.get("totalCount")
        if not batch or len(batch) < 250 or (isinstance(total, int) and page * 250 >= total):
            break
        page += 1

    return cards_by_id


def fetch_single_card_bridge(http: HttpClient, card_id: str) -> dict[str, Any]:
    """Resolves verified front image, subtypes, types, rules, and dex numbers across bridges."""
    encoded = quote(card_id, safe="-_.")

    # 1. PTCG v2 (preferred for Tera subtypes & nationalPokedexNumbers until Mar 2027)
    ptcg = http.get_json("ptcg", f"{PTCG_BASE}/cards/{encoded}", timeout=12)
    if isinstance(ptcg, dict) and isinstance(ptcg.get("data"), dict):
        data = ptcg["data"]
        imgs = data.get("images") or {}
        front = imgs.get("large") or imgs.get("small")
        if front and not BAD_IMAGE_PATTERNS.search(front):
            return {
                "source": "pokemontcg_v2",
                "front_image_url": front,
                "subtypes": normalize_subtypes(data.get("subtypes")),
                "types": data.get("types") or [],
                "rules": data.get("rules") or [],
                "dex_numbers": data.get("nationalPokedexNumbers") or [],
            }

    # 2. CardDex compat v2
    cd = http.get_json("carddex", f"{CARDDEX_BASE}/cards/{encoded}", timeout=12)
    if isinstance(cd, dict) and isinstance(cd.get("data"), dict):
        data = cd["data"]
        imgs = data.get("images") or {}
        front = imgs.get("large") or imgs.get("small")
        if front and not BAD_IMAGE_PATTERNS.search(front):
            return {
                "source": "carddex_v2",
                "front_image_url": front,
                "subtypes": normalize_subtypes(data.get("subtypes")),
                "types": data.get("types") or [],
                "rules": data.get("rules") or [],
                "dex_numbers": data.get("nationalPokedexNumbers") or [],
            }

    # 3. TCGdex v2 (no-key fallback with ID normalization)
    for cand in tcgdex_id_candidates(card_id):
        td = http.get_json("tcgdex", f"{TCGDEX_BASE}/cards/{quote(cand, safe='-_.')}", timeout=10)
        if isinstance(td, dict) and td.get("id"):
            base_img = td.get("image")
            front = f"{base_img}/high.webp" if base_img else None
            return {
                "source": "tcgdex_v2",
                "front_image_url": front if (front and not BAD_IMAGE_PATTERNS.search(front)) else None,
                "subtypes": normalize_subtypes([td["stage"]] if td.get("stage") else []),
                "types": td.get("types") or [],
                "rules": [td["effect"]] if td.get("effect") else [],
                "dex_numbers": td.get("dexId") or [],
            }

    return {
        "source": "NOT_FOUND",
        "front_image_url": None,
        "subtypes": [],
        "types": [],
        "rules": [],
        "dex_numbers": [],
    }


def fetch_all_ptcg_tera_cards(http: HttpClient) -> list[dict[str, Any]]:
    """Paginates PTCG API v2 for subtypes:Tera (returns [] cleanly if breaker is open)."""
    all_cards: list[dict[str, Any]] = []
    page = 1
    while not http.ptcg_breaker.is_open:
        payload = http.get_json(
            "ptcg",
            f"{PTCG_BASE}/cards",
            params={
                "q": "subtypes:Tera",
                "page": page,
                "pageSize": 250,
                "select": "id,name,supertype,subtypes,types,set",
            },
        )
        if not isinstance(payload, dict):
            break
        batch = payload.get("data") or []
        total = payload.get("totalCount") or 0
        all_cards.extend(batch)
        logger.info("Fetched PTCG Tera page %d: %d/%d", page, len(all_cards), total)
        if not batch or len(all_cards) >= total:
            break
        page += 1
    return all_cards


# ---------------------------------------------------------------------------
# Price Parsing & Card Classification Helpers
# ---------------------------------------------------------------------------
def get_usd_to_eur_rate(http: HttpClient) -> float:
    payload = http.get_json("frankfurter", FRANKFURTER_URL, timeout=8)
    if isinstance(payload, dict):
        rate = (payload.get("rates") or {}).get("EUR")
        try:
            if rate and float(rate) > 0:
                return float(rate)
        except (TypeError, ValueError):
            pass
    return 0.92


def normalize_base_card_id(card_id: str) -> str:
    base = re.sub(r"_A\d+$", "_A", card_id)
    return re.sub(r"(?<=\d)[a-b]$", "", base)


def _extract_tcg_variant(variant: Any) -> float | None:
    if not isinstance(variant, dict):
        return None
    for k in ("market", "mid", "low", "directLow"):
        val = _parse_pos_float(variant.get(k))
        if val is not None:
            return val
    return None


def extract_tcgplayer_usd(card_payload: dict[str, Any]) -> float | None:
    prices = (card_payload.get("tcgplayer") or {}).get("prices") or {}
    if not isinstance(prices, dict) or not prices:
        return None
    priority = [
        "unlimitedHolofoil",
        "unlimitedNormal",
        "1stEditionHolofoil",
        "1stEditionNormal",
        "shadowlessHolofoil",
        "shadowless",
        "holofoil",
        "1stEdition",
        "reverseHolofoil",
        "normal",
    ]
    for vk in priority:
        val = _extract_tcg_variant(prices.get(vk))
        if val is not None:
            return val
    for vk, obj in prices.items():
        if vk not in priority:
            val = _extract_tcg_variant(obj)
            if val is not None:
                return val
    return None


def extract_cardmarket_eur(card_payload: dict[str, Any]) -> float | None:
    prices = (card_payload.get("cardmarket") or {}).get("prices") or {}
    if not isinstance(prices, dict) or not prices:
        return None
    priority = [
        "trendPrice",
        "averageSellPrice",
        "avg7",
        "avg30",
        "avg1",
        "lowPrice",
        "suggestedPrice",
        "lowPriceExPlus",
        "reverseHoloTrend",
        "reverseHoloSell",
        "reverseHoloAvg7",
        "reverseHoloAvg30",
        "reverseHoloAvg1",
        "reverseHoloLow",
    ]
    for field in priority:
        val = _parse_pos_float(prices.get(field))
        if val is not None:
            return val
    for field, raw_val in prices.items():
        if field not in priority:
            val = _parse_pos_float(raw_val)
            if val is not None:
                return val
    return None


def is_non_rare_energy(upstream_card: dict[str, Any], db_row: dict[str, Any]) -> bool:
    supertype = normalize_supertype(upstream_card.get("supertype") or db_row.get("supertype")).lower()
    rarity = str(upstream_card.get("rarity") or db_row.get("rarity") or "")
    is_energy = supertype == "energy" or db_row.get("set_id") == "sve"
    return is_energy and not bool(RARE_PATTERN.search(rarity))


def check_image_health(http: HttpClient, url: str | None, verify_http: bool) -> tuple[bool, str]:
    if not url or not url.strip():
        return True, "MISSING_URL"
    clean = url.strip()
    if BAD_IMAGE_PATTERNS.search(clean):
        return True, "REVERSE_OR_BACK_URL_PATTERN"
    if not clean.startswith("http"):
        return True, "INVALID_SCHEME"
    if verify_http:
        try:
            resp = http.head(clean, timeout=6)
            if resp.status_code >= 400:
                return True, f"HTTP_{resp.status_code}"
            content_len = _safe_int(resp.headers.get("Content-Length")) or 0
            if 0 < content_len < 18_000:
                return True, f"SUSPICIOUSLY_SMALL_IMAGE_{content_len}B"
        except requests.RequestException as exc:
            return True, f"HTTP_ERROR_{type(exc).__name__}"
    return False, "OK"


def detect_is_shiny(name: str, rarity: str, subtypes: list[str]) -> bool:
    r_low = rarity.lower()
    s_low = {s.lower() for s in subtypes}
    n_low = name.lower()
    return (
        "shiny" in r_low
        or "radiant" in r_low
        or "radiant" in s_low
        or "gold star" in s_low
        or n_low.startswith("shining ")
        or "★" in name
    )


def detect_is_tera(name: str, subtypes: list[str], rules: list[str]) -> bool:
    if "Tera" in subtypes:
        return True
    if TERA_WORD_PATTERN.search(name):
        return True
    rules_blob = " ".join(str(r) for r in rules)
    return bool(TERA_RULE_PATTERN.search(rules_blob))


# ---------------------------------------------------------------------------
# Stage 1: Missing Set Discovery & Backfill
# ---------------------------------------------------------------------------
def stage_sets(
    sb: Client,
    http: HttpClient,
    args: argparse.Namespace,
    report_dir: Path,
    ts: str,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]], int]:
    will_write = args.apply and args.allow_metadata_updates
    mode_tag = "APPLY" if will_write else ("REPORT-ONLY" if args.apply else "DRY-RUN (READ-ONLY)")
    logger.info("=== STAGE 3 [%s]: Card Health & Bridge Metadata Audit ===", mode_tag)

    db_sets = fetch_all_rows(
        sb,
        SET_TABLE,
        "set_id, name, series, release_date, total_cards, pseudo_total_cards",
        order_col="set_id",
    )
    db_set_ids = {r["set_id"] for r in db_sets if r.get("set_id")}
    logger.info("Loaded %d existing sets from public.%s.", len(db_set_ids), SET_TABLE)

    upstream_sets = fetch_upstream_sets(http, include_ptcg=not args.disable_ptcg_api)
    logger.info("Discovered %d upstream sets.", len(upstream_sets))

    include_filter = {s.strip() for s in args.sets.split(",") if s.strip()} if args.sets else None
    exclude_filter = {s.strip() for s in args.exclude_sets.split(",") if s.strip()} if args.exclude_sets else set()

    missing_sets: list[dict[str, Any]] = []
    for sid, meta in upstream_sets.items():
        if sid in db_set_ids or sid in exclude_filter:
            continue
        if include_filter and sid not in include_filter:
            continue
        if args.since_date and meta["release_date"] and meta["release_date"] < args.since_date:
            continue
        missing_sets.append(meta)

    missing_sets.sort(key=lambda s: (s.get("release_date") or "9999-99-99", s["set_id"]))
    logger.info("Identified %d missing sets.", len(missing_sets))
    for s in missing_sets:
        logger.info(
            "  + [%s] %s (%s) | released=%s | cards=%s/%s | src=%s",
            s["set_id"],
            s["name"],
            s["series"],
            s["release_date"],
            s["total_cards"],
            s["pseudo_total_cards"],
            s["_source"],
        )

    if missing_sets:
        csv_path = report_dir / f"missing_sets_{ts}.csv"
        sql_path = report_dir / f"backfill_sets_{ts}.sql"
        write_csv(
            csv_path,
            missing_sets,
            ["set_id", "name", "series", "release_date", "total_cards", "pseudo_total_cards", "_source"],
        )
        sql_lines = [
            f"-- Generated {ts} | Missing sets: {len(missing_sets)}",
            "BEGIN;",
            "",
        ]
        for s in missing_sets:
            sql_lines.append(
                f"INSERT INTO public.{SET_TABLE} (set_id, name, series, release_date, total_cards, pseudo_total_cards) "
                f"VALUES ({sql_literal(s['set_id'])}, {sql_literal(s['name'])}, {sql_literal(s['series'])}, "
                f"{sql_literal(s['release_date'])}, {sql_literal(s['total_cards'])}, {sql_literal(s['pseudo_total_cards'])}) "
                f"ON CONFLICT (set_id) DO NOTHING;"
            )
        sql_lines.extend(["", "COMMIT;"])
        sql_path.write_text("\n".join(sql_lines), encoding="utf-8")
        logger.info("Set reports written: %s | %s", csv_path, sql_path)

    written = 0
    if args.apply and missing_sets:
        clean_rows = [{k: v for k, v in s.items() if not k.startswith("_")} for s in missing_sets]
        for i in range(0, len(clean_rows), INSERT_BATCH_SIZE):
            chunk = clean_rows[i : i + INSERT_BATCH_SIZE]
            sb.table(SET_TABLE).upsert(chunk, on_conflict="set_id", ignore_duplicates=True).execute()
            written += len(chunk)
        logger.info("Inserted %d new sets into public.%s (ON CONFLICT DO NOTHING).", written, SET_TABLE)

    return missing_sets, upstream_sets, written


# ---------------------------------------------------------------------------
# Stage 2: Missing Card Discovery, Enrichment & Manual Labelling Queue
# ---------------------------------------------------------------------------
def stage_cards(
    sb: Client,
    http: HttpClient,
    pokedex: PokedexIndex,
    missing_sets: list[dict[str, Any]],
    upstream_sets: dict[str, dict[str, Any]],
    args: argparse.Namespace,
    report_dir: Path,
    ts: str,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, dict[str, Any]]], int]:
    mode_tag = "APPLY" if args.apply else "DRY-RUN (READ-ONLY)"
    logger.info("=== STAGE 2 [%s]: Missing Card Discovery ===", mode_tag)

    existing_rows = fetch_all_rows(sb, CARD_TABLE, "card_id, set_id", order_col="card_id")
    existing_card_ids = {r["card_id"] for r in existing_rows if r.get("card_id")}
    db_counts_by_set: dict[str, int] = {}
    for r in existing_rows:
        sid = r.get("set_id")
        if sid:
            db_counts_by_set[sid] = db_counts_by_set.get(sid, 0) + 1

    include_filter = {s.strip() for s in args.sets.split(",") if s.strip()} if args.sets else None
    exclude_filter = {s.strip() for s in args.exclude_sets.split(",") if s.strip()} if args.exclude_sets else set()

    target_sets: dict[str, dict[str, Any]] = {s["set_id"]: s for s in missing_sets}

    if include_filter:
        for sid in include_filter:
            if sid in upstream_sets and sid not in exclude_filter:
                target_sets.setdefault(sid, upstream_sets[sid])

    if args.check_incomplete_sets:
        for sid, meta in upstream_sets.items():
            if sid in exclude_filter or (include_filter and sid not in include_filter):
                continue
            expected = _safe_int(meta.get("pseudo_total_cards")) or _safe_int(meta.get("total_cards")) or 0
            actual = db_counts_by_set.get(sid, 0)
            if 0 < actual < expected:
                target_sets.setdefault(sid, meta)

    if not target_sets:
        logger.info("No target sets queued for card discovery.")
        return [], {}, 0

    logger.info("Reading upstream card catalogs for %d target set(s)...", len(target_sets))
    set_card_cache: dict[str, dict[str, dict[str, Any]]] = {}
    new_cards_db: list[dict[str, Any]] = []
    labelling_queue: list[dict[str, Any]] = []
    seen_new_ids: set[str] = set()
    now_iso = datetime.now(timezone.utc).isoformat()

    ordered_sids = sorted(target_sets.keys())
    iterable = tqdm(ordered_sids, desc="Fetching upstream cards", unit="set") if HAS_TQDM else ordered_sids

    for sid in iterable:
        meta = target_sets[sid]
        src_host = "ptcg" if meta.get("_source") == "ptcg_v2" else "carddex"
        src_base = PTCG_BASE if src_host == "ptcg" else CARDDEX_BASE
        upstream_cards = fetch_set_cards_compat(http, src_host, src_base, sid, include_prices=True)

        if not upstream_cards and src_host == "carddex" and not args.disable_ptcg_api:
            upstream_cards = fetch_set_cards_compat(http, "ptcg", PTCG_BASE, sid, include_prices=True)
            src_host = "ptcg"

        if not upstream_cards:
            logger.warning("No cards returned for set '%s'.", sid)
            continue

        set_card_cache[sid] = upstream_cards

        # Optional secondary PTCG fetch strictly for accurate Tera subtypes & Pokédex numbers
        ptcg_enrichment: dict[str, dict[str, Any]] = {}
        if src_host == "carddex" and not args.disable_ptcg_api and not http.ptcg_breaker.is_open:
            ptcg_enrichment = fetch_set_cards_compat(http, "ptcg", PTCG_BASE, sid, include_prices=False)

        set_new_count = 0
        for cid, raw in upstream_cards.items():
            if cid in existing_card_ids or cid in seen_new_ids:
                continue
            seen_new_ids.add(cid)

            ptcg_raw = ptcg_enrichment.get(cid) or {}
            name = (raw.get("name") or "").strip()
            supertype = normalize_supertype(raw.get("supertype") or ptcg_raw.get("supertype"))
            subtypes = normalize_subtypes(
                list(
                    dict.fromkeys(
                        [
                            *normalize_subtypes(raw.get("subtypes")),
                            *normalize_subtypes(ptcg_raw.get("subtypes")),
                        ]
                    )
                )
            )
            types = ptcg_raw.get("types") or raw.get("types") or []
            rules = list(raw.get("rules") or []) + list(ptcg_raw.get("rules") or [])
            rarity = (raw.get("rarity") or ptcg_raw.get("rarity") or "").strip() or None
            illustrator = (raw.get("artist") or ptcg_raw.get("artist") or "").strip() or None
            hp = str(raw["hp"]) if raw.get("hp") is not None else None
            retreat_cost = _safe_int(raw.get("convertedRetreatCost"))

            imgs = raw.get("images") or {}
            ptcg_imgs = ptcg_raw.get("images") or {}
            image_url = (
                imgs.get("large")
                or ptcg_imgs.get("large")
                or imgs.get("small")
                or ptcg_imgs.get("small")
                or None
            )

            api_dex = ptcg_raw.get("nationalPokedexNumbers") or raw.get("nationalPokedexNumbers") or []
            dex_num, dex_row, dex_source = pokedex.resolve(name, supertype, api_dex)

            is_trainer = supertype == "Trainer"
            is_tera = detect_is_tera(name, subtypes, rules)
            if is_tera and "Tera" not in subtypes:
                subtypes.append("Tera")
            is_shiny = detect_is_shiny(name, rarity or "", subtypes)

            # Initialize manual cameo/ML columns strictly to safe defaults on NEW inserts only
            record = {
                "card_id": cid,
                "name": name,
                "illustrator": illustrator,
                "supertype": supertype,
                "subtypes": subtypes,
                "types": types,
                "hp": hp,
                "retreat_cost": retreat_cost,
                "rarity": rarity,
                "set_id": sid,
                "pokedex_number": dex_num,
                "is_trainer": is_trainer,
                "is_shiny": is_shiny,
                "is_tera": is_tera,
                "is_primary_mythical": bool(dex_row.get("is_mythical")) if dex_row else False,
                "is_primary_legendary": bool(dex_row.get("is_legendary")) if dex_row else False,
                "is_primary_sublegendary": bool(dex_row.get("is_sublegendary")) if dex_row else False,
                "cameo_frequency": 0,
                "cameo_pokemon": [],
                "human_cameo": False,
                "human_cameo_entities": [],
                "mythical_cameo_count": 0,
                "legendary_cameo_count": 0,
                "sublegendary_cameo_count": 0,
                "clip_text_alignment_score": None,
                "rotation_angle": 0,
                "image_url": image_url,
                "market_price": None,
                "cardmarket_price": None,
                "usd_price_source": "unpriced",
                "eur_price_source": "unpriced",
                "updated_at": now_iso,
            }
            new_cards_db.append(record)
            set_new_count += 1

            notes: list[str] = []
            if supertype == "Pokemon" and dex_num is None:
                notes.append("NEEDS_POKEDEX_NUMBER")
            elif dex_source in ("name_exact", "name_regex"):
                notes.append(f"DEX_VIA_{dex_source.upper()}")
            if " & " in name or len(api_dex) > 1:
                notes.append("MULTI_SUBJECT_CHECK_CAMEOS")
            if is_tera and not ptcg_raw:
                notes.append("VERIFY_TERA_TYPE")
            if not image_url or BAD_IMAGE_PATTERNS.search(image_url):
                notes.append("NEEDS_IMAGE_FIX")

            labelling_queue.append(
                {
                    "card_id": cid,
                    "set_id": sid,
                    "set_name": meta["name"],
                    "name": name,
                    "supertype": supertype,
                    "subtypes": subtypes,
                    "types": types,
                    "pokedex_number": dex_num,
                    "illustrator": illustrator,
                    "rarity": rarity,
                    "image_url": image_url,
                    "is_trainer": is_trainer,
                    "is_tera": is_tera,
                    "is_shiny": is_shiny,
                    "cameo_pokemon": [],
                    "human_cameo": False,
                    "human_cameo_entities": [],
                    "notes": "; ".join(notes),
                }
            )

        logger.info("  ↳ Set %s (%s): %d new cards found.", sid, meta["name"], set_new_count)

    logger.info("Total new cards queued across %d sets: %d", len(set_card_cache), len(new_cards_db))

    if new_cards_db:
        queue_csv = report_dir / f"manual_labelling_queue_{ts}.csv"
        sql_path = report_dir / f"backfill_cards_{ts}.sql"
        write_csv(queue_csv, labelling_queue)

        cols = list(new_cards_db[0].keys())
        sql_lines = [
            f"-- Generated {ts} | New cards: {len(new_cards_db)}",
            "-- Uses ON CONFLICT (card_id) DO NOTHING to protect manual cameo/trainer labels.",
            "BEGIN;",
            "",
        ]
        for r in new_cards_db:
            vals = []
            for c in cols:
                v = r[c]
                if c in ("subtypes", "types"):
                    vals.append(sql_text_array(v))
                elif c in ("cameo_pokemon", "human_cameo_entities"):
                    vals.append(sql_jsonb(v))
                else:
                    vals.append(sql_literal(v))
            sql_lines.append(
                f"INSERT INTO public.{CARD_TABLE} ({', '.join(cols)}) "
                f"VALUES ({', '.join(vals)}) ON CONFLICT (card_id) DO NOTHING;"
            )
        sql_lines.extend(["", "COMMIT;"])
        sql_path.write_text("\n".join(sql_lines), encoding="utf-8")
        logger.info(
            "Card reports written:\n  - Labelling queue: %s\n  - SQL backfill:    %s",
            queue_csv,
            sql_path,
        )

    written = 0
    if args.apply and new_cards_db:
        # Guard FK integrity if user ran --stages cards --apply without --stages sets
        db_sets_now = fetch_all_rows(sb, SET_TABLE, "set_id", order_col="set_id")
        valid_set_ids = {r["set_id"] for r in db_sets_now if r.get("set_id")}
        missing_fk_sets = sorted({r["set_id"] for r in new_cards_db if r["set_id"] not in valid_set_ids})
        if missing_fk_sets:
            logger.warning(
                "Skipping card inserts for set(s) absent from public.%s (run --stages sets,cards --apply): %s",
                SET_TABLE,
                ", ".join(missing_fk_sets),
            )
        insertable = [r for r in new_cards_db if r["set_id"] in valid_set_ids]

        for i in range(0, len(insertable), INSERT_BATCH_SIZE):
            chunk = insertable[i : i + INSERT_BATCH_SIZE]
            sb.table(CARD_TABLE).upsert(chunk, on_conflict="card_id", ignore_duplicates=True).execute()
            written += len(chunk)
        logger.info("Inserted %d new cards into public.%s (existing rows untouched).", written, CARD_TABLE)

    return new_cards_db, set_card_cache, written


# ---------------------------------------------------------------------------
# Stage 3: Image Health, Missing Tera & Missing Pokédex Audit
# ---------------------------------------------------------------------------
def stage_audit(
    sb: Client,
    http: HttpClient,
    pokedex: PokedexIndex,
    args: argparse.Namespace,
    report_dir: Path,
    ts: str,
) -> int:
    mode_tag = "APPLY" if args.apply else "DRY-RUN (READ-ONLY)"
    logger.info("=== STAGE 3 [%s]: Card Health & Bridge Metadata Audit ===", mode_tag)

    cards = fetch_all_rows(
        sb,
        CARD_TABLE,
        "card_id, name, set_id, supertype, subtypes, types, pokedex_number, image_url, is_tera",
        order_col="card_id",
    )
    include_filter = {s.strip() for s in args.sets.split(",") if s.strip()} if args.sets else None
    exclude_filter = {s.strip() for s in args.exclude_sets.split(",") if s.strip()} if args.exclude_sets else set()
    if include_filter or exclude_filter:
        cards = [
            c
            for c in cards
            if (not include_filter or c.get("set_id") in include_filter)
            and c.get("set_id") not in exclude_filter
        ]

    logger.info("Inspecting %d card rows (verify_http=%s)...", len(cards), args.verify_http)
    flagged: list[dict[str, Any]] = []

    for card in cards:
        cid = card.get("card_id") or ""
        name = card.get("name") or ""
        supertype = normalize_supertype(card.get("supertype"))
        subtypes = normalize_subtypes(card.get("subtypes"))
        img = card.get("image_url")
        img_bad, img_reason = check_image_health(http, img, verify_http=args.verify_http)

        missing_tera = (
            bool(card.get("is_tera"))
            or bool(TERA_WORD_PATTERN.search(name))
            or any("tera" in s.lower() for s in subtypes)
        ) and ("Tera" not in subtypes)
        missing_dex = supertype == "Pokemon" and _safe_int(card.get("pokedex_number")) is None

        issues = [
            f"IMAGE({img_reason})" if img_bad else "",
            "MISSING_TERA_SUBTYPE" if missing_tera else "",
            "MISSING_POKEDEX_NUMBER" if missing_dex else "",
        ]
        issue_str = "+".join(filter(None, issues))
        if issue_str:
            flagged.append(
                {
                    "card_id": cid,
                    "card_name": name,
                    "set_id": card.get("set_id") or "",
                    "supertype": supertype,
                    "issue_type": issue_str,
                    "current_image_url": img or "",
                    "current_types": card.get("types") or [],
                    "current_subtypes": subtypes,
                    "current_pokedex_number": card.get("pokedex_number"),
                    "bridge_source": "",
                    "proposed_image_url": "",
                    "proposed_subtypes": [],
                    "proposed_types": [],
                    "proposed_pokedex_number": None,
                }
            )

    logger.info("Flagged %d cards for bridge lookup.", len(flagged))
    if flagged:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            fmap = {pool.submit(fetch_single_card_bridge, http, item["card_id"]): item for item in flagged}
            done = 0
            for fut in as_completed(fmap):
                item = fmap[fut]
                bridge = fut.result()
                done += 1
                item["bridge_source"] = bridge["source"]
                item["proposed_image_url"] = bridge["front_image_url"] or ""

                merged_subtypes = normalize_subtypes([*item["current_subtypes"], *bridge["subtypes"]])
                if (
                    "MISSING_TERA_SUBTYPE" in item["issue_type"]
                    or detect_is_tera(item["card_name"], merged_subtypes, bridge["rules"])
                ) and "Tera" not in merged_subtypes:
                    merged_subtypes.append("Tera")
                item["proposed_subtypes"] = merged_subtypes
                item["proposed_types"] = bridge["types"] or item["current_types"]

                if "MISSING_POKEDEX_NUMBER" in item["issue_type"]:
                    dex_num, _, _ = pokedex.resolve(item["card_name"], item["supertype"], bridge["dex_numbers"])
                    item["proposed_pokedex_number"] = dex_num

                if done % 25 == 0 or done == len(flagged):
                    logger.info("  Audit bridge resolved %d/%d", done, len(flagged))

    json_path = report_dir / f"card_intervention_audit_{ts}.json"
    csv_path = report_dir / f"card_intervention_audit_{ts}.csv"
    report_dir.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(flagged, indent=2, ensure_ascii=False), encoding="utf-8")
    if flagged:
        write_csv(csv_path, flagged)
    logger.info("Audit reports written: %s | %s", csv_path, json_path)

    updated = 0
    if args.apply and not args.allow_metadata_updates:
        logger.info(
            "Report-only guard active: no existing rows in public.%s modified "
            "(%d flagged; pass --allow-metadata-updates to apply).",
            CARD_TABLE,
            len(flagged),
        )
    elif will_write and flagged:
        for item in flagged:
            payload: dict[str, Any] = {}
            if "IMAGE(" in item["issue_type"] and item["proposed_image_url"]:
                payload["image_url"] = item["proposed_image_url"]
            if "MISSING_TERA_SUBTYPE" in item["issue_type"] and item["proposed_subtypes"]:
                payload["subtypes"] = item["proposed_subtypes"]
                payload["is_tera"] = True
            if "MISSING_POKEDEX_NUMBER" in item["issue_type"]:
                dex_num = _safe_int(item["proposed_pokedex_number"])
                if dex_num is not None and dex_num in pokedex.by_num:
                    dex_row = pokedex.by_num[dex_num]
                    payload["pokedex_number"] = dex_num
                    payload["is_primary_mythical"] = bool(dex_row.get("is_mythical"))
                    payload["is_primary_legendary"] = bool(dex_row.get("is_legendary"))
                    payload["is_primary_sublegendary"] = bool(dex_row.get("is_sublegendary"))
            if not payload:
                continue
            sb.table(CARD_TABLE).update(payload).eq("card_id", item["card_id"]).execute()
            updated += 1
        logger.info("Applied narrow metadata/image patches to %d rows in public.%s.", updated, CARD_TABLE)

    return updated


# ---------------------------------------------------------------------------
# Stage 4: Tera Pokémon Type & Subtype Backfill
# ---------------------------------------------------------------------------
def stage_tera(
    sb: Client,
    http: HttpClient,
    args: argparse.Namespace,
    report_dir: Path,
    ts: str,
) -> int:
    will_write = args.apply and args.allow_metadata_updates
    mode_tag = "APPLY" if will_write else ("REPORT-ONLY" if args.apply else "DRY-RUN (READ-ONLY)")
    logger.info("=== STAGE 4 [%s]: Tera Pokémon Type & Subtype Backfill ===", mode_tag)

    if args.disable_ptcg_api or http.ptcg_breaker.is_open:
        logger.warning("Skipping PTCG Tera backfill (PTCG API disabled or circuit-broken).")
        return 0

    include_filter = {s.strip() for s in args.sets.split(",") if s.strip()} if args.sets else None
    exclude_filter = {s.strip() for s in args.exclude_sets.split(",") if s.strip()} if args.exclude_sets else set()

    api_cards = fetch_all_ptcg_tera_cards(http)
    pokemon_tera = [
        c
        for c in api_cards
        if normalize_supertype(c.get("supertype")) == "Pokemon"
        and (not include_filter or ((c.get("set") or {}).get("id") in include_filter))
        and ((c.get("set") or {}).get("id") not in exclude_filter)
    ]
    if not pokemon_tera:
        logger.info("No matching Tera cards returned from PTCG API.")
        return 0

    api_ids = [c["id"] for c in pokemon_tera if c.get("id")]
    db_map: dict[str, dict[str, Any]] = {}
    for i in range(0, len(api_ids), INSERT_BATCH_SIZE):
        chunk = api_ids[i : i + INSERT_BATCH_SIZE]
        res = (
            sb.table(CARD_TABLE)
            .select("card_id, name, supertype, subtypes, types, is_tera")
            .in_("card_id", chunk)
            .execute()
        )
        for row in res.data or []:
            db_map[row["card_id"]] = row

    audit_rows: list[dict[str, Any]] = []
    updates: list[dict[str, Any]] = []

    for card in pokemon_tera:
        cid = card["id"]
        api_name = card.get("name", "")
        set_name = (card.get("set") or {}).get("name", "")
        api_types = card.get("types") or []
        api_subtypes = normalize_subtypes(card.get("subtypes"))

        db_row = db_map.get(cid)
        if not db_row:
            audit_rows.append(
                {
                    "card_id": cid,
                    "card_name": api_name,
                    "set_name": set_name,
                    "status": "NOT_IN_DB",
                    "db_is_tera": "",
                    "db_types": [],
                    "new_types": api_types,
                    "db_subtypes": [],
                    "new_subtypes": api_subtypes,
                }
            )
            continue

        db_types = db_row.get("types") or []
        db_subtypes = normalize_subtypes(db_row.get("subtypes"))
        db_is_tera = bool(db_row.get("is_tera"))
        merged_subtypes = list(dict.fromkeys([*db_subtypes, *api_subtypes, "Tera"]))
        resolved_types = api_types if api_types else db_types

        needs_update = (
            not db_is_tera
            or set(merged_subtypes) != set(db_subtypes)
            or resolved_types != db_types
        )
        row_record = {
            "card_id": cid,
            "card_name": db_row.get("name") or api_name,
            "set_name": set_name,
            "status": "NEEDS_UPDATE" if needs_update else "ALREADY_SYNCED",
            "db_is_tera": db_is_tera,
            "db_types": db_types,
            "new_types": resolved_types,
            "db_subtypes": db_subtypes,
            "new_subtypes": merged_subtypes,
        }
        audit_rows.append(row_record)
        if needs_update:
            updates.append(row_record)

    csv_path = report_dir / f"tera_backfill_audit_{ts}.csv"
    sql_path = report_dir / f"backfill_tera_cards_{ts}.sql"
    write_csv(csv_path, audit_rows)

    sql_lines = [
        f"-- Generated {ts} | Tera updates: {len(updates)}",
        "BEGIN;",
        "",
    ]
    for item in updates:
        sql_lines.append(
            f"UPDATE public.{CARD_TABLE} SET is_tera = TRUE, "
            f"types = {sql_text_array(item['new_types'])}, "
            f"subtypes = {sql_text_array(item['new_subtypes'])} "
            f"WHERE card_id = {sql_literal(item['card_id'])} AND supertype = 'Pokemon';"
        )
    sql_lines.extend(["", "COMMIT;"])
    sql_path.write_text("\n".join(sql_lines), encoding="utf-8")
    logger.info("Tera audit: %d updates needed | Reports: %s | %s", len(updates), csv_path, sql_path)

    applied = 0
    if args.apply and not args.allow_metadata_updates:
        logger.info(
            "Report-only guard active: no existing rows in public.%s modified "
            "(%d Tera update(s) found; pass --allow-metadata-updates to apply).",
            CARD_TABLE,
            len(updates),
        )
    elif will_write and updates:
        for item in updates:
            (
                sb.table(CARD_TABLE)
                .update(
                    {
                        "is_tera": True,
                        "types": item["new_types"],
                        "subtypes": item["new_subtypes"],
                    }
                )
                .eq("card_id", item["card_id"])
                .eq("supertype", "Pokemon")
                .execute()
            )
            applied += 1
        logger.info("Applied %d Tera updates.", applied)

    return applied


# ---------------------------------------------------------------------------
# Stage 5: Dual-Market Price Audit & Sync (via bulk_update_market_prices RPC)
# ---------------------------------------------------------------------------
def stage_prices(
    sb: Client,
    http: HttpClient,
    set_card_cache: dict[str, dict[str, dict[str, Any]]],
    args: argparse.Namespace,
    report_dir: Path,
    ts: str,
) -> int:
    mode_tag = "APPLY" if args.apply else "DRY-RUN (READ-ONLY)"
    logger.info("=== STAGE 5 [%s]: Dual-Market Price Audit & Sync ===", mode_tag)

    rows = fetch_all_rows(
        sb,
        CARD_TABLE,
        "card_id, set_id, supertype, rarity, market_price, cardmarket_price, updated_at",
        order_col="card_id",
    )
    rows = [r for r in rows if r.get("set_id")]

    include_filter = {s.strip() for s in args.sets.split(",") if s.strip()} if args.sets else None
    exclude_filter = {s.strip() for s in args.exclude_sets.split(",") if s.strip()} if args.exclude_sets else set()

    stale_cutoff = datetime.now(timezone.utc) - timedelta(hours=args.stale_hours)
    card_index: dict[str, dict[str, Any]] = {}
    missing_counts: dict[str, int] = {}
    stale_counts: dict[str, int] = {}

    for row in rows:
        cid, sid = row.get("card_id"), row.get("set_id")
        if not cid or not sid or sid in exclude_filter:
            continue
        if include_filter and sid not in include_filter:
            continue

        card_index[cid] = row
        missing_counts.setdefault(sid, 0)
        stale_counts.setdefault(sid, 0)

        missing_usd = not is_pos_price(row.get("market_price"))
        missing_eur = not is_pos_price(row.get("cardmarket_price"))
        if missing_usd or missing_eur:
            missing_counts[sid] += 1
            continue

        if not args.only_missing:
            updated_raw = row.get("updated_at")
            try:
                updated_dt = datetime.fromisoformat(str(updated_raw).replace("Z", "+00:00"))
                if updated_dt < stale_cutoff:
                    stale_counts[sid] += 1
            except (TypeError, ValueError):
                stale_counts[sid] += 1

    eligible_sets = [
        sid
        for sid in missing_counts
        if missing_counts[sid] > 0 or (not args.only_missing and stale_counts[sid] > 0)
    ]
    ordered_sets = sorted(eligible_sets, key=lambda sid: (-missing_counts[sid], -stale_counts[sid], sid))

    total_missing = sum(missing_counts.values())
    total_stale = sum(stale_counts.values())
    logger.info(
        "Price Audit: %d cards missing USD/EUR | %d stale (>%dh) across %d queued sets.",
        total_missing,
        total_stale,
        args.stale_hours,
        len(ordered_sets),
    )

    if not ordered_sets:
        return 0

    usd_to_eur = get_usd_to_eur_rate(http)
    eur_to_usd = round(1.0 / usd_to_eur, 4) if usd_to_eur > 0 else 1.09
    logger.info("FX locked: 1 USD = %.4f EUR | 1 EUR = %.4f USD", usd_to_eur, eur_to_usd)

    audit_rows: list[dict[str, Any]] = []
    stats = {"wins": 0, "deltas": 0, "unchanged": 0, "no_data": 0, "written": 0}
    now_iso = datetime.now(timezone.utc).isoformat()

    pbar = tqdm(ordered_sets, desc="Price Sync", unit="set") if HAS_TQDM else ordered_sets
    for sid in pbar:
        fetched = set_card_cache.get(sid)
        if not fetched:
            fetched = fetch_set_cards_compat(http, "carddex", CARDDEX_BASE, sid, include_prices=True)
            if not fetched and not args.disable_ptcg_api:
                fetched = fetch_set_cards_compat(http, "ptcg", PTCG_BASE, sid, include_prices=True)
        if not fetched:
            continue

        set_payload: list[dict[str, Any]] = []
        for cid, existing in card_index.items():
            if existing.get("set_id") != sid:
                continue

            base_id = normalize_base_card_id(cid)
            up = fetched.get(cid) or fetched.get(base_id)
            if not up:
                continue

            new_usd = extract_tcgplayer_usd(up)
            new_eur = extract_cardmarket_eur(up)
            usd_src = "tcgplayer" if up.get("id") == cid else "base_variant_fallback"
            eur_src = "cardmarket" if up.get("id") == cid else "base_variant_fallback"

            if new_usd is None and new_eur is None and base_id != cid and base_id in fetched:
                base_card = fetched[base_id]
                new_usd = extract_tcgplayer_usd(base_card)
                new_eur = extract_cardmarket_eur(base_card)
                if new_usd is not None:
                    usd_src = "base_variant_fallback"
                if new_eur is not None:
                    eur_src = "base_variant_fallback"

            if new_usd is not None and new_eur is None:
                new_eur, eur_src = round(new_usd * usd_to_eur, 2), "fx_from_usd"
            elif new_eur is not None and new_usd is None:
                new_usd, usd_src = round(new_eur * eur_to_usd, 2), "fx_from_eur"

            if new_usd is None and new_eur is None and is_non_rare_energy(up, existing):
                new_usd, usd_src = 0.25, "energy_floor"
                new_eur, eur_src = 0.23, "energy_floor"

            if new_usd is None and new_eur is None:
                stats["no_data"] += 1
                continue

            old_usd, old_eur = existing.get("market_price"), existing.get("cardmarket_price")
            miss_usd, miss_eur = not is_pos_price(old_usd), not is_pos_price(old_eur)

            item: dict[str, Any] = {"card_id": cid, "updated_at": now_iso}
            action = ""

            if new_usd is not None:
                if miss_usd:
                    item["market_price"], item["usd_price_source"] = new_usd, usd_src
                    action = "easy_win"
                elif not args.only_missing and prices_differ(old_usd, new_usd):
                    item["market_price"], item["usd_price_source"] = new_usd, usd_src
                    action = action or "delta"

            if new_eur is not None:
                if miss_eur:
                    item["cardmarket_price"], item["eur_price_source"] = new_eur, eur_src
                    action = "easy_win"
                elif not args.only_missing and prices_differ(old_eur, new_eur):
                    item["cardmarket_price"], item["eur_price_source"] = new_eur, eur_src
                    action = action or "delta"

            if "market_price" in item or "cardmarket_price" in item:
                set_payload.append(item)
                stats["wins" if action == "easy_win" else "deltas"] += 1
                audit_rows.append(
                    {
                        "card_id": cid,
                        "set_id": sid,
                        "action": action,
                        "old_usd": old_usd,
                        "new_usd": item.get("market_price", old_usd),
                        "usd_source": item.get("usd_price_source", ""),
                        "old_eur": old_eur,
                        "new_eur": item.get("cardmarket_price", old_eur),
                        "eur_source": item.get("eur_price_source", ""),
                    }
                )
            else:
                stats["unchanged"] += 1

        if args.apply and set_payload:
            for i in range(0, len(set_payload), RPC_BATCH_SIZE):
                chunk = set_payload[i : i + RPC_BATCH_SIZE]
                res = sb.rpc(
                    "bulk_update_market_prices",
                    {"payload": chunk, "overwrite_existing": not args.only_missing},
                ).execute()
                stats["written"] += res.data if isinstance(res.data, int) else len(chunk)

    if audit_rows:
        price_csv = report_dir / f"price_sync_audit_{ts}.csv"
        write_csv(price_csv, audit_rows)
        logger.info("Price diff report written: %s", price_csv)

    logger.info(
        "Price Sync Summary | Easy Wins: %d | Deltas: %d | Unchanged: %d | No Upstream: %d | DB Written: %d",
        stats["wins"],
        stats["deltas"],
        stats["unchanged"],
        stats["no_data"],
        stats["written"],
    )
    return stats["written"]


# ---------------------------------------------------------------------------
# Stage 6: Gold Mart Refresh
# ---------------------------------------------------------------------------
def stage_marts(sb: Client, args: argparse.Namespace, total_mutations: int) -> None:
    mode_tag = "APPLY" if args.apply else "DRY-RUN (READ-ONLY)"
    logger.info("=== STAGE 6 [%s]: Supabase Gold Mart Refresh ===", mode_tag)
    if args.skip_marts:
        logger.info("Skipped (--skip-marts).")
        return
    if not args.apply:
        logger.info("Dry-run mode: skipping refresh_all_marts().")
        return
    if total_mutations == 0 and not args.force_marts:
        logger.info("Zero database mutations in this run; skipping refresh_all_marts().")
        return

    res = sb.rpc("refresh_all_marts", {}).execute()
    logger.info("Gold Marts refreshed! Telemetry: %s", res.data)


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Unified TCG Holoverse ETL Pipeline "
            "(sets -> cards -> audit -> tera -> prices -> marts). Dry-run by default."
        )
    )
    p.add_argument(
        "--stages",
        default=",".join(DEFAULT_STAGES),
        help=(
            f"Comma-separated stages to run (default: {','.join(DEFAULT_STAGES)}; "
            f"all available: {','.join(ALL_STAGES)})."
        ),
    )
    p.add_argument("--apply", action="store_true", help="Write changes to Supabase (omit for safe dry-run).")
    p.add_argument(
        "--allow-metadata-updates",
        action="store_true",
        help="Allow audit/tera stages to UPDATE existing non-price columns in cards_card_details.",
    )
    p.add_argument("--sets", default="", help="Comma-separated set IDs to restrict processing to (e.g., sv8pt5,sv9).")
    p.add_argument("--exclude-sets", default="", help="Comma-separated set IDs to ignore.")
    p.add_argument("--since-date", default="", help="Ignore missing sets released before YYYY-MM-DD.")
    p.add_argument(
        "--check-incomplete-sets",
        action="store_true",
        help="Also scan existing sets where DB count < upstream total.",
    )
    p.add_argument("--verify-http", action="store_true", help="Run HTTP HEAD checks on every image_url during audit.")
    p.add_argument("--workers", type=int, default=6, help="Concurrent bridge lookup workers for audit (default: 6).")
    p.add_argument("--carddex-rpm", type=int, default=0, help="Override CardDex RPM cap (auto: 90 w/ key, 25 anon).")
    p.add_argument("--ptcg-rpm", type=int, default=45, help="Max requests/min to pokemontcg.io (default: 45).")
    p.add_argument(
        "--disable-ptcg-api",
        action="store_true",
        help="Skip api.pokemontcg.io (faster if slow/down; required post-2027-03-01).",
    )
    p.add_argument("--only-missing", action="store_true", help="Price sync: backfill NULL/0 prices only.")
    p.add_argument(
        "--stale-hours",
        type=int,
        default=24,
        help="Price sync: minimum age before delta checks (default: 24).",
    )
    p.add_argument("--skip-marts", action="store_true", help="Skip refresh_all_marts() even if rows changed.")
    p.add_argument("--force-marts", action="store_true", help="Force refresh_all_marts() even with zero mutations.")
    p.add_argument("--report-dir", default="reports", help="Output directory for CSV/JSON/SQL reports.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    stages = [s.strip().lower() for s in args.stages.split(",") if s.strip()]
    invalid = [s for s in stages if s not in ALL_STAGES]
    if invalid:
        logger.error("Unknown stage(s): %s. Valid: %s", ", ".join(invalid), ", ".join(ALL_STAGES))
        sys.exit(2)

    sb, carddex_key, ptcg_key = load_env_and_clients()
    cd_rpm = args.carddex_rpm or (90 if carddex_key else 25)
    limiter = HostRateLimiter({"carddex": cd_rpm, "ptcg": args.ptcg_rpm, "tcgdex": 90, "frankfurter": 10})
    breaker = CircuitBreaker("api.pokemontcg.io", max_failures=3, disabled=args.disable_ptcg_api)
    http = HttpClient(carddex_key, ptcg_key, limiter, breaker)

    report_dir = Path(args.report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")

    logger.info(
        "Starting pipeline | mode=%s | meta_updates=%s | stages=%s | carddex_key=%s (%d rpm) | ptcg_api=%s",
        "APPLY" if args.apply else "DRY-RUN (READ-ONLY)",
        "ALLOWED" if args.allow_metadata_updates else "BLOCKED",
        stages,
        "yes" if carddex_key else "anon",
        cd_rpm,
        "disabled" if args.disable_ptcg_api else "enabled",
    )

    pokedex_rows = (
        fetch_canonical_pokedex(sb)
        if any(s in stages for s in ("cards", "audit"))
        else []
    )
    pokedex = PokedexIndex(pokedex_rows)

    missing_sets: list[dict[str, Any]] = []
    upstream_sets: dict[str, dict[str, Any]] = {}
    set_card_cache: dict[str, dict[str, dict[str, Any]]] = {}
    total_mutations = 0

    def _run() -> None:
        nonlocal missing_sets, upstream_sets, set_card_cache, total_mutations

        if "sets" in stages:
            missing_sets, upstream_sets, w = stage_sets(sb, http, args, report_dir, ts)
            total_mutations += w
        elif "cards" in stages:
            upstream_sets = fetch_upstream_sets(http, include_ptcg=not args.disable_ptcg_api)

        if "cards" in stages:
            _, set_card_cache, w = stage_cards(
                sb, http, pokedex, missing_sets, upstream_sets, args, report_dir, ts
            )
            total_mutations += w

        if "audit" in stages:
            total_mutations += stage_audit(sb, http, pokedex, args, report_dir, ts)

        if "tera" in stages:
            total_mutations += stage_tera(sb, http, args, report_dir, ts)

        if "prices" in stages:
            total_mutations += stage_prices(sb, http, set_card_cache, args, report_dir, ts)

        if "marts" in stages:
            stage_marts(sb, args, total_mutations)

    if HAS_TQDM:
        with logging_redirect_tqdm():
            _run()
    else:
        _run()

    logger.info(
        "Pipeline complete | mode=%s | total_mutations=%d",
        "APPLY" if args.apply else "DRY-RUN (READ-ONLY)",
        total_mutations,
    )


if __name__ == "__main__":
    main()