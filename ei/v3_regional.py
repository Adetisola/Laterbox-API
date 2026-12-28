"""Regional origin, original language vs dubs/subtitles, and cinema industry intelligence for EI 3.0.

Keeps strict semantic boundaries:
- Original production language (`originalLanguageCode`, `originalLanguageName`) is NEVER inferred from
  dubbed audio tracks (`audioLanguages`), subtitle tracks (`subtitleLanguages`), or UI/search language.
- Supports multi-country co-productions (`productionCountries`) and confidence-aware multi-cluster
  cinema industry tagging (`cinemaIndustryClusters`).
"""

from __future__ import annotations

import functools
import re
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from ei.v3_models import UserUnderstandingProfileV3

_LANGUAGE_ALIASES: Dict[str, Tuple[str, str]] = {
    "en": ("en", "English"),
    "eng": ("en", "English"),
    "english": ("en", "English"),
    "ko": ("ko", "Korean"),
    "kor": ("ko", "Korean"),
    "korean": ("ko", "Korean"),
    "한국어": ("ko", "Korean"),
    "yo": ("yo", "Yoruba"),
    "yor": ("yo", "Yoruba"),
    "yoruba": ("yo", "Yoruba"),
    "yorùbá": ("yo", "Yoruba"),
    "ig": ("ig", "Igbo"),
    "ibo": ("ig", "Igbo"),
    "igbo": ("ig", "Igbo"),
    "ha": ("ha", "Hausa"),
    "hau": ("ha", "Hausa"),
    "hausa": ("ha", "Hausa"),
    "pcm": ("pcm", "Nigerian Pidgin"),
    "pidgin": ("pcm", "Nigerian Pidgin"),
    "hi": ("hi", "Hindi"),
    "hin": ("hi", "Hindi"),
    "hindi": ("hi", "Hindi"),
    "ta": ("ta", "Tamil"),
    "tam": ("ta", "Tamil"),
    "tamil": ("ta", "Tamil"),
    "te": ("te", "Telugu"),
    "tel": ("te", "Telugu"),
    "telugu": ("te", "Telugu"),
    "ml": ("ml", "Malayalam"),
    "mal": ("ml", "Malayalam"),
    "malayalam": ("ml", "Malayalam"),
    "kn": ("kn", "Kannada"),
    "kan": ("kn", "Kannada"),
    "kannada": ("kn", "Kannada"),
    "bn": ("bn", "Bengali"),
    "ben": ("bn", "Bengali"),
    "bengali": ("bn", "Bengali"),
    "mr": ("mr", "Marathi"),
    "mar": ("mr", "Marathi"),
    "marathi": ("mr", "Marathi"),
    "pa": ("pa", "Punjabi"),
    "pan": ("pa", "Punjabi"),
    "punjabi": ("pa", "Punjabi"),
    "ja": ("ja", "Japanese"),
    "jpn": ("ja", "Japanese"),
    "japanese": ("ja", "Japanese"),
    "日本語": ("ja", "Japanese"),
    "zh": ("zh", "Chinese"),
    "zho": ("zh", "Chinese"),
    "chi": ("zh", "Chinese"),
    "chinese": ("zh", "Chinese"),
    "mandarin": ("zh", "Chinese"),
    "cmn": ("zh", "Chinese"),
    "cantonese": ("yue", "Cantonese"),
    "yue": ("yue", "Cantonese"),
    "tr": ("tr", "Turkish"),
    "tur": ("tr", "Turkish"),
    "turkish": ("tr", "Turkish"),
    "es": ("es", "Spanish"),
    "spa": ("es", "Spanish"),
    "spanish": ("es", "Spanish"),
    "fr": ("fr", "French"),
    "fra": ("fr", "French"),
    "fre": ("fr", "French"),
    "french": ("fr", "French"),
    "de": ("de", "German"),
    "deu": ("de", "German"),
    "ger": ("de", "German"),
    "german": ("de", "German"),
    "it": ("it", "Italian"),
    "ita": ("it", "Italian"),
    "italian": ("it", "Italian"),
    "pt": ("pt", "Portuguese"),
    "por": ("pt", "Portuguese"),
    "portuguese": ("pt", "Portuguese"),
    "ru": ("ru", "Russian"),
    "rus": ("ru", "Russian"),
    "russian": ("ru", "Russian"),
    "ar": ("ar", "Arabic"),
    "ara": ("ar", "Arabic"),
    "arabic": ("ar", "Arabic"),
    "th": ("th", "Thai"),
    "tha": ("th", "Thai"),
    "thai": ("th", "Thai"),
    "id": ("id", "Indonesian"),
    "ind": ("id", "Indonesian"),
    "indonesian": ("id", "Indonesian"),
    "tl": ("tl", "Tagalog"),
    "fil": ("tl", "Tagalog"),
    "tagalog": ("tl", "Tagalog"),
    "filipino": ("tl", "Tagalog"),
    "sv": ("sv", "Swedish"),
    "swe": ("sv", "Swedish"),
    "swedish": ("sv", "Swedish"),
    "da": ("da", "Danish"),
    "dan": ("da", "Danish"),
    "danish": ("da", "Danish"),
    "no": ("no", "Norwegian"),
    "nor": ("no", "Norwegian"),
    "norwegian": ("no", "Norwegian"),
    "pl": ("pl", "Polish"),
    "pol": ("pl", "Polish"),
    "polish": ("pl", "Polish"),
    "nl": ("nl", "Dutch"),
    "nld": ("nl", "Dutch"),
    "dutch": ("nl", "Dutch"),
    "fa": ("fa", "Persian"),
    "fas": ("fa", "Persian"),
    "persian": ("fa", "Persian"),
}

_COUNTRY_ALIASES: Dict[str, str] = {
    "us": "US",
    "usa": "US",
    "united states": "US",
    "united states of america": "US",
    "america": "US",
    "u.s.": "US",
    "u.s.a.": "US",
    "kr": "KR",
    "kor": "KR",
    "korea": "KR",
    "south korea": "KR",
    "republic of korea": "KR",
    "ng": "NG",
    "nga": "NG",
    "nigeria": "NG",
    "in": "IN",
    "ind": "IN",
    "india": "IN",
    "jp": "JP",
    "jpn": "JP",
    "japan": "JP",
    "cn": "CN",
    "chn": "CN",
    "china": "CN",
    "people's republic of china": "CN",
    "hk": "HK",
    "hkg": "HK",
    "hong kong": "HK",
    "tw": "TW",
    "twn": "TW",
    "taiwan": "TW",
    "tr": "TR",
    "tur": "TR",
    "turkey": "TR",
    "türkiye": "TR",
    "turkiye": "TR",
    "gb": "GB",
    "gbr": "GB",
    "uk": "GB",
    "united kingdom": "GB",
    "great britain": "GB",
    "england": "GB",
    "fr": "FR",
    "fra": "FR",
    "france": "FR",
    "de": "DE",
    "deu": "DE",
    "germany": "DE",
    "es": "ES",
    "esp": "ES",
    "spain": "ES",
    "it": "IT",
    "ita": "IT",
    "italy": "IT",
    "se": "SE",
    "swe": "SE",
    "sweden": "SE",
    "dk": "DK",
    "dnk": "DK",
    "denmark": "DK",
    "no": "NO",
    "nor": "NO",
    "norway": "NO",
    "fi": "FI",
    "fin": "FI",
    "finland": "FI",
    "nl": "NL",
    "nld": "NL",
    "netherlands": "NL",
    "be": "BE",
    "bel": "BE",
    "belgium": "BE",
    "pl": "PL",
    "pol": "PL",
    "poland": "PL",
    "ie": "IE",
    "irl": "IE",
    "ireland": "IE",
    "pt": "PT",
    "prt": "PT",
    "portugal": "PT",
    "ch": "CH",
    "che": "CH",
    "switzerland": "CH",
    "at": "AT",
    "aut": "AT",
    "austria": "AT",
    "cz": "CZ",
    "czechia": "CZ",
    "czech republic": "CZ",
    "gr": "GR",
    "greece": "GR",
    "ro": "RO",
    "romania": "RO",
    "hu": "HU",
    "hungary": "HU",
    "is": "IS",
    "iceland": "IS",
    "ru": "RU",
    "russia": "RU",
    "ca": "CA",
    "can": "CA",
    "canada": "CA",
    "au": "AU",
    "aus": "AU",
    "australia": "AU",
    "nz": "NZ",
    "new zealand": "NZ",
    "mx": "MX",
    "mexico": "MX",
    "br": "BR",
    "brazil": "BR",
    "ar": "AR",
    "argentina": "AR",
    "th": "TH",
    "thailand": "TH",
    "id": "ID",
    "indonesia": "ID",
    "ph": "PH",
    "philippines": "PH",
    "ir": "IR",
    "iran": "IR",
    "eg": "EG",
    "egypt": "EG",
    "za": "ZA",
    "south africa": "ZA",
    "gh": "GH",
    "ghana": "GH",
    "sg": "SG",
    "singapore": "SG",
    "vn": "VN",
    "vietnam": "VN",
    "my": "MY",
    "malaysia": "MY",
    "co": "CO",
    "colombia": "CO",
    "cl": "CL",
    "chile": "CL",
    "pe": "PE",
    "peru": "PE",
    "ke": "KE",
    "kenya": "KE",
    "sa": "SA",
    "saudi arabia": "SA",
    "ae": "AE",
    "uae": "AE",
    "united arab emirates": "AE",
    "lb": "LB",
    "lebanon": "LB",
    "ma": "MA",
    "morocco": "MA",
    "jo": "JO",
    "jordan": "JO",
    "ua": "UA",
    "ukraine": "UA",
    "il": "IL",
    "israel": "IL",
    "pk": "PK",
    "pakistan": "PK",
    "bd": "BD",
    "bangladesh": "BD",
}

# Unambiguous single-dominant-language countries used ONLY when upstream omits explicit language.
# Deliberately excludes multilingual countries (IN, NG, CH, BE, SG, ZA, CA, HK) to avoid misclassifying
# regional languages (e.g. Tamil/Telugu/Yoruba/French-Canadian/Cantonese).
_UNAMBIGUOUS_COUNTRY_PRIMARY_LANGUAGE: Dict[str, Tuple[str, str]] = {
    "US": ("en", "English"),
    "GB": ("en", "English"),
    "AU": ("en", "English"),
    "NZ": ("en", "English"),
    "IE": ("en", "English"),
    "JP": ("ja", "Japanese"),
    "KR": ("ko", "Korean"),
    "CN": ("zh", "Chinese"),
    "TW": ("zh", "Chinese"),
    "TH": ("th", "Thai"),
    "DE": ("de", "German"),
    "AT": ("de", "German"),
    "FR": ("fr", "French"),
    "ES": ("es", "Spanish"),
    "MX": ("es", "Spanish"),
    "AR": ("es", "Spanish"),
    "CO": ("es", "Spanish"),
    "CL": ("es", "Spanish"),
    "PE": ("es", "Spanish"),
    "IT": ("it", "Italian"),
    "BR": ("pt", "Portuguese"),
    "PT": ("pt", "Portuguese"),
    "RU": ("ru", "Russian"),
    "TR": ("tr", "Turkish"),
    "ID": ("id", "Indonesian"),
    "PH": ("tl", "Tagalog"),
    "SE": ("sv", "Swedish"),
    "NO": ("no", "Norwegian"),
    "DK": ("da", "Danish"),
    "PL": ("pl", "Polish"),
    "NL": ("nl", "Dutch"),
    "VN": ("vi", "Vietnamese"),
    "IR": ("fa", "Persian"),
    "EG": ("ar", "Arabic"),
    "SA": ("ar", "Arabic"),
    "AE": ("ar", "Arabic"),
    "LB": ("ar", "Arabic"),
    "MA": ("ar", "Arabic"),
    "JO": ("ar", "Arabic"),
}

_SCRIPT_HANGUL_RE = re.compile(r"[\uAC00-\uD7AF\u1100-\u11FF]")
_SCRIPT_KANA_RE = re.compile(r"[\u3040-\u309F\u30A0-\u30FF]")
_SCRIPT_THAI_RE = re.compile(r"[\u0E00-\u0E7F]")
_SCRIPT_ARABIC_RE = re.compile(r"[\u0600-\u06FF]")
_SCRIPT_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
_SCRIPT_CYRILLIC_RE = re.compile(r"[\u0400-\u04FF]")


def _infer_language_from_script(text: str) -> Tuple[str, str]:
    s = (text or "").strip()
    if not s:
        return ("", "")
    if _SCRIPT_HANGUL_RE.search(s):
        return ("ko", "Korean")
    if _SCRIPT_KANA_RE.search(s):
        return ("ja", "Japanese")
    if _SCRIPT_THAI_RE.search(s):
        return ("th", "Thai")
    if _SCRIPT_ARABIC_RE.search(s):
        return ("ar", "Arabic")
    if _SCRIPT_DEVANAGARI_RE.search(s):
        return ("hi", "Hindi")
    if _SCRIPT_CYRILLIC_RE.search(s):
        return ("ru", "Russian")
    return ("", "")

EUROPEAN_COUNTRY_CODES = {
    "GB", "FR", "DE", "ES", "IT", "SE", "DK", "NO", "FI", "NL",
    "BE", "PL", "IE", "PT", "CH", "AT", "CZ", "GR", "RO", "HU", "IS",
}

ALL_CINEMA_INDUSTRY_CLUSTERS = {
    "NOLLYWOOD",
    "HOLLYWOOD",
    "BOLLYWOOD",
    "KOREAN_CINEMA",
    "K_DRAMA",
    "JAPANESE_CINEMA",
    "ANIME",
    "CHINESE_CINEMA",
    "TURKISH_DRAMA",
    "EUROPEAN_CINEMA",
    "OTHER_REGIONAL_CINEMA",
}

# Primary domestic language(s) per production country, used ONLY to detect dub-language conflicts
# (never to fabricate an unverified original language unless explicit cues agree).
_COUNTRY_DOMESTIC_LANGUAGES: Dict[str, set[str]] = {
    "KR": {"ko"},
    "JP": {"ja"},
    "NG": {"yo", "ig", "ha", "en", "pcm"},
    "IN": {"hi", "ta", "te", "ml", "kn", "bn", "mr", "pa", "gu", "or", "as", "en"},
    "TR": {"tr"},
    "CN": {"zh", "yue"},
    "HK": {"yue", "zh", "en"},
    "TW": {"zh"},
    "US": {"en"},
    "GB": {"en"},
    "FR": {"fr"},
    "DE": {"de"},
    "ES": {"es"},
    "IT": {"it"},
}

_INDIAN_NON_HINDI_LANGS = {"ta", "te", "ml", "kn", "bn", "mr", "pa", "gu", "or", "as"}
_DUB_MARKER_RE = re.compile(r"\b(?:dub|dubbed|english\s+audio|dual\s+audio)\b|[\[(][^)\]]*\bdub\b[^)\]]*[\])]", re.IGNORECASE)
_SPLIT_RE = re.compile(r"[,;/|]+")


_PAREN_RE = re.compile(r"\s*[\[(].*?[\])]\s*")
_ISO_CODE_RE = re.compile(r"[a-z]{2,3}(-[a-z]{2,4})?")
_WS_RE = re.compile(r"\s+")
_LONG_LANG_ALIASES = sorted((a for a in _LANGUAGE_ALIASES if len(a) >= 4), key=len, reverse=True)
_LANGUAGE_ALIAS_RE = re.compile(
    r"\b(" + "|".join(re.escape(a) for a in _LONG_LANG_ALIASES) + r")\b"
)


@functools.lru_cache(maxsize=1024)
def _normalize_language_str(text: str) -> Tuple[str, str]:
    cleaned = _PAREN_RE.sub(" ", text).strip().lower()
    if cleaned in ("unknown", "und", "n/a", "none", "null", "multi", "various"):
        return ("", "")
    if cleaned in _LANGUAGE_ALIASES:
        return _LANGUAGE_ALIASES[cleaned]
    raw_lower = text.lower()
    if raw_lower in _LANGUAGE_ALIASES:
        return _LANGUAGE_ALIASES[raw_lower]
    m = _LANGUAGE_ALIAS_RE.search(cleaned)
    if m:
        return _LANGUAGE_ALIASES[m.group(1)]
    if len(cleaned) <= 32 and _ISO_CODE_RE.fullmatch(cleaned):
        return (cleaned, text[:48])
    return ("", text[:48] if len(text) <= 48 else "")


def normalize_language_value(raw: Any) -> Tuple[str, str]:
    """Normalizes a language value to `(iso_code_or_slug, display_name)`. Returns `("", "")` when unknown."""
    if raw is None:
        return ("", "")
    text = str(raw).strip()
    if not text:
        return ("", "")
    return _normalize_language_str(text)


def split_languages(raw: Any) -> List[str]:
    """Splits and normalizes a string/list of languages into ordered unique ISO/normalized codes."""
    if not raw:
        return []
    items: List[Any]
    if isinstance(raw, (list, tuple, set)):
        items = list(raw)
    else:
        items = _SPLIT_RE.split(str(raw))
    out: List[str] = []
    seen: set[str] = set()
    for item in items:
        code, name = normalize_language_value(item)
        val = code or (name.lower() if name else "")
        if val and val not in seen:
            seen.add(val)
            out.append(val)
    return out


def normalize_countries(raw: Any) -> List[str]:
    """Normalizes country scalars/lists (including co-productions) to ordered unique ISO-3166 alpha-2 or cleaned names."""
    if not raw:
        return []
    items: List[Any]
    if isinstance(raw, (list, tuple, set)):
        items = list(raw)
    else:
        items = _SPLIT_RE.split(str(raw))
    out: List[str] = []
    seen: set[str] = set()
    for entry in items:
        if isinstance(entry, dict):
            cand = entry.get("iso_3166_1") or entry.get("code") or entry.get("name") or ""
        else:
            cand = str(entry)
        text = cand.strip()
        if not text:
            continue
        low = re.sub(r"\s+", " ", text).strip().lower()
        if low in ("unknown", "n/a", "none", "null"):
            continue
        iso = _COUNTRY_ALIASES.get(low)
        if not iso:
            if len(low) == 2 and low.isalpha():
                iso = low.upper()
            else:
                iso = text[:48]
        if iso and iso not in seen:
            seen.add(iso)
            out.append(iso)
    return out


def classify_cinema_industries(
    *,
    original_language_code: str,
    production_countries: List[str],
    content_type: str,
    genres: Optional[List[str]] = None,
    keywords: Optional[List[str]] = None,
    title: str = "",
    synopsis: str = "",
) -> Tuple[List[str], float, List[str]]:
    """Confidence-aware regional cinema industry classification.

    Rules enforced:
    - Never equates all Indian productions with Bollywood (non-Hindi Indian cinema -> OTHER_REGIONAL_CINEMA).
    - Never assumes every Korean production is a K-Drama (movies -> KOREAN_CINEMA, series -> K_DRAMA).
    - Supports co-productions with multiple industry clusters.
    """
    countries = set(production_countries or [])
    lang = (original_language_code or "").strip().lower()
    ctype = (content_type or "movie").strip().lower()
    is_series = ctype in ("series", "tv", "tv_series", "show")
    tag_blob = " ".join([*(genres or []), *(keywords or []), title, synopsis]).lower()

    clusters: List[str] = []
    sources: List[str] = []

    def _add(cluster: str, src: str) -> None:
        if cluster not in clusters:
            clusters.append(cluster)
        if src not in sources:
            sources.append(src)

    # Korean Cinema vs K-Drama
    if lang == "ko" or "KR" in countries:
        if is_series or "k-drama" in tag_blob or "kdrama" in tag_blob:
            _add("K_DRAMA", "country_kr_series" if "KR" in countries else "lang_ko_series")
        if not is_series:
            _add("KOREAN_CINEMA", "country_kr_film" if "KR" in countries else "lang_ko_film")

    # Nigerian Cinema / Nollywood
    if "NG" in countries or lang in ("yo", "ig", "ha", "pcm") or "nollywood" in tag_blob:
        _add("NOLLYWOOD", "country_ng" if "NG" in countries else "nollywood_lang_or_cue")

    # Japanese Anime vs Live-Action Japanese Cinema
    is_anime_cue = "anime" in [g.lower() for g in (genres or [])] or "anime" in [k.lower() for k in (keywords or [])]
    is_animation = "animation" in [g.lower() for g in (genres or [])]
    if is_anime_cue or (is_animation and ("JP" in countries or lang == "ja")):
        _add("ANIME", "anime_genre_or_jp_animation")
    if ("JP" in countries or lang == "ja") and not (is_anime_cue and is_series):
        _add("JAPANESE_CINEMA", "country_jp_or_lang_ja")

    # Indian Cinema: NEVER blanket-classify all IN titles as Bollywood
    if "IN" in countries or lang in ("hi", *_INDIAN_NON_HINDI_LANGS):
        has_bollywood_cue = "bollywood" in tag_blob
        if lang == "hi" or (has_bollywood_cue and lang not in _INDIAN_NON_HINDI_LANGS):
            _add("BOLLYWOOD", "hindi_in_or_bollywood_cue")
        else:
            # Tamil/Telugu/Malayalam/Kannada or unknown-language Indian films -> OTHER_REGIONAL_CINEMA
            _add("OTHER_REGIONAL_CINEMA", "non_hindi_indian_or_unverified_in")

    # Chinese Cinema
    if countries.intersection({"CN", "HK", "TW"}) or lang in ("zh", "yue"):
        _add("CHINESE_CINEMA", "cn_hk_tw_or_zh")

    # Turkish Drama vs Turkish Cinema
    if "TR" in countries or lang == "tr":
        if is_series or "turkish drama" in tag_blob or "drama" in [g.lower() for g in (genres or [])]:
            _add("TURKISH_DRAMA", "tr_drama")
        else:
            _add("OTHER_REGIONAL_CINEMA", "tr_cinema")

    # European Cinema
    if countries.intersection(EUROPEAN_COUNTRY_CODES):
        _add("EUROPEAN_CINEMA", "european_country")

    # Hollywood / US Productions (allowed alongside co-production clusters)
    if "US" in countries:
        # Exclude US-licensed Japanese anime series unless co-produced live/Western animation
        if not ("ANIME" in clusters and "JP" in countries and lang == "ja" and len(countries) > 1):
            _add("HOLLYWOOD", "country_us")
        elif "studio" in tag_blob or "hollywood" in tag_blob:
            _add("HOLLYWOOD", "country_us_coprod")

    # Non-US English-origin or other national cinemas (e.g. MX, BR, IR, TH, ID, PH, EG, GH, ZA, CA, AU)
    other_regional_countries = countries - {"US", "KR", "NG", "IN", "JP", "CN", "HK", "TW", "TR"} - EUROPEAN_COUNTRY_CODES
    if not clusters and (other_regional_countries or (lang and lang != "en")):
        _add("OTHER_REGIONAL_CINEMA", "non_us_regional_origin")

    # Confidence estimation based on independent provenance signals
    conf = 0.0
    if lang and countries:
        conf = 0.88
    elif countries:
        conf = 0.72
    elif lang and lang != "en":
        conf = 0.68
    elif clusters:
        conf = 0.55

    # Reduce confidence if country/language appear mismatched without co-production
    if len(countries) == 1:
        only_c = next(iter(countries))
        domestic = _COUNTRY_DOMESTIC_LANGUAGES.get(only_c)
        if domestic and lang and lang not in domestic:
            conf = min(conf, 0.55)

    return (clusters, round(conf, 3), sources)


def extract_regional_and_track_metadata(
    raw: Dict[str, Any],
    *,
    content_type: str,
    title: str = "",
    synopsis: str = "",
    genres: Optional[List[str]] = None,
    keywords: Optional[List[str]] = None,
    dubs: Optional[List[Dict[str, str]]] = None,
    subtitles: Optional[List[str]] = None,
    default_country: Optional[str] = None,
) -> Dict[str, Any]:
    """Extracts strictly separated original language, audio/dub languages, subtitle languages,
    multi-country production origins, and industry clusters from provider raw payloads."""
    raw_countries = (
        raw.get("productionCountries")
        or raw.get("production_countries")
        or raw.get("originCountry")
        or raw.get("origin_country")
        or raw.get("country")
        or raw.get("countryName")
    )
    countries = normalize_countries(raw_countries)
    sources: List[str] = []
    if countries:
        sources.append("provider_country")
    elif default_country:
        countries = normalize_countries(default_country)
        if countries:
            sources.append("sweep_slice_country")

    # Track languages: audio/dubs vs subtitles (NEVER promote these directly to original language)
    audio_langs: List[str] = []
    for key in ("audioLanguages", "audio_languages", "audioLanguage", "audio_language", "dubLanguages"):
        for code in split_languages(raw.get(key)):
            if code not in audio_langs:
                audio_langs.append(code)
    for dub in (dubs or []):
        if isinstance(dub, dict):
            for code in split_languages(dub.get("lang") or dub.get("lang_name") or dub.get("language")):
                if code not in audio_langs:
                    audio_langs.append(code)

    sub_langs: List[str] = []
    for key in ("subtitleLanguages", "subtitle_languages", "subtitles", "captions"):
        val = raw.get(key)
        if isinstance(val, list):
            for entry in val:
                lang_val = entry.get("language") or entry.get("lang") or entry.get("lanName") if isinstance(entry, dict) else entry
                for code in split_languages(lang_val):
                    if code not in sub_langs:
                        sub_langs.append(code)
        else:
            for code in split_languages(val):
                if code not in sub_langs:
                    sub_langs.append(code)
    for code in split_languages(subtitles or []):
        if code not in sub_langs:
            sub_langs.append(code)

    # Original language extraction with dub contamination protection
    orig_code = ""
    orig_name = ""
    orig_conf = 0.0

    explicit_orig = (
        raw.get("originalLanguageCode")
        or raw.get("originalLanguage")
        or raw.get("original_language")
        or raw.get("originalLang")
    )
    if explicit_orig:
        c, n = normalize_language_value(explicit_orig)
        if c:
            orig_code, orig_name = c, n
            orig_conf = 0.92
            sources.append("explicit_original_language")

    if not orig_code:
        candidate_raw = raw.get("language") or raw.get("lang")
        title_is_dub = bool(_DUB_MARKER_RE.search(title or ""))
        c, n = normalize_language_value(candidate_raw)
        if c:
            # Guard: do not misclassify an English-dubbed non-English production as English original!
            only_non_en_country = bool(countries) and all(
                "en" not in _COUNTRY_DOMESTIC_LANGUAGES.get(ctry, {"en"}) for ctry in countries
            )
            matches_dub_hint = title_is_dub or (
                str(raw.get("audioLanguage") or "").strip().lower() == str(candidate_raw or "").strip().lower()
                and bool(raw.get("audioLanguage"))
            )
            if (only_non_en_country and c == "en") or matches_dub_hint:
                # Preserve as audio track instead of polluting original language
                if c not in audio_langs:
                    audio_langs.append(c)
                sources.append("dub_language_isolated")
            else:
                orig_code, orig_name = c, n
                orig_conf = 0.72
                sources.append("provider_language")

    if not orig_code:
        script_text = str(raw.get("originalTitle") or raw.get("original_title") or title or "")
        sc, sn = _infer_language_from_script(script_text)
        if sc:
            orig_code, orig_name = sc, sn
            orig_conf = 0.78
            sources.append("title_script")

    if not orig_code and countries:
        mapped_langs = [
            _UNAMBIGUOUS_COUNTRY_PRIMARY_LANGUAGE.get(ctry)
            for ctry in countries
        ]
        if all(m is not None for m in mapped_langs):
            unique_codes = {m[0] for m in mapped_langs if m is not None}
            if len(unique_codes) == 1 and mapped_langs[0] is not None:
                orig_code, orig_name = mapped_langs[0]
                orig_conf = 0.58
                sources.append("country_primary_language")

    if not orig_code and "JP" in countries:
        genre_low = {g.lower() for g in (genres or [])}
        kw_low = {k.lower() for k in (keywords or [])}
        if "anime" in genre_low or "anime" in kw_low:
            orig_code, orig_name = ("ja", "Japanese")
            orig_conf = 0.72
            sources.append("anime_jp_cue")

    clusters, ind_conf, ind_sources = classify_cinema_industries(
        original_language_code=orig_code,
        production_countries=countries,
        content_type=content_type,
        genres=genres,
        keywords=keywords,
        title=title,
        synopsis=synopsis,
    )
    for s in ind_sources:
        if s not in sources:
            sources.append(s)

    combined_conf = round(
        max(orig_conf, ind_conf) if (orig_code or countries) else 0.0,
        3,
    )

    return {
        "originalLanguageCode": orig_code,
        "originalLanguageName": orig_name,
        "audioLanguages": audio_langs[:16],
        "subtitleLanguages": sub_langs[:16],
        "productionCountries": countries[:8],
        "cinemaIndustryClusters": clusters[:6],
        "regionalOriginConfidence": combined_conf,
        "regionalOriginSources": sources[:8],
        "legacyCountry": ", ".join(countries[:3])[:64] if countries else str(raw.get("country") or raw.get("countryName") or "").strip()[:64],
        "legacyLanguage": (orig_name or orig_code)[:48] if (orig_name or orig_code) else "",
    }

def recommendation_origin_bucket(language: str, countries: Sequence[str], clusters: Sequence[str]) -> str:
    """Group recommendations with a common production origin despite partial metadata."""
    lang = language.strip().lower()
    if lang in {"zh", "yue"} or "CHINESE_CINEMA" in clusters or any(c in {"CN", "HK", "TW"} for c in countries):
        return "cinema:chinese"
    if lang not in {"", "unknown", "und"}:
        return f"language:{lang}"
    return next((f"country:{c}" for c in countries if c not in {"", "UNKNOWN", "ZZ"}), "")


_SEARCH_LANGUAGE_ALIASES: Dict[str, str] = {
    alias: code
    for alias, (code, _) in _LANGUAGE_ALIASES.items()
    if len(alias) >= 4 or not alias.isascii()
}


def recommendation_origin_preference(profile: Optional[UserUnderstandingProfileV3], queries: Sequence[str]) -> Callable[[str, Sequence[str], Sequence[str]], bool]:
    """Build the same regional preference check for retrieval and rail composition."""
    languages = set()
    countries = set()
    industries = set()
    if profile is not None:
        for target, preferences in (
            (languages, profile.originalLanguagePreferences),
            (countries, profile.productionCountryPreferences),
            (industries, profile.cinemaIndustryPreferences),
        ):
            target.update(key for key, entry in preferences.items() if entry.weight > 0.2 and entry.confidence >= 0.65)
    search_texts = [f" {' '.join(re.findall(r'[^\W_]+', query.casefold()))} " for query in queries]
    for query in search_texts:
        for token in query.split():
            code = _SEARCH_LANGUAGE_ALIASES.get(token)
            if code:
                languages.add(code)
        if " c drama " in query:
            industries.add("CHINESE_CINEMA")

    def prefers(language: str, production_countries: Sequence[str], clusters: Sequence[str]) -> bool:
        if language in languages or any(c in countries for c in production_countries):
            return True
        return any(
            cluster in industries or any(f" {cluster.lower().replace('_', ' ')} " in query for query in search_texts)
            for cluster in clusters
        )

    return prefers
