"""Editorial Intelligence theme tokens, CSS injection, and SVG branding."""

from __future__ import annotations

from pathlib import Path
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
ASSETS_DIR = ROOT / "assets"

LIGHT_TOKENS = {
    "name": "light",
    "bg": "#F5F4EF",
    "surface": "#FFFFFF",
    "ink": "#181818",
    "graphite": "#686868",
    "muted": "#767676",
    "ash": "#D8D8D2",
    "cobalt": "#2447D5",
    "cobalt_hover": "#1935B0",
    "selected": "#E9EDFC",
    "sem_pos": "#15693A",
    "sem_warn": "#A15C07",
    "sem_neg": "#B42318",
}

DARK_TOKENS = {
    "name": "dark",
    "bg": "#151515",
    "surface": "#1E1E1E",
    "ink": "#F5F4EF",
    "graphite": "#B4B4B4",
    "muted": "#9A9A9A",
    "ash": "#363636",
    "cobalt": "#7892FF",
    "cobalt_hover": "#9BB0FF",
    "selected": "#212945",
    "sem_pos": "#4ADE80",
    "sem_warn": "#FBBF24",
    "sem_neg": "#F87171",
}


def get_tokens(theme_mode: str = "light") -> dict[str, str]:
    return DARK_TOKENS if theme_mode == "dark" else LIGHT_TOKENS


def svg_mark(theme_mode: str = "light", size: int = 28) -> str:
    """Original abstract geometric brand mark (structured data + decision pathway)."""
    t = get_tokens(theme_mode)
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 36 36" width="{size}" height="{size}" '
        f'fill="none" role="img" aria-label="RetailGuard AI mark">'
        f'<rect x="2" y="2" width="14" height="32" fill="{t["ink"]}"/>'
        f'<rect x="18" y="2" width="16" height="14" fill="{t["cobalt"]}"/>'
        f'<rect x="18" y="20" width="7" height="14" fill="{t["ink"]}"/>'
        f'<rect x="27" y="20" width="7" height="7" fill="{t["ink"]}"/>'
        f"</svg>"
    )


def wordmark_html(theme_mode: str = "light", compact: bool = False) -> str:
    t = get_tokens(theme_mode)
    size = 24 if compact else 30
    font_size = "18px" if compact else "22px"
    return (
        f'<div style="display:inline-flex;align-items:center;gap:10px;">'
        f'{svg_mark(theme_mode, size=size)}'
        f'<div style="line-height:1.05;">'
        f'<span style="font-family:var(--rg-font-display);font-size:{font_size};font-weight:700;'
        f'letter-spacing:-0.01em;color:{t["ink"]};">RetailGuard</span>'
        f'<span style="font-family:var(--rg-font-mono);font-size:11px;font-weight:600;'
        f'color:{t["cobalt"]};margin-left:5px;">AI</span>'
        f"</div></div>"
    )


def inject_theme_css(theme_mode: str = "light") -> None:
    """Inject editorial CSS and bind active light/dark token overrides."""
    css_path = ASSETS_DIR / "styles.css"
    base_css = css_path.read_text(encoding="utf-8") if css_path.exists() else ""
    t = get_tokens(theme_mode)
    active_vars = f"""
    :root, html, body, [data-testid="stAppViewContainer"] {{
      --rg-bg: {t["bg"]};
      --rg-surface: {t["surface"]};
      --rg-ink: {t["ink"]};
      --rg-graphite: {t["graphite"]};
      --rg-muted: {t["muted"]};
      --rg-ash: {t["ash"]};
      --rg-cobalt: {t["cobalt"]};
      --rg-cobalt-hover: {t["cobalt_hover"]};
      --rg-selected: {t["selected"]};
      --rg-sem-pos: {t["sem_pos"]};
      --rg-sem-warn: {t["sem_warn"]};
      --rg-sem-neg: {t["sem_neg"]};
      background-color: {t["bg"]};
      color: {t["ink"]};
    }}
    [data-testid="stSidebar"] {{
      background-color: {t["surface"]};
      border-right: 1px solid {t["ash"]};
    }}
    """
    st.markdown(f"<style>{base_css}\n{active_vars}</style>", unsafe_allow_html=True)
