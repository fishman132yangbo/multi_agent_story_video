from __future__ import annotations

from html import escape
from pathlib import Path


def write_svg_asset(
    asset_root: Path,
    relative_path: str,
    title: str,
    subtitle: str,
    palette: tuple[str, str],
) -> None:
    target = asset_root / relative_path
    target.parent.mkdir(parents=True, exist_ok=True)
    background, accent = palette
    content = f"""<svg xmlns="http://www.w3.org/2000/svg" width="1280" height="720" viewBox="0 0 1280 720" role="img" aria-label="{escape(title)}">
  <defs>
    <linearGradient id="bg" x1="0" x2="1" y1="0" y2="1">
      <stop offset="0" stop-color="{background}"/>
      <stop offset="1" stop-color="#101318"/>
    </linearGradient>
    <pattern id="grid" width="48" height="48" patternUnits="userSpaceOnUse">
      <path d="M 48 0 L 0 0 0 48" fill="none" stroke="rgba(255,255,255,0.09)" stroke-width="1"/>
    </pattern>
  </defs>
  <rect width="1280" height="720" fill="url(#bg)"/>
  <rect width="1280" height="720" fill="url(#grid)"/>
  <circle cx="1010" cy="156" r="116" fill="{accent}" opacity="0.18"/>
  <rect x="78" y="86" width="1124" height="548" rx="24" fill="rgba(255,255,255,0.08)" stroke="rgba(255,255,255,0.22)"/>
  <text x="116" y="166" fill="#f7f3ea" font-family="Avenir Next, Helvetica, Arial, sans-serif" font-size="42" font-weight="700">{escape(title)}</text>
  <text x="116" y="220" fill="#d7d0c3" font-family="Avenir Next, Helvetica, Arial, sans-serif" font-size="24">{escape(subtitle)}</text>
  <path d="M116 512 C250 430 332 566 466 488 S700 398 838 492 1058 552 1160 466" fill="none" stroke="{accent}" stroke-width="10" stroke-linecap="round" opacity="0.82"/>
  <text x="116" y="594" fill="#9fb9c3" font-family="Avenir Next, Helvetica, Arial, sans-serif" font-size="18">mock generated asset</text>
</svg>
"""
    target.write_text(content, encoding="utf-8")

