"""Documentation links: every relative link and image resolves; the gallery shows all figures."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DOCS = sorted([ROOT / "README.md", *ROOT.glob("docs/*.md"), *ROOT.glob("**/README.md")])
SKIP = {".venv", "outputs", ".pytest_cache", "dist"}
DOCS = sorted({p for p in DOCS if not SKIP.intersection(p.relative_to(ROOT).parts)})
LINK = re.compile(r"\]\(([^)\s]+)\)")


def _targets(md: Path):
    text = re.sub(r"```.*?```", "", md.read_text(encoding="utf-8"), flags=re.S)
    for t in LINK.findall(text):
        if t.startswith(("http://", "https://", "mailto:", "#")):
            continue
        yield t.split("#", 1)[0]


@pytest.mark.parametrize("md", DOCS, ids=lambda p: str(p.relative_to(ROOT)))
def test_relative_links_exist(md: Path) -> None:
    missing = [t for t in _targets(md) if not (md.parent / t).exists()]
    assert not missing, f"{md.relative_to(ROOT)}: missing {missing}"


def test_gallery_shows_every_figure() -> None:
    gallery = (ROOT / "docs" / "figure_gallery.md").read_text(encoding="utf-8")
    pngs = sorted(p.name for p in (ROOT / "docs" / "figures").glob("*.png"))
    assert pngs, "no figures in docs/figures"
    assert [n for n in pngs if f"figures/{n}" not in gallery] == []
    for n in pngs:  # every figure is available as PDF too
        assert (ROOT / "docs" / "figures" / n.replace(".png", ".pdf")).exists()
