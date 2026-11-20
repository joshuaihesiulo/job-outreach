"""Render a tailored CV dict to a PDF using one fixed template.

Usage:  python tools/render_cv.py --cv tailored.json --out cv.pdf
        from tools.render_cv import render, RenderError

.env variables: none.
Files:  reads the fonts in assets/fonts/ (DejaVu Sans, committed; licence beside them); writes
        only the PDF at out_path (parent directories are created). Reads no database.
State:  none. No network, no LLM call.
Output: render() returns out_path. The CLI prints it. Raises RenderError, and writes nothing,
        when the input is malformed or contains a character the font cannot draw, because a
        quietly incomplete or mangled CV reaching an employer is worse than no CV.

Template (A4, fixed; the model never chooses layout): name, headline, contact line (email,
phone, links), then Summary, Experience, Projects, Skills, Education. Roles are drawn by end
date, newest first (open-ended first, unreadable dates last, then later start first, then
incoming order; bullets keep the order given). A section with nothing in it is omitted,
heading included. Pages break automatically, so a long CV runs onto more pages rather than
being cut; every string wraps inside the margins and none is shortened. The PDF is written
atomically, so a failed write never leaves a truncated file at out_path.
"""
import argparse
import json
import os
import re
from functools import lru_cache
from pathlib import Path

from fontTools.ttLib import TTFont
from fpdf import FPDF

ROOT = Path(__file__).resolve().parent.parent
FONT_DIR = ROOT / "assets" / "fonts"
REGULAR = FONT_DIR / "DejaVuSans.ttf"
BOLD = FONT_DIR / "DejaVuSans-Bold.ttf"

FAMILY = "DejaVu"
MARGIN = 18  # mm
INDENT = 5
REQUIRED = ("name", "email", "phone", "headline", "summary", "roles", "projects", "skills",
            "education", "links")
ROLE_KEYS = ("employer", "title", "bullets")  # start/end are presentation; they degrade


class RenderError(Exception):
    """The CV cannot be laid out faithfully; nothing was written."""


def _text(value, where: str) -> str:
    if not isinstance(value, str):
        raise RenderError(f"{where} must be text, got {type(value).__name__}")
    return value.replace("\t", " ").strip()


def _text_list(value, where: str) -> list[str]:
    if not isinstance(value, list):
        raise RenderError(f"{where} must be a list")
    return [t for t in (_text(v, f"{where}[{i}]") for i, v in enumerate(value)) if t]


def _loose(value) -> str:
    """A date field is presentation only (Task 11 validates the real dates), so it never
    raises: None or a missing value is empty, a number becomes text."""
    if value is None or isinstance(value, bool):
        return ""
    return str(value).replace("\t", " ").strip()


_OPEN_ENDED = re.compile(r"\b(present|current|now|ongoing|to date)\b", re.I)
_YEAR = re.compile(r"(?<!\d)(?:19|20)\d{2}(?!\d)")


def _recency(start: str, end: str) -> tuple[int, int, int]:
    """Sort key, smallest first: open-ended roles, then latest end year (the last year in the
    text, so "2021-2023" is 2023), then roles whose end cannot be read; within a tie, the later
    start year first. Never raises; this is presentation only."""
    starts = _YEAR.findall(start)
    later_start = -int(starts[-1]) if starts else 0
    if not end or _OPEN_ENDED.search(end):
        return (0, 0, later_start)
    years = _YEAR.findall(end)
    return (1, -int(years[-1]), later_start) if years else (2, 0, later_start)


def _prepare(cv: dict) -> dict:
    """Validate and normalise the input into plain strings, before any drawing happens."""
    if not isinstance(cv, dict):
        raise RenderError("CV must be a dict")
    missing = [k for k in REQUIRED if k not in cv]
    if missing:
        raise RenderError(f"CV is missing {', '.join(missing)}")
    name = _text(cv["name"], "name")
    if not name:
        raise RenderError("CV has no name")
    out = {"name": name, "headline": _text(cv["headline"], "headline"),
           "summary": _text(cv["summary"], "summary"),
           "contact": [t for t in (_text(cv["email"], "email"), _text(cv["phone"], "phone")) if t],
           "links": _text_list(cv["links"], "links"), "skills": _text_list(cv["skills"], "skills")}
    for key in ("roles", "projects", "education"):
        if not isinstance(cv[key], list) or not all(isinstance(i, dict) for i in cv[key]):
            raise RenderError(f"{key} must be a list of objects")
    out["roles"] = []
    for i, r in enumerate(cv["roles"]):
        for k in ROLE_KEYS:
            if k not in r:
                raise RenderError(f"roles[{i}] is missing {k}")
        start, end = _loose(r.get("start")), _loose(r.get("end"))
        title, dates = _text(r["title"], "title"), " – ".join(p for p in (start, end) if p)
        out["roles"].append({"employer": _text(r["employer"], f"roles[{i}].employer"),
                             "sub": "  |  ".join(p for p in (title, dates) if p),
                             "bullets": _text_list(r["bullets"], f"roles[{i}].bullets"),
                             "start": start, "end": end})
    out["roles"].sort(key=lambda r: _recency(r["start"], r["end"]))  # stable: ties keep incoming order
    out["projects"] = []
    for i, p in enumerate(cv["projects"]):
        stack = p.get("stack") or []
        out["projects"].append({
            "name": _text(p.get("name") or p.get("title") or "", f"projects[{i}].name"),
            "description": _text(p.get("description", ""), f"projects[{i}].description"),
            "stack": ", ".join(_text_list(stack, f"projects[{i}].stack")),
            "url": _text(p.get("url", ""), f"projects[{i}].url"),
            "bullets": _text_list(p.get("bullets", []), f"projects[{i}].bullets")})
    out["education"] = []
    for e in cv["education"]:
        main = ", ".join(t for t in (_text(e.get("degree", ""), "degree"),
                                     _text(e.get("school", ""), "school")) if t)
        out["education"].append("  |  ".join(t for t in (main, _text(e.get("year", ""), "year")) if t))
    return out


def _all_strings(data) -> list[str]:
    if isinstance(data, str):
        return [data]
    if isinstance(data, dict):
        return [s for v in data.values() for s in _all_strings(v)]
    if isinstance(data, list):
        return [s for v in data for s in _all_strings(v)]
    return []


@lru_cache(maxsize=None)
def _cmap(path: Path) -> frozenset:
    with TTFont(path) as font:
        return frozenset(font.getBestCmap())


def _check_glyphs(data: dict) -> None:
    """Fail rather than let the PDF library substitute or drop a character the font lacks."""
    regular, bold = _cmap(REGULAR), _cmap(BOLD)
    bad = sorted({c for s in _all_strings(data) for c in s
                  if c != "\n" and (ord(c) not in regular or ord(c) not in bold)})
    if bad:
        raise RenderError("font cannot draw: " + ", ".join(f"{c!r} (U+{ord(c):04X})" for c in bad))


class _Cv(FPDF):
    LH = 5.2

    def _fits_here(self, lines: int, lh: float, keep_with: float) -> bool:
        height = lines * lh + keep_with
        return height >= self.eph or not self.will_page_break(height)

    def put(self, text: str, *, w: float, size: float = 10, bold: bool = False,
            lh: float | None = None, keep_with: float = 0) -> None:
        """Draw wrapped text at the left margin; start a new page first if it would be split
        from the `keep_with` mm that must follow it."""
        lh = lh or self.LH
        self.set_font(FAMILY, "B" if bold else "", size)
        lines = self.multi_cell(w, lh, text, dry_run=True, output="LINES")
        if not self._fits_here(len(lines), lh, keep_with):
            self.add_page()
        self.set_x(self.l_margin)
        self.multi_cell(w, lh, text, new_x="LMARGIN", new_y="NEXT")

    def heading(self, text: str) -> None:
        self.ln(3)
        self.put(text, w=self.epw, size=11, bold=True, lh=6, keep_with=14)
        self.set_draw_color(120, 120, 120)
        self.line(self.l_margin, self.get_y(), self.l_margin + self.epw, self.get_y())
        self.ln(1.5)

    def bullet(self, text: str) -> None:
        w = self.epw - INDENT * 2
        self.set_font(FAMILY, "", 10)
        lines = self.multi_cell(w, self.LH, text, dry_run=True, output="LINES")
        if not self._fits_here(len(lines), self.LH, 0):
            self.add_page()
        y = self.get_y()
        self.set_xy(self.l_margin + INDENT - 3, y)
        self.cell(3, self.LH, "•")
        self.set_xy(self.l_margin + INDENT * 2, y)
        self.multi_cell(w, self.LH, text, new_x="LMARGIN", new_y="NEXT")


def _draw(d: dict, out_path: Path) -> None:
    pdf = _Cv(format="A4")
    pdf.set_margins(MARGIN, MARGIN, MARGIN)
    pdf.set_auto_page_break(True, margin=MARGIN)
    pdf.add_font(FAMILY, "", str(REGULAR))
    pdf.add_font(FAMILY, "B", str(BOLD))
    pdf.set_title(f"{d['name']} - CV")
    pdf.set_author(d["name"])
    pdf.add_page()
    full = pdf.epw

    pdf.put(d["name"], w=full, size=20, bold=True, lh=9)
    if d["headline"]:
        pdf.put(d["headline"], w=full, size=12, lh=6)
    contact = "  |  ".join(d["contact"] + d["links"])
    if contact:
        pdf.ln(1)
        pdf.put(contact, w=full, size=9, lh=4.6)

    if d["summary"]:
        pdf.heading("Summary")
        pdf.put(d["summary"], w=full)
    if d["roles"]:
        pdf.heading("Experience")
        for r in d["roles"]:
            pdf.ln(1.5)
            pdf.put(r["employer"], w=full, bold=True, keep_with=pdf.LH * 2)
            if r["sub"]:
                pdf.put(r["sub"], w=full, size=9.5, keep_with=pdf.LH if r["bullets"] else 0)
            for b in r["bullets"]:
                pdf.bullet(b)
    if d["projects"]:
        pdf.heading("Projects")
        for p in d["projects"]:
            pdf.ln(1.5)
            if p["name"]:
                pdf.put(p["name"], w=full, bold=True, keep_with=pdf.LH * 2)
            stack = f"Stack: {p['stack']}" if p["stack"] else ""
            for line in (p["description"], stack, p["url"]):
                if line:
                    pdf.put(line, w=full)
            for b in p["bullets"]:
                pdf.bullet(b)
    if d["skills"]:
        pdf.heading("Skills")
        pdf.put(", ".join(d["skills"]), w=full)
    if d["education"]:
        pdf.heading("Education")
        for line in d["education"]:
            pdf.put(line, w=full)

    data = bytes(pdf.output())
    tmp = out_path.with_name(out_path.name + ".tmp")
    try:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp.write_bytes(data)
        os.replace(tmp, out_path)
    except OSError as e:
        raise RenderError(f"cannot write {out_path}: {e}") from e
    finally:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass  # nothing to clean up; the original error is what matters


def render(tailored: dict, out_path: Path) -> Path:
    """Write the CV PDF to out_path and return it. Raises RenderError instead of writing a
    CV that is incomplete or would show a wrong character."""
    out_path = Path(out_path)
    data = _prepare(tailored)
    _check_glyphs(data)
    _draw(data, out_path)
    return out_path


def main() -> int:
    ap = argparse.ArgumentParser(description="Render a tailored CV JSON file to PDF.")
    ap.add_argument("--cv", required=True, help="JSON file shaped like the master profile")
    ap.add_argument("--out", required=True, help="PDF path to write")
    args = ap.parse_args()
    try:
        print(render(json.loads(Path(args.cv).read_text(encoding="utf-8")), Path(args.out)))
    except RenderError as e:
        print(f"render_cv: {e}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
