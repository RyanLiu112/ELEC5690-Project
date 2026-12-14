"""Generate the 5-minute (+2-min Q&A) HKUST ELEC5690-26fall Group02 Final Presentation (.pptx).

Built strictly atop the user's HKUST ECE master template (`PQE_slides_Yuxiao.pptx`, 10.0" x 7.5" 4:3)
with exact verified numbers and 300-DPI figures from our compiled CVPR 2027 report (`main.pdf`).

Slide plan (12 crisp slides = ~25s/slide -> exact 5:00 talk + 2:00 Q&A):
  S01: Title & Two-Stage Overview (Both)
  S02: Background & 80-Scan Data Audit (Runze · 1 slide)
  S03: Part I (Train) Method 1/2 — Dual Representation & Instance-Aware Training (Runze)
  S04: Part I (Train) Method 2/2 — Multi-Scale Backbones & Memoized Hysteresis v3 (Runze)
  S05: Part I (Train) Results 1/3 — 80-Case 5-Fold OOF Leaderboard & Progression (Runze)
  S06: Part I (Train) Results 2/3 — 74-Run PR Frontier & Controlled Fold-0 Ablations (Runze)
  S07: Part I (Train) Results 3/3 — Stratified Diagnostics & Zero-Shot LOCO OOD Transfer (Runze)
  S08: Part II (Training-Free) Method 1/2 — Residual Error Audit & Anatomical Safety (Yuxiao)
  S09: Part II (Training-Free) Method 2/2 — Dual-Paradigm Decoding (V5) & Offline Design (Yuxiao)
  S10: Part II (Training-Free) Results 1/2 — 80-Case Strict Nested-CV Ablation (0.6546 -> 0.6715) (Yuxiao)
  S11: Part II (Training-Free) Results 2/2 — 5/5 Unanimous Stability, Center Gains & Docker Verification (Yuxiao)
  S12: Summary, Division of Work & Q&A (Both)
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.oxml.xmlchemy import OxmlElement
from pptx.util import Inches, Pt

WORK = Path("/m2v_intern_v3/yeyuxiao/verl-omni-1130h3/codex/1212在润泽ckpt基础上继续构建")
REPO = WORK / "ELEC5690-Project"
FIG_DIR = REPO / "report" / "fig"
TEMPLATE_PPTX = WORK / "PQE_slides_Yuxiao.pptx"
OUT_PPTX = WORK / "ELEC5690_Group02_Final_Presentation.pptx"

# ---------------------------------------------------------------------------
# Color Palette (Harmonized with HKUST ECE Purple-Gold Master + CVPR Figures)
# ---------------------------------------------------------------------------
HKUST_PURPLE = RGBColor(0x5E, 0x25, 0x6F)
HKUST_DARK = RGBColor(0x3B, 0x16, 0x4A)
NAVY = RGBColor(0x1E, 0x3A, 0x8A)
BLUE = RGBColor(0x25, 0x63, 0xEB)
TEAL = RGBColor(0x0D, 0x94, 0x88)
GREEN = RGBColor(0x05, 0x96, 0x69)
GREEN_DARK = RGBColor(0x06, 0x5F, 0x46)
ORANGE = RGBColor(0xC2, 0x41, 0x0C)
RED = RGBColor(0xB9, 0x1C, 0x1C)
SLATE_DARK = RGBColor(0x1E, 0x29, 0x3B)
SLATE = RGBColor(0x47, 0x55, 0x69)
SLATE_MUTED = RGBColor(0x64, 0x74, 0x8B)
BORDER_LIGHT = RGBColor(0xCB, 0xD5, 0xE1)

BG_CARD = RGBColor(0xF8, 0xFA, 0xFC)
BG_BLUE = RGBColor(0xEF, 0xF6, 0xFF)
BG_TEAL = RGBColor(0xF0, 0xFD, 0xFA)
BG_PURPLE = RGBColor(0xFA, 0xF5, 0xFF)
BG_AMBER = RGBColor(0xFF, 0xF7, 0xED)
BG_RED = RGBColor(0xFE, 0xF2, 0xF2)
BG_GREEN = RGBColor(0xEC, 0xFD, 0xF5)
ROW_BEST = RGBColor(0xDC, 0xFC, 0xE7)
ROW_HL = RGBColor(0xE0, 0xF2, 0xFE)
ROW_ALT = RGBColor(0xF8, 0xFA, 0xFC)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)

FONT = "Arial"
TOTAL_SLIDES = 12


def extract_master_bg(template_path: Path) -> bytes:
    """Extract the official HKUST ECE master background image from PQE_slides_Yuxiao.pptx."""
    src = Presentation(str(template_path))
    for m in src.slide_masters:
        for sh in list(m.shapes):
            if sh.shape_type == 13:  # PICTURE
                return sh.image.blob
    raise RuntimeError(f"Master background picture not found in {template_path}")


def init_presentation(master_bg_blob: bytes) -> Presentation:
    """Create a clean 10.0 x 7.5 in presentation using the HKUST ECE master background."""
    prs = Presentation()
    prs.slide_width = Inches(10.0)
    prs.slide_height = Inches(7.5)
    prs._hkust_bg_blob = master_bg_blob  # type: ignore[attr-defined]
    return prs


def add_blank_slide(prs: Presentation):
    blank_layout = prs.slide_layouts[6]
    slide = prs.slides.add_slide(blank_layout)
    # Place HKUST ECE background at the bottom of the slide z-order (blob is SHA-1 deduplicated in ppt/media)
    pic = slide.shapes.add_picture(
        io.BytesIO(prs._hkust_bg_blob),  # type: ignore[attr-defined]
        Inches(0.0), Inches(0.0), width=Inches(10.0), height=Inches(7.48),
    )
    sp_tree = slide.shapes._spTree
    sp_tree.remove(pic._element)
    sp_tree.insert(2, pic._element)
    return slide


def set_notes(slide, text: str) -> None:
    notes_slide = slide.notes_slide
    tf = notes_slide.notes_text_frame
    tf.text = text.strip()


def add_rect(
    slide,
    x: float,
    y: float,
    w: float,
    h: float,
    fill: Optional[RGBColor] = None,
    border: Optional[RGBColor] = None,
    border_pt: float = 0.85,
    rounded: bool = True,
    radius: float = 0.05,
):
    shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
    sh = slide.shapes.add_shape(shape_type, Inches(x), Inches(y), Inches(w), Inches(h))
    if rounded:
        try:
            sh.adjustments[0] = radius
        except Exception:
            pass
    if fill is not None:
        sh.fill.solid()
        sh.fill.fore_color.rgb = fill
    else:
        sh.fill.background()
    if border is not None:
        sh.line.color.rgb = border
        sh.line.width = Pt(border_pt)
    else:
        sh.line.fill.background()
    sh.shadow.inherit = False
    return sh


def add_textbox(
    slide,
    x: float,
    y: float,
    w: float,
    h: float,
    text: str = "",
    size: float = 11.0,
    bold: bool = False,
    italic: bool = False,
    color: RGBColor = SLATE_DARK,
    align: PP_ALIGN = PP_ALIGN.LEFT,
    valign: MSO_ANCHOR = MSO_ANCHOR.TOP,
    margin: Tuple[float, float, float, float] = (0.03, 0.03, 0.03, 0.03),
):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = valign
    tf.margin_left, tf.margin_right, tf.margin_top, tf.margin_bottom = [Inches(m) for m in margin]
    if text:
        p = tf.paragraphs[0]
        p.alignment = align
        r = p.add_run()
        r.text = text
        r.font.name = FONT
        r.font.size = Pt(size)
        r.font.bold = bold
        r.font.italic = italic
        r.font.color.rgb = color
    return tb


def add_bullets(
    slide,
    x: float,
    y: float,
    w: float,
    h: float,
    items: Sequence[Tuple[str, str]],
    size: float = 10.5,
    lead_color: RGBColor = SLATE_DARK,
    body_color: RGBColor = SLATE_DARK,
    bullet_char: str = "▪ ",
    space_after: float = 4.0,
    line_spacing: float = 1.12,
):
    """Add crisp bold-lead bullet items without verbose wrapping."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.04)
    tf.margin_right = Inches(0.04)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)
    for idx, (lead, body) in enumerate(items):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.space_after = Pt(space_after)
        p.line_spacing = line_spacing
        if bullet_char:
            rb = p.add_run()
            rb.text = bullet_char
            rb.font.name = FONT
            rb.font.size = Pt(size)
            rb.font.bold = True
            rb.font.color.rgb = lead_color
        if lead:
            rl = p.add_run()
            rl.text = lead
            rl.font.name = FONT
            rl.font.size = Pt(size)
            rl.font.bold = True
            rl.font.color.rgb = lead_color
        if body:
            rt = p.add_run()
            rt.text = body
            rt.font.name = FONT
            rt.font.size = Pt(size)
            rt.font.bold = False
            rt.font.color.rgb = body_color
    return tb


def add_card(
    slide,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    items: Sequence[Tuple[str, str]],
    accent: RGBColor = NAVY,
    bg: RGBColor = BG_CARD,
    title_size: float = 11.5,
    body_size: float = 10.0,
    space_after: float = 3.5,
):
    """Draw a sleek academic card with top accent bar, header, and crisp bullets."""
    add_rect(slide, x, y, w, h, fill=bg, border=BORDER_LIGHT, border_pt=0.75, rounded=True, radius=0.04)
    # Left or top thin accent strip
    add_rect(slide, x, y, w, 0.06, fill=accent, border=None, rounded=False)
    add_textbox(
        slide, x + 0.10, y + 0.10, w - 0.20, 0.28,
        text=title, size=title_size, bold=True, color=accent,
        margin=(0.0, 0.0, 0.0, 0.0),
    )
    add_bullets(
        slide, x + 0.08, y + 0.39, w - 0.16, h - 0.44,
        items=items, size=body_size, lead_color=SLATE_DARK, body_color=SLATE_DARK,
        space_after=space_after,
    )


def add_header_footer(
    slide,
    title: str,
    badge_text: str,
    badge_color: RGBColor,
    slide_num: int,
    subtitle: Optional[str] = None,
) -> None:
    """Apply consistent HKUST ECE title bar, speaker/section pill, hairline, and footer."""
    # Section pill badge on top-right just below the purple-gold ECE banner
    pill_w = min(2.75, max(1.85, len(badge_text) * 0.085 + 0.35))
    pill_x = 9.60 - pill_w
    pill = add_rect(slide, pill_x, 1.24, pill_w, 0.28, fill=badge_color, border=None, rounded=True, radius=0.45)
    tf = pill.text_frame
    tf.word_wrap = False
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = tf.margin_right = Inches(0.06)
    tf.margin_top = tf.margin_bottom = Inches(0.0)
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = badge_text
    r.font.name = FONT
    r.font.size = Pt(9.0)
    r.font.bold = True
    r.font.color.rgb = WHITE

    # Slide title
    title_w = pill_x - 0.50
    add_textbox(
        slide, 0.42, 1.19, title_w, 0.38,
        text=title, size=18.5, bold=True, color=HKUST_DARK,
        valign=MSO_ANCHOR.MIDDLE, margin=(0.0, 0.0, 0.0, 0.0),
    )
    if subtitle:
        add_textbox(
            slide, 0.42, 1.56, 9.16, 0.22,
            text=subtitle, size=9.5, italic=True, color=SLATE_MUTED,
            margin=(0.0, 0.0, 0.0, 0.0),
        )
        line_y = 1.79
    else:
        line_y = 1.62

    # Crisp thin divider line
    add_rect(slide, 0.42, line_y, 9.18, 0.02, fill=HKUST_PURPLE, border=None, rounded=False)

    # Subtle bottom footer
    add_rect(slide, 0.42, 7.12, 9.18, 0.012, fill=BORDER_LIGHT, border=None, rounded=False)
    add_textbox(
        slide, 0.42, 7.16, 7.5, 0.24,
        text="HKUST ELEC5690-26fall · Group02 (Runze Liu & Yuxiao Ye) · TriALS Task 1 Venous-Phase Liver Lesion Segmentation",
        size=8.2, color=SLATE_MUTED, margin=(0.0, 0.0, 0.0, 0.0),
    )
    add_textbox(
        slide, 8.60, 7.16, 1.00, 0.24,
        text=f"{slide_num} / {TOTAL_SLIDES}",
        size=8.8, bold=True, color=HKUST_PURPLE, align=PP_ALIGN.RIGHT,
        margin=(0.0, 0.0, 0.0, 0.0),
    )


def add_picture_fit(
    slide,
    img_path: Path | io.BytesIO,
    x: float,
    y: float,
    max_w: float,
    max_h: float,
    center: bool = True,
    border: Optional[RGBColor] = None,
):
    """Place an image preserving its EXACT native aspect ratio inside (max_w, max_h)."""
    if isinstance(img_path, Path):
        with Image.open(img_path) as im:
            iw, ih = im.size
        src = str(img_path)
    else:
        pos = img_path.tell()
        with Image.open(img_path) as im:
            iw, ih = im.size
        img_path.seek(pos)
        src = img_path

    scale = min(max_w / iw, max_h / ih)
    w = iw * scale
    h = ih * scale
    px = x + (max_w - w) / 2.0 if center else x
    py = y + (max_h - h) / 2.0 if center else y
    if border is not None:
        add_rect(slide, px - 0.03, py - 0.03, w + 0.06, h + 0.06, fill=WHITE, border=border, border_pt=0.75, rounded=False)
    return slide.shapes.add_picture(src, Inches(px), Inches(py), width=Inches(w), height=Inches(h))


def set_cell_border(cell, color_hex: str = "CBD5E1", sz: str = "6350") -> None:
    """Set thin clean horizontal borders on a table cell."""
    tcPr = cell._tc.get_or_add_tcPr()
    for edge in ("lnL", "lnR", "lnT", "lnB"):
        old = tcPr.find(qn(f"a:{edge}"))
        if old is not None:
            tcPr.remove(old)
    for edge in ("lnT", "lnB"):
        ln = OxmlElement(f"a:{edge}")
        ln.set("w", sz)
        ln.set("cap", "flat")
        ln.set("cmpd", "sng")
        ln.set("algn", "ctr")
        solidFill = OxmlElement("a:solidFill")
        srgbClr = OxmlElement("a:srgbClr")
        srgbClr.set("val", color_hex)
        solidFill.append(srgbClr)
        ln.append(solidFill)
        tcPr.append(ln)
    for edge in ("lnL", "lnR"):
        ln = OxmlElement(f"a:{edge}")
        noFill = OxmlElement("a:noFill")
        ln.append(noFill)
        tcPr.append(ln)


def add_styled_table(
    slide,
    x: float,
    y: float,
    w: float,
    h: float,
    headers: Sequence[str],
    rows: Sequence[Sequence[str]],
    col_widths: Sequence[float],
    header_fill: RGBColor = NAVY,
    highlight_rows: Optional[dict[int, RGBColor]] = None,
    bold_rows: Optional[set[int]] = None,
    font_size: float = 9.0,
    header_size: float = 9.2,
    left_cols: set[int] = frozenset({0}),
):
    """Add a clean publication-grade data table matching CVPR booktabs styling."""
    highlight_rows = highlight_rows or {}
    bold_rows = bold_rows or set()
    n_rows = len(rows) + 1
    n_cols = len(headers)
    tbl_shape = slide.shapes.add_table(n_rows, n_cols, Inches(x), Inches(y), Inches(w), Inches(h))
    tbl = tbl_shape.table

    total_cw = sum(col_widths)
    for ci, cw in enumerate(col_widths):
        tbl.columns[ci].width = Inches(w * cw / total_cw)

    # Header row
    for ci, htxt in enumerate(headers):
        cell = tbl.cell(0, ci)
        cell.fill.solid()
        cell.fill.fore_color.rgb = header_fill
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        cell.margin_left = cell.margin_right = Inches(0.05)
        cell.margin_top = cell.margin_bottom = Inches(0.03)
        set_cell_border(cell, "1E293B", "12700")
        p = cell.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.LEFT if ci in left_cols else PP_ALIGN.CENTER
        r = p.add_run()
        r.text = htxt
        r.font.name = FONT
        r.font.size = Pt(header_size)
        r.font.bold = True
        r.font.color.rgb = WHITE

    # Data rows
    for ri, row in enumerate(rows):
        bg = highlight_rows.get(ri, ROW_ALT if ri % 2 == 1 else WHITE)
        is_bold = ri in bold_rows
        for ci, val in enumerate(row):
            cell = tbl.cell(ri + 1, ci)
            cell.fill.solid()
            cell.fill.fore_color.rgb = bg
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.margin_left = cell.margin_right = Inches(0.05)
            cell.margin_top = cell.margin_bottom = Inches(0.025)
            set_cell_border(cell, "CBD5E1", "6350")
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if ci in left_cols else PP_ALIGN.CENTER
            r = p.add_run()
            r.text = str(val)
            r.font.name = FONT
            r.font.size = Pt(font_size)
            r.font.bold = is_bold or (ri in highlight_rows and ci in (0, len(row) - 1, len(row) - 2))
            r.font.color.rgb = GREEN_DARK if (ri in highlight_rows and bg == ROW_BEST) else SLATE_DARK
    return tbl_shape


def crop_png_to_bytes(img_path: Path, x0_frac: float, x1_frac: float, y0_frac: float = 0.0, y1_frac: float = 1.0) -> io.BytesIO:
    with Image.open(img_path) as im:
        w, h = im.size
        cropped = im.crop((int(w * x0_frac), int(h * y0_frac), int(w * x1_frac), int(h * y1_frac)))
        buf = io.BytesIO()
        cropped.save(buf, format="PNG")
        buf.seek(0)
        return buf


def build_deck() -> None:
    master_bg = extract_master_bg(TEMPLATE_PPTX)
    prs = init_presentation(master_bg)

    # =========================================================================
    # SLIDE 1: TITLE SLIDE (COVER + TWO-STAGE ROADMAP)
    # =========================================================================
    s1 = add_blank_slide(prs)
    add_rect(s1, 0.45, 1.32, 3.15, 0.30, fill=HKUST_PURPLE, border=None, rounded=True, radius=0.45)
    add_textbox(
        s1, 0.45, 1.32, 3.15, 0.30,
        text="ELEC5690-26fall Final Project · Group02",
        size=10.5, bold=True, color=WHITE, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE,
    )

    add_textbox(
        s1, 0.45, 1.72, 9.10, 1.05,
        text="Metric-Aligned Multi-Scale Dual-Representation 3D Segmentation\nfor Multi-Center Venous-Phase Liver Lesions",
        size=21.5, bold=True, color=HKUST_DARK, margin=(0.0, 0.0, 0.0, 0.0),
    )
    add_textbox(
        s1, 0.45, 2.75, 9.10, 0.38,
        text="Runze Liu (Part I · From-Scratch Training)   &   Yuxiao Ye (Part II · Training-Free Enhancement)",
        size=13.0, bold=True, color=NAVY, margin=(0.0, 0.0, 0.0, 0.0),
    )
    add_textbox(
        s1, 0.45, 3.12, 9.10, 0.28,
        text="Department of Electronic & Computer Engineering, HKUST   |   TriALS Task 1 (Portal-Venous CT Only)   |   Dec 15, 2026",
        size=10.2, color=SLATE, margin=(0.0, 0.0, 0.0, 0.0),
    )

    # Full-width clean Figure 1 pipeline preview
    add_picture_fit(s1, FIG_DIR / "fig1_pipeline.png", 0.42, 3.50, 9.16, 2.86, border=BORDER_LIGHT)

    # Bottom KPI highlight strip (3 crisp pills)
    kpis = [
        ("Baseline (B1 raw)", "0.4919 Mean6", "Dice/c 0.5174 · P.5 0.2005", SLATE, BG_CARD),
        ("Part I · From-Scratch Train", "0.6546 Mean6 (+16.3%)", "Dice/c 0.6408 · P.5 0.6069 · p=2.8e-5", NAVY, BG_BLUE),
        ("Part II · + Training-Free V5", "0.6715 Mean6 (+18.0%)", "All 6 official metrics ↑ · 5/5 unanimous", TEAL, BG_TEAL),
    ]
    for ki, (k_lbl, k_val, k_sub, k_col, k_bg) in enumerate(kpis):
        kx = 0.42 + ki * 3.12
        add_rect(s1, kx, 6.46, 2.92, 0.80, fill=k_bg, border=k_col, border_pt=1.1, rounded=True, radius=0.08)
        add_textbox(s1, kx + 0.10, 6.50, 2.72, 0.20, text=k_lbl, size=8.8, bold=True, color=k_col, margin=(0, 0, 0, 0))
        add_textbox(s1, kx + 0.10, 6.70, 2.72, 0.26, text=k_val, size=12.5, bold=True, color=SLATE_DARK, margin=(0, 0, 0, 0))
        add_textbox(s1, kx + 0.10, 6.97, 2.72, 0.20, text=k_sub, size=8.2, color=SLATE, margin=(0, 0, 0, 0))

    set_notes(
        s1,
        "Hello everyone, we are Group 02 (Runze Liu and Yuxiao Ye). Today we present our two-stage 3D venous-phase liver lesion "
        "segmentation system for TriALS Task 1. Runze will first cover the background and our pure from-scratch training branch "
        "(lifting Mean6 from 0.4919 to 0.6546), and I will then present our strictly training-free dual-paradigm decoding stage "
        "that further raises all six official metrics simultaneously to 0.6715.",
    )

    # =========================================================================
    # SLIDE 2: BACKGROUND & 80-SCAN DATA AUDIT (1 slide, Runze)
    # =========================================================================
    s2 = add_blank_slide(prs)
    add_header_footer(
        s2,
        title="Background & 80-Scan Multi-Center Data Audit",
        badge_text="Background · Runze",
        badge_color=HKUST_PURPLE,
        slide_num=2,
        subtitle="TriALS Task 1: 80 public portal-venous CT scans (Egypt 60, China 20), ranked by mean rank across 6 official 6-connected metrics.",
    )

    # Top row: 4 compact challenge cards across full width
    challenges = [
        ("1. Metric–Loss Mismatch", NAVY, BG_BLUE,
         "4/6 metrics score 6-connected component precision & recall (IoU>0.5 / >0). A 2-voxel speckle penalizes precision as heavily as an entire tumor."),
        ("2. 22× Volume Shift & Dust", ORANGE, BG_AMBER,
         "183 lesions span 7 orders of magnitude; China median volume is 22× Egypt. 7 single-slice Chinese fragments (<2 mm³) corrupt naive weighting."),
        ("3. 2.3× Axial FOV & HU Shift", HKUST_PURPLE, BG_PURPLE,
         "Egypt scans average 623 slices vs. China 271 slices; padding <−2000 HU & metal >+13000 HU. A 128³ patch sees ~1% of an Egyptian scan."),
        ("4. Empty Venous-Phase Cliff", RED, BG_RED,
         "6/60 Egyptian scans have 0 lesion voxels (empty→empty Dice=1.0). A single stray voxel collapses case Dice from 1.0 → 0.0 and adds an FP."),
    ]
    for ci, (ctitle, ccol, cbg, cbody) in enumerate(challenges):
        cx = 0.42 + ci * 2.32
        add_rect(s2, cx, 1.88, 2.22, 1.86, fill=cbg, border=BORDER_LIGHT, border_pt=0.75, rounded=True, radius=0.05)
        add_rect(s2, cx, 1.88, 2.22, 0.06, fill=ccol, border=None, rounded=False)
        add_textbox(s2, cx + 0.08, 1.98, 2.06, 0.30, text=ctitle, size=10.3, bold=True, color=ccol, margin=(0, 0, 0, 0))
        add_textbox(s2, cx + 0.08, 2.30, 2.06, 1.38, text=cbody, size=9.2, color=SLATE_DARK, margin=(0, 0, 0, 0))

    # Bottom full-width high-res Figure 2 (aspect 3.02:1 -> 9.16 x 3.03 in!)
    add_picture_fit(s2, FIG_DIR / "fig2_dataset_audit.png", 0.42, 3.86, 9.16, 3.10, border=BORDER_LIGHT)

    set_notes(
        s2,
        "[~30s] Before training, our read-only audit of all 80 venous CT scans and the official evaluate.py identified four coupled "
        "failure modes: (1) 4 of 6 official metrics score 6-connected precision/recall, punishing tiny speckles; (2) a 22x cross-center "
        "volume gap plus 7 sub-2mm³ annotation fragments; (3) a 2.3x axial FOV disparity between Egypt (623 slices) and China (271 slices); "
        "and (4) 6 empty Egyptian scans where a single false voxel drops case Dice from 1 to 0. Note we also fixed the official Docker starter's ret==2 bug.",
    )

    # =========================================================================
    # SLIDE 3: PART I (TRAIN) METHOD 1/2 — DUAL-STREAM & INSTANCE TRAINING
    # =========================================================================
    s3 = add_blank_slide(prs)
    add_header_footer(
        s3,
        title="Part I (Train): Dual CT Streams & Instance-Aware Training",
        badge_text="Part I · Train (Runze)",
        badge_color=NAVY,
        slide_num=3,
        subtitle="Pure from-scratch training strictly on the 80 venous scans — addressing contrast, OOD HU shift, and tiny-lesion starvation.",
    )

    # 3 crisp side-by-side method pillars
    add_card(
        s3, 0.42, 1.92, 2.94, 4.18,
        title="1. Dual CT Representations + OOD Aug",
        accent=NAVY, bg=BG_BLUE, title_size=11.2, body_size=9.8,
        items=[
            ("Raw HU Stream (D501): ", "Foreground-clipped CTNormalization (z-score) — preserves linear HU and stabilizes unseen-scanner OOD drift."),
            ("Multi-Window Stream (D502): ", "3 radiologist windows scaled to [0,1] via noNorm (zero fold leakage):"),
            ("  • Liver narrow: ", "[−20, 180] HU (hypodense)"),
            ("  • Soft tissue: ", "[−160, 240] HU"),
            ("  • Broad portal: ", "[−300, 500] HU"),
            ("CT Physics OOD Aug: ", "Random bolus gain/offset, quantum noise, and anisotropic axial blur."),
        ],
    )

    add_card(
        s3, 3.53, 1.92, 2.94, 4.18,
        title="2. Dust-Filtered Instance Sampling",
        accent=TEAL, bg=BG_TEAL, title_size=11.2, body_size=9.8,
        items=[
            ("Problem: ", "Uniform foreground sampling gives a 500 mL Chinese mass ~10,000× more updates than a tiny Egyptian metastasis."),
            ("Dust Filter: ", "Discard 6-connected components <10 mm³ (excludes all 7 Chinese single-slice dust fragments; keeps smallest true 14.4 mm³ lesion)."),
            ("Inverse-√Vol Weighting: ", "w_i = clip(√(V_med / V_i), 1/3, 3) with lazy bbox caching."),
            ("Zero Overhead: ", "Same epoch runtime as vanilla nnU-Net, stabilizing Egypt Dice."),
        ],
    )

    add_card(
        s3, 6.64, 1.92, 2.94, 4.18,
        title="3. ROI-Scoped Convex Blob Loss",
        accent=ORANGE, bg=BG_AMBER, title_size=11.2, body_size=9.8,
        items=[
            ("Local Parenchyma Shell: ", "Per-instance Soft Dice + BCE inside tight bbox + 6-voxel margin (excluding other lesions) → >20× gradient boost for small tumors."),
            ("Convex Normalization: ", "L_convex(w) = (1 − w)·L_global + w·L_blob (w=0.25 Raw, w=0.50 MW)."),
            ("Key Negative Finding: ", "Unnormalized additive (L_global + w·L_blob) inflates positive-patch gradients 1.5×, causing −6% to −10% FP collapse."),
        ],
    )

    # Clean bottom summary equation banner
    add_rect(s3, 0.42, 6.24, 9.16, 0.72, fill=BG_PURPLE, border=HKUST_PURPLE, border_pt=0.9, rounded=True, radius=0.08)
    add_textbox(
        s3, 0.56, 6.30, 8.88, 0.60,
        text="Takeaway:  Dual representations hedge subtle hepatic contrast (MW) against cross-scanner HU shift (Raw), while dust-filtered sampling + convex local-shell Blob Loss lift sub-100 mm³ Fold-0 recall from 0/5 → 5/5 without inflating false positives.",
        size=10.0, bold=True, color=HKUST_DARK, valign=MSO_ANCHOR.MIDDLE,
    )

    set_notes(
        s3,
        "[~30s] Moving to Part I, our pure from-scratch training pipeline rests on three targeted designs: "
        "First, dual CT streams — Raw HU with foreground z-scoring for scanner stability, paired with 3-channel radiologist multi-window CT "
        "under physics OOD augmentation. Second, dust-filtered inverse-square-root instance sampling excluding sub-10mm³ dust with zero runtime overhead. "
        "Third, an ROI-scoped convex local-shell Blob Loss — crucially, convex weighting avoids the 1.5x gradient inflation we diagnosed in additive Blob Loss.",
    )

    # =========================================================================
    # SLIDE 4: PART I (TRAIN) METHOD 2/2 — BACKBONES & HYSTERESIS V3
    # =========================================================================
    s4 = add_blank_slide(prs)
    add_header_footer(
        s4,
        title="Part I (Train): Multi-Scale Backbones & Memoized 3D Hysteresis v3",
        badge_text="Part I · Train (Runze)",
        badge_color=NAVY,
        slide_num=4,
        subtitle="Scaling 3D field-of-view purely from scratch + leak-free component-memoized post-processing.",
    )

    add_card(
        s4, 0.42, 1.92, 4.46, 5.02,
        title="Multi-Scale From-Scratch Backbones (nnU-Net v2)",
        accent=NAVY, bg=BG_BLUE, title_size=11.5, body_size=10.0, space_after=4.5,
        items=[
            ("Large-FOV ResEnc-L (500ep, 5-Fold): ", "Tripled 3D context — 192³ on Raw HU (M5L_raw_500) & 224×160×192 on Multi-Window (M5L_mw_500); slashes raw extra-hepatic FPs 64 → 26."),
            ("Complementary ResEnc-M (250ep, 5-Fold): ", "128³ multi-window specialist (M3) adding local multi-scale diversity."),
            ("Native Global-FOV C1_LowRes (5-Fold): ", "Whole-abdomen 3d_lowres encoder learning implicit liver boundaries without external masks (#1 single-model raw precision)."),
            ("Controlled Negative Controls (Fold 0): ", "ResEnc-XL (224×256×224) overfits 64-scan folds (−5% Mean6); TopK-10% CE hurts recall — both cleanly pruned."),
            ("Champion 3-Model Fusion (Champ3): ", "Arithmetic mean of L500-Raw + L500-MW + M3 (15 folds total)."),
        ],
    )

    add_card(
        s4, 5.10, 1.92, 4.48, 5.02,
        title="Exact Memoized Nested-CV 3D Hysteresis v3",
        accent=HKUST_PURPLE, bg=BG_PURPLE, title_size=11.5, body_size=10.0, space_after=4.5,
        items=[
            ("Seed–Grow Decoupling: ", "High seed threshold τ_seed=0.60 rejects speckles while low growth τ_grow=0.15 preserves full lesion contours (IoU>0.5)."),
            ("3D Topology & Floor Rules: ", "1-voxel 3D closing bridges diagonal rim cracks; 3D hole filling; V_min=80 mm³; giant-mass relative noise floor ρ=0.003."),
            ("Rescue-Bypass Fix (v1→v3): ", "Disabling v1's τ_rescue=0.85 bypass (which admitted 2-voxel spikes) immediately doubled single-model strict precision."),
            ("~800× Exact Memoization: ", "Caching exact official detect_lesions by unique component subset K enables exhaustive 649-config outer 5-Fold Nested CV in <2 min (zero leakage)."),
            ("Comparison Baseline: ", "Also evaluated a pure-physics L2 CC reranker (6/6 empty scans, higher precision, lower recall)."),
        ],
    )

    set_notes(
        s4,
        "[~30s] On architectures, we scaled residual encoders to large-FOV ResEnc-L at 500 epochs on both Raw HU and Multi-Window streams, "
        "complemented by 128³ ResEnc-M and a native whole-abdomen 3d_lowres model, while controlled ablations cleanly pruned ResEnc-XL and TopK-10%. "
        "For decoding, our 3D Hysteresis v3 decouples seed confidence (0.60) from contour growth (0.15) with 1-voxel closing and giant-mass noise filtering. "
        "By memoizing exact official detect_lesions calls per unique component subset, we run leak-free 5-fold Nested CV ~800x faster.",
    )

    # =========================================================================
    # SLIDE 5: PART I RESULTS 1/3 — 80-CASE 5-FOLD LEADERBOARD (FIG 3 + TAB 1)
    # =========================================================================
    s5 = add_blank_slide(prs)
    add_header_footer(
        s5,
        title="Part I Results: 80-Case Strict 5-Fold OOF Progression",
        badge_text="Part I · Results (Runze)",
        badge_color=NAVY,
        slide_num=5,
        subtitle="7 complete 5-fold models & 74 evaluated runs — all verified by unmodified official evaluate.py under strict Nested CV.",
    )

    # Top: High-res Figure 3 (aspect 2.967 -> 8.10 x 2.73 in)
    add_picture_fit(s5, FIG_DIR / "fig3_ablation_ladder.png", 0.42, 1.84, 9.16, 2.52, border=BORDER_LIGHT)

    # Bottom: Compact Table 1 (8 key rows from PDF Table 1)
    t1_headers = ["Model / Ensemble (80-Case 5-Fold OOF)", "Post", "Dice/c", "LesDice", "Prec.5", "Prec0", "Rec.5", "Rec0", "Mean6", "Emp."]
    t1_rows = [
        ["B1 (ResEnc-M, Raw HU, 250ep)", "raw", "0.5174", "0.8027", "0.2005", "0.2834", "0.4754", "0.6721", "0.4919", "1/6"],
        ["M3 (ResEnc-M, MW+Blob 0.5, 250ep)", "Hyst v3", "0.5548", "0.8170", "0.4368", "0.6158", "0.4536", "0.6393", "0.5862", "2/6"],
        ["C1_LowRes (Global FOV Raw, 250ep)", "Hyst v3", "0.5801", "0.8149", "0.5755", "0.7986", "0.4372", "0.6066", "0.6355", "5/6"],
        ["M5L_raw (250ep) + Pure CC Reranker", "rerank", "0.6112", "0.8319", "0.6134", "0.8235", "0.3989", "0.5355", "0.6357", "6/6"],
        ["M5L_mw_500 (ResEnc-L, MW, 500ep)", "Hyst v3", "0.6118", "0.8143", "0.5092", "0.6994", "0.4536", "0.6230", "0.6185", "5/6"],
        ["M5L_raw_500 (ResEnc-L, Raw, 500ep)", "Hyst v3", "0.6006", "0.8149", "0.5667", "0.7733", "0.4645", "0.6339", "0.6423", "5/6"],
        ["ENS(LowRes + L500 + MW500 + M3)", "Hyst v3", "0.6305", "0.8191", "0.6103", "0.7868", "0.4536", "0.5847", "0.6475", "6/6"],
        ["ENS(L500 + MW500 + M3) [Champ3]", "Hyst v3", "0.6408", "0.8143", "0.6069", "0.7724", "0.4809", "0.6120", "0.6546", "5/6"],
    ]
    add_styled_table(
        s5, 0.42, 4.44, 9.16, 2.34,
        headers=t1_headers, rows=t1_rows,
        col_widths=[3.15, 0.72, 0.68, 0.68, 0.68, 0.68, 0.65, 0.65, 0.70, 0.57],
        header_fill=NAVY,
        highlight_rows={6: ROW_HL, 7: ROW_BEST},
        bold_rows={7},
        font_size=8.4, header_size=8.5, left_cols={0, 1},
    )
    add_textbox(
        s5, 0.42, 6.82, 9.16, 0.26,
        text="Paired vs. B1 raw:  ΔDice/c = +0.1235  (95% bootstrap CI [+0.0639, +0.1867], 55 wins / 20 losses, Wilcoxon p = 2.8×10⁻⁵).",
        size=8.8, bold=True, color=NAVY, align=PP_ALIGN.CENTER, margin=(0, 0, 0, 0),
    )

    set_notes(
        s5,
        "[~35s] Here are the full 80-case strict 5-fold OOF results verified by unmodified evaluate.py. "
        "Scaling to large-FOV ResEnc-L at 500 epochs steadily lifts Mean6 from 0.4919 (B1 raw) to 0.6423 for a single raw-HU model. "
        "Native C1_LowRes achieves 5/6 empty scans on its own and 6/6 in the 4-model ensemble. "
        "Our 3-model Champion (L500-Raw + L500-MW + M3) hits 0.6408 case Dice and 0.6546 Mean6 — a +12.35% case Dice jump with Wilcoxon p = 2.8e-5.",
    )

    # =========================================================================
    # SLIDE 6: PART I RESULTS 2/3 — PR PARETO FRONTIER & FOLD-0 ABLATIONS
    # =========================================================================
    s6 = add_blank_slide(prs)
    add_header_footer(
        s6,
        title="Part I Results: 74-Run PR Frontier & Controlled Fold-0 Ablations",
        badge_text="Part I · Results (Runze)",
        badge_color=NAVY,
        slide_num=6,
        subtitle="Every positive module validated on equal-budget Fold 0 (250ep); four negative experiments cleanly prevented wasted scaling.",
    )

    # Top-Left: Fig 4 (aspect 2.474 -> 5.45 x 2.20 in)
    add_picture_fit(s6, FIG_DIR / "fig4_pr_pareto.png", 0.42, 1.88, 5.48, 2.30, border=BORDER_LIGHT)

    # Top-Right: Crisp negative findings & Pareto takeaway card
    add_card(
        s6, 6.02, 1.88, 3.56, 2.30,
        title="Key Ablation & Negative Findings",
        accent=ORANGE, bg=BG_AMBER, title_size=10.8, body_size=9.1, space_after=3.0,
        items=[
            ("Additive Blob (Neg.): ", "−6% Dice/c & −10% Mean6 due to 1.5× pos-patch grad inflation."),
            ("Rescue Bypass (Fix): ", "Disabling v1's τ_resc=0.85 doubled single-model strict precision."),
            ("ResEnc-XL & TopK-10%: ", "Peak LesDice (0.838) but overfits 64-scan folds (misses all <100 mm³)."),
            ("PR Frontier: ", "Hyst v3 + Multi-Scale dominates raw argmax & beats reranker on balance."),
        ],
    )

    # Bottom: Full-width clean Table 2 (Fold-0 single-factor & negative ablations)
    t2_headers = ["Fold-0 Model (250ep, 16 scans, 30 lesions)", "Post", "Dice/c", "LesDice", "Prec.5", "Rec.5", "Mean6", "T-29 (Emp)"]
    t2_rows = [
        ["B0 (PlainConv, Raw 128³)", "raw", "0.3965", "0.8127", "0.1529", "0.4333", "0.4496", "0.0"],
        ["B1 (ResEnc-M, Raw 128³)", "raw", "0.4618", "0.7940", "0.1705", "0.5000", "0.4775", "0.0"],
        ["M3 (+MW + OOD + Inv-√Vol + Convex Blob 0.50)", "Hyst v2", "0.5352", "0.8071", "0.4250", "0.5667", "0.5737", "0.0"],
        ["M5L_add (ResEnc-L MW + Additive Blob, Neg.)", "Hyst v2", "0.4844", "0.8272", "0.3947", "0.5000", "0.5367", "0.0"],
        ["M5L_b05 (ResEnc-L MW + Convex Blob 0.50)", "Hyst v2", "0.5494", "0.8183", "0.6538", "0.5667", "0.6348", "0.0"],
        ["M5L_raw_b025 (ResEnc-L Raw + Convex Blob 0.25)", "Hyst v2", "0.6304", "0.8250", "0.5769", "0.5000", "0.6374", "1.0"],
        ["M5L_raw_topk10 (TopK-10% Hard Neg., Neg.)", "Hyst v3", "0.5198", "0.8330", "0.4815", "0.4333", "0.5773", "0.0"],
        ["ResEnc-XL (224×256×224 Capacity, Neg.)", "Hyst v3", "0.5335", "0.8376", "0.5000", "0.4667", "0.5853", "0.0"],
        ["ENS (5-Model Track-A Fold-0)", "Hyst v3", "0.6429", "0.8196", "0.6400", "0.5333", "0.6837", "1.0"],
    ]
    add_styled_table(
        s6, 0.42, 4.30, 9.16, 2.70,
        headers=t2_headers, rows=t2_rows,
        col_widths=[3.60, 0.72, 0.72, 0.74, 0.72, 0.72, 0.76, 0.90],
        header_fill=NAVY,
        highlight_rows={3: BG_RED, 6: BG_RED, 7: BG_RED, 5: ROW_HL, 8: ROW_BEST},
        bold_rows={8},
        font_size=8.3, header_size=8.5, left_cols={0, 1},
    )

    set_notes(
        s6,
        "[~25s] Slide 6 shows our 74-run precision–recall frontier (Fig. 4) and equal-budget Fold-0 ablations (Table 2). "
        "Each positive component gives a clear step up — PlainConv to ResEnc-M to Convex Blob Loss to ResEnc-L — while red rows document "
        "clean negative controls: additive Blob Loss, TopK-10%, and ResEnc-XL all underperformed ResEnc-L with convex weighting.",
    )

    # =========================================================================
    # SLIDE 7: PART I RESULTS 3/3 — STRATIFIED & ZERO-SHOT LOCO OOD
    # =========================================================================
    s7 = add_blank_slide(prs)
    add_header_footer(
        s7,
        title="Part I Results: Center/Size Diagnostics & Zero-Shot LOCO OOD",
        badge_text="Part I · Results (Runze)",
        badge_color=NAVY,
        slide_num=7,
        subtitle="Joint Egypt & China gains in 5-Fold CV + zero-shot cross-hospital generalization (Train Egypt 60 → Test unseen China 20).",
    )

    # Row 1: Fig 5 (left, 5.55 x 1.88) + Compact Table 3 (right, 3.50)
    add_picture_fit(s7, FIG_DIR / "fig5_fp_anatomy_and_size.png", 0.42, 1.88, 5.52, 2.15, border=BORDER_LIGHT)
    add_textbox(s7, 6.06, 1.86, 3.52, 0.22, text="Table 3. Stratified 80-Case OOF (Center & Size)", size=9.2, bold=True, color=NAVY, margin=(0, 0, 0, 0))
    t3_headers = ["System", "CN D/P.5", "EG D/P.5", "<100", "≥10k"]
    t3_rows = [
        ["B1 raw", ".75/.15", ".44/.21", ".036", ".691"],
        ["M5L_mw", ".75/.39", ".55/.58", ".143", ".714"],
        ["MFOV 4m", ".78/.55", ".58/.70", ".000", ".738"],
        ["Champ3", ".81/.55", ".58/.67", ".000", ".762"],
    ]
    add_styled_table(
        s7, 6.06, 2.10, 3.52, 1.48,
        headers=t3_headers, rows=t3_rows,
        col_widths=[1.00, 0.72, 0.72, 0.54, 0.54],
        header_fill=NAVY, highlight_rows={3: ROW_BEST}, bold_rows={3},
        font_size=8.2, header_size=8.2, left_cols={0},
    )
    add_textbox(
        s7, 6.06, 3.62, 3.52, 0.44,
        text="Both hospitals jump sharply; remaining ceiling sits in <100 mm³ lesions (strict recall = 0.000 at V_min=80).",
        size=8.4, italic=True, color=SLATE, margin=(0, 0, 0, 0),
    )

    # Row 2: Fig 6 (left, 5.52 x 1.90) + Compact Table 4 LOCO (right, 3.52)
    add_picture_fit(s7, FIG_DIR / "fig6_loco_ood_reversal.png", 0.42, 4.22, 5.52, 2.15, border=BORDER_LIGHT)
    add_textbox(s7, 6.06, 4.20, 3.52, 0.22, text="Table 4. Zero-Shot LOCO (Egypt → Unseen China)", size=9.2, bold=True, color=HKUST_PURPLE, margin=(0, 0, 0, 0))
    t4_headers = ["LOCO Model", "Post", "Dice/c", "P.5", "R.5", "Mean6"]
    t4_rows = [
        ["LOCO B1", "ZS v2", ".505", ".134", ".344", ".423"],
        ["LOCO M5L_mw", "ZS v2", ".376", ".056", ".125", ".359"],
        ["LOCO M5L_raw", "raw", ".507", ".012", ".281", ".370"],
        ["LOCO M5L_raw", "ZS v3", ".517", ".316", ".375", ".500"],
    ]
    add_styled_table(
        s7, 6.06, 4.44, 3.52, 1.50,
        headers=t4_headers, rows=t4_rows,
        col_widths=[1.12, 0.50, 0.48, 0.46, 0.46, 0.50],
        header_fill=HKUST_PURPLE, highlight_rows={1: BG_RED, 3: ROW_BEST}, bold_rows={3},
        font_size=8.1, header_size=8.1, left_cols={0, 1},
    )
    add_textbox(
        s7, 6.06, 5.98, 3.52, 0.50,
        text="Key OOD Insight: Egypt-only Hyst v3 gives 25.7× P.5 surge; adaptive Raw HU resists unseen scanner drift far better than fixed MW.",
        size=8.4, bold=True, color=HKUST_DARK, margin=(0, 0, 0, 0),
    )

    # Transition callout strip to Part II
    add_rect(s7, 0.42, 6.56, 9.16, 0.46, fill=BG_TEAL, border=TEAL, border_pt=1.0, rounded=True, radius=0.10)
    add_textbox(
        s7, 0.55, 6.58, 8.90, 0.42,
        text="Hand-off to Part II (Yuxiao):  Can we push frozen Champ3 (0.6546) past 0.67+ with ZERO retraining — cutting residual extra-hepatic FPs & rescuing missed lesions?",
        size=9.6, bold=True, color=GREEN_DARK, valign=MSO_ANCHOR.MIDDLE,
    )

    set_notes(
        s7,
        "[~30s] Disaggregating by hospital and lesion size (top), Champ3 lifts China Dice to 0.814 and Egypt Dice to 0.583, while sub-100mm³ "
        "recall remains the main bottleneck. Under strict zero-shot LOCO (bottom, train Egypt only → test unseen China), transferring an Egypt-only "
        "Hysteresis v3 rule boosts strict precision 25.7x (0.012 → 0.316) and reveals that adaptive Raw HU generalizes much better than fixed windows. "
        "Now I'll hand over to Yuxiao for our training-free enhancement stage.",
    )

    # =========================================================================
    # SLIDE 8: PART II (TRAINING-FREE) METHOD 1/2 — RESIDUAL ERROR & SAFETY AUDIT
    # =========================================================================
    s8 = add_blank_slide(prs)
    add_header_footer(
        s8,
        title="Part II (Training-Free): Residual Error Audit & Anatomical Safety",
        badge_text="Part II · Training-Free (Yuxiao)",
        badge_color=TEAL,
        slide_num=8,
        subtitle="Built strictly atop frozen 01–03 checkpoints (exact 0.6546 reproduction, zero weight updates) — diagnosing remaining FPs & FNs.",
    )

    # Left: Residual Error Audit on Champ3 + Key insight
    add_card(
        s8, 0.42, 1.92, 4.42, 2.52,
        title="1. Residual Error Audit on Frozen Champ3 (0.6546)",
        accent=RED, bg=BG_RED, title_size=11.0, body_size=9.7, space_after=4.0,
        items=[
            ("Extra-Hepatic FPs: ", "5 / 28 (17.9%) of pure FPs (IoU=0) still lie outside the 1 mm liver (<20% liver overlap)."),
            ("Intra-Hepatic FPs: ", "6 / 23 intra-hepatic FPs score <0.15 under frozen AtlasNet (vs. only 9/117 TPs)."),
            ("Recoverable FNs: ", "24–28 / 68 missed GT lesions score ≥0.50–0.70 under frozen AtlasNet — strong complementary signal!"),
        ],
    )

    add_card(
        s8, 0.42, 4.58, 4.42, 2.38,
        title="2. Why Legacy 3 mm Liver Cropping Fails",
        accent=TEAL, bg=BG_TEAL, title_size=11.0, body_size=9.7, space_after=4.0,
        items=[
            ("3 mm WholeBody Liver (Unsafe): ", "5/80 empty liver masks; only 73.91% GT coverage (23/74 positive scans <90%) — hard cropping destroys recall."),
            ("Frozen 1.0 mm AtlasNet (Safe): ", "0/80 empty masks & 99.65% GT coverage (only 1/74 <90%), TA-approved for offline Docker bundling."),
            ("Neg. 104-Organ Exclusion: ", "99.76% GT preserved (0.24% overlap)."),
        ],
    )

    # Right: Crisp cropped Panel (a) of Fig 7 (full 300-DPI!) + Compact Audit Table
    fig7_left = crop_png_to_bytes(FIG_DIR / "fig7_training_free.png", 0.0, 0.445, 0.0, 1.0)
    add_picture_fit(s8, fig7_left, 5.02, 1.92, 4.56, 2.95, border=BORDER_LIGHT)

    t_aud_headers = ["Anatomical Prior (80 Scans)", "Empty", "GT Cov.", "Cases <90%"]
    t_aud_rows = [
        ["Legacy 3 mm WholeBody Liver", "5 / 80", "73.91%", "23 / 74"],
        ["Frozen 1.0 mm AtlasNet Liver", "0 / 80", "99.65%", "1 / 74"],
        ["Neg. 104-Organ Exclusion", "—", "99.76%", "0.24% ovlp"],
    ]
    add_styled_table(
        s8, 5.02, 5.05, 4.56, 1.55,
        headers=t_aud_headers, rows=t_aud_rows,
        col_widths=[2.15, 0.72, 0.80, 0.89],
        header_fill=TEAL, highlight_rows={0: BG_RED, 1: ROW_BEST}, bold_rows={1},
        font_size=8.6, header_size=8.7, left_cols={0},
    )
    add_textbox(
        s8, 5.02, 6.66, 4.56, 0.30,
        text="Design Rule: NEVER hard-crop at 3 mm — use high-resolution 1.0 mm soft/overlap gating!",
        size=8.6, bold=True, color=GREEN_DARK, align=PP_ALIGN.CENTER, margin=(0, 0, 0, 0),
    )

    set_notes(
        s8,
        "[~30s] Thanks Runze. In Part II, we froze the exact 01-03 checkpoints (reproducing 0.6546 to 4 decimal places) and audited its "
        "remaining errors: 17.9% of pure false positives still lie outside the liver, while 24 to 28 missed lesions are strongly detected "
        "by frozen AbdomenAtlas AtlasNet. Crucially, our 80-scan safety audit shows why naive 3mm liver cropping fails (5 empty masks, 73.9% GT coverage), "
        "whereas frozen 1.0mm AtlasNet achieves 0 empty masks and 99.65% GT coverage.",
    )

    # =========================================================================
    # SLIDE 9: PART II (TRAINING-FREE) METHOD 2/2 — DUAL-PARADIGM V5 DECODING
    # =========================================================================
    s9 = add_blank_slide(prs)
    add_header_footer(
        s9,
        title="Part II (Training-Free): Dual-Paradigm Decoding (V5) & Offline Packaging",
        badge_text="Part II · Training-Free (Yuxiao)",
        badge_color=TEAL,
        slide_num=9,
        subtitle="Two modular tracks with zero retraining — calibrated via strict leak-free outer 5-Fold Nested CV.",
    )

    # Track 1 Card (Left)
    add_card(
        s9, 0.42, 1.92, 3.70, 3.82,
        title="Track 1: Zero External Weights",
        accent=NAVY, bg=BG_BLUE, title_size=11.4, body_size=9.9, space_after=5.0,
        items=[
            ("CT-Physics HU Envelope: ", "Attenuates non-parenchymal outliers (HU < −150 or > +350) by 0.05× before decoding — kills air/bone/metal artifacts."),
            ("Weighted Consensus Fusion: ", "Explored weighted arithmetic (0.35 / 0.45 / 0.20) & disagreement gating favoring the strongest OOD stream (M5L_raw_500)."),
            ("Contrast-TTA (±12 HU): ", "Evaluated physics HU-shift TTA on 01 (+0.12% Dice/c); skipped in final Docker to preserve compact runtime."),
        ],
    )

    # Track 2 Card (Right, wider — the Champion!)
    add_rect(s9, 4.30, 1.92, 5.28, 3.82, fill=BG_TEAL, border=TEAL, border_pt=1.1, rounded=True, radius=0.04)
    add_rect(s9, 4.30, 1.92, 5.28, 0.07, fill=TEAL, border=None, rounded=False)
    add_textbox(
        s9, 4.42, 2.04, 5.04, 0.28,
        text="Track 2: TA-Approved Frozen 1.0 mm AtlasNet Prior (V5 Champion)",
        size=11.4, bold=True, color=TEAL, margin=(0, 0, 0, 0),
    )
    add_textbox(
        s9, 4.42, 2.34, 5.04, 0.26,
        text="Single fast no-mirroring pass (194.6 MB fp16) emits BOTH 1 mm liver mask M_liv (4-vox dilated) & lesion prior P_FM:",
        size=9.2, italic=True, color=SLATE, margin=(0, 0, 0, 0),
    )
    # Clean equation box inside Track 2 card
    add_rect(s9, 4.48, 2.66, 4.92, 0.56, fill=WHITE, border=TEAL, border_pt=0.85, rounded=True, radius=0.12)
    add_textbox(
        s9, 4.54, 2.69, 4.80, 0.50,
        text="P̃(x) = (1 − α)·P_FS(x) + α·P_FM(x)  for x ∈ M_liv    |    P̃(x) = P_FS(x)  for x ∉ M_liv",
        size=10.2, bold=True, color=GREEN_DARK, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE,
    )
    add_bullets(
        s9, 4.40, 3.30, 5.08, 2.38,
        size=9.8, lead_color=SLATE_DARK, body_color=SLATE_DARK, space_after=4.5,
        items=[
            ("1. Conditional Intra-Hepatic Calibration (α = 0.08): ", "Harvests 9,241-scan boundary & recall calibration strictly inside M_liv while admitting ZERO extra-hepatic foundation noise."),
            ("2. 1 mm Liver-Overlap Gate (φ_liv = 0.15): ", "Rejects extra-hepatic components with <15% liver overlap (cleanly preserves exophytic/subcapsular tumors!)."),
            ("3. Optional Dual-Verified Micro-Rescue: ", "Admits ≥20 mm³, ≥2-slice intra-hepatic candidates supported by both paradigms to unlock <100 mm³ recall."),
        ],
    )

    # Bottom Pipeline Strip: Compact Offline Docker Architecture
    add_rect(s9, 0.42, 5.90, 9.16, 1.06, fill=BG_PURPLE, border=HKUST_PURPLE, border_pt=0.9, rounded=True, radius=0.06)
    add_textbox(
        s9, 0.56, 5.96, 8.88, 0.24,
        text="Offline Docker Integration (finalproj-group02.tar.gz · 8.9 GiB · Zero Network Access)",
        size=10.4, bold=True, color=HKUST_DARK, margin=(0, 0, 0, 0),
    )
    add_textbox(
        s9, 0.56, 6.23, 8.88, 0.66,
        text="• Deduplicated shared tensor storage compressed frozen AtlasNet 817 MB → 194.6 MB (fp16) with zero extra pip dependencies.\n"
             "• Sequential low_vram execution loads 01 → 02 → 03 → AtlasNet one at a time, capping peak GPU VRAM at 11.80 GiB (even on 701-slice scans).",
        size=9.5, color=SLATE_DARK, margin=(0, 0, 0, 0),
    )

    set_notes(
        s9,
        "[~30s] Our training-free module has two tracks. Track 1 uses zero external weights — a CT-physics soft-tissue HU envelope and weighted fusion. "
        "Track 2 runs one fast no-mirroring pass of frozen 1.0mm AtlasNet (compressed to 194.6 MB in fp16) to simultaneously obtain a dilated 1mm liver "
        "mask and a 9,241-scan zero-shot lesion prior. Crucially, we apply 8% calibration strictly INSIDE the liver mask so zero extra-hepatic noise enters, "
        "paired with a 15% liver-overlap gate that drops distant FPs while keeping exophytic lesions intact.",
    )

    # =========================================================================
    # SLIDE 10: PART II RESULTS 1/2 — 80-CASE STRICT NESTED-CV ABLATION
    # =========================================================================
    s10 = add_blank_slide(prs)
    add_header_footer(
        s10,
        title="Part II Results: 80-Case Strict Nested-CV Ablation (0.6546 → 0.6715)",
        badge_text="Part II · Results (Yuxiao)",
        badge_color=TEAL,
        slide_num=10,
        subtitle="27 verified 80-case Nested-CV runs atop frozen 01–03 — V5 Champion lifts ALL 6 official metrics simultaneously.",
    )

    # Top: Full-width crisp Figure 7 (aspect 4.017 -> 9.16 x 2.28 in!)
    add_picture_fit(s10, FIG_DIR / "fig7_training_free.png", 0.42, 1.84, 9.16, 2.34, border=BORDER_LIGHT)

    # Middle: Full Table 5 (all 6 rows from PDF)
    t5_headers = ["Training-Free Method (Frozen 01+02+03)", "Track", "Dice/c", "LesDice", "Prec.5", "Prec0", "Rec.5", "Rec0", "Mean6", "ΔMean6", "Emp."]
    t5_rows = [
        ["Champ3 (01+02+03) + Hyst v3 (Baseline)", "Base", "0.6408", "0.8143", "0.6069", "0.7724", "0.4809", "0.6120", "0.6546", "—", "5/6"],
        ["+ Weighted Arith (0.35/0.45/0.20) + HU", "T1 (0 ext)", "0.6255", "0.8180", "0.6250", "0.8088", "0.4645", "0.6011", "0.6571", "+0.0025", "5/6"],
        ["+ 1 mm Frozen Liver-Overlap Gate", "T2 (Anat)", "0.6319", "0.8139", "0.6312", "0.8156", "0.4863", "0.6284", "0.6679", "+0.0133", "4/6"],
        ["+ Dual-Paradigm Rescue (<100 mm³: 17.9%)", "T2 (Dual)", "0.6281", "0.8145", "0.5714", "0.7578", "0.5027", "0.6667", "0.6569", "+0.0023", "4/6"],
        ["+ Weighted Arith + DualVerify (6/6 Emp)", "T2 (Dual)", "0.6258", "0.8188", "0.6462", "0.8154", "0.4590", "0.5792", "0.6574", "+0.0028", "6/6"],
        ["+ HU + 1 mm LiverGate + 8% Intra-ZS (V5)", "T2 (Best)", "0.6443", "0.8168", "0.6449", "0.8188", "0.4863", "0.6175", "0.6715", "+0.0169", "5/6"],
    ]
    add_styled_table(
        s10, 0.42, 4.28, 9.16, 2.02,
        headers=t5_headers, rows=t5_rows,
        col_widths=[2.90, 0.72, 0.62, 0.64, 0.62, 0.62, 0.60, 0.60, 0.64, 0.68, 0.52],
        header_fill=TEAL,
        highlight_rows={2: BG_TEAL, 4: ROW_HL, 5: ROW_BEST},
        bold_rows={5},
        font_size=8.2, header_size=8.2, left_cols={0, 1},
    )

    # Bottom 3 crisp metric delta badges
    badges = [
        ("ALL 6 Metrics ↑ Simultaneously", "Dice/c +0.35% · LD +0.25% · P.5 +3.80% · P0 +4.64% · R.5 +0.54% · R0 +0.55%", GREEN_DARK, BG_GREEN),
        ("Sub-100 mm³ Rescue Option", "Strict recall 0.000 → 0.179 (Rec0 = 0.6667)", NAVY, BG_BLUE),
        ("Total Gain vs. B1 Raw", "Mean6 0.4919 → 0.6715 (+17.96%)", HKUST_DARK, BG_PURPLE),
    ]
    bw_list = [4.56, 2.28, 2.12]
    bx = 0.42
    for (bt, bs, bc, bbg), bw in zip(badges, bw_list):
        add_rect(s10, bx, 6.40, bw, 0.60, fill=bbg, border=bc, border_pt=0.9, rounded=True, radius=0.08)
        add_textbox(s10, bx + 0.08, 6.43, bw - 0.16, 0.22, text=bt, size=8.8, bold=True, color=bc, margin=(0, 0, 0, 0))
        add_textbox(s10, bx + 0.08, 6.67, bw - 0.16, 0.28, text=bs, size=8.0, color=SLATE_DARK, margin=(0, 0, 0, 0))
        bx += bw + 0.10

    set_notes(
        s10,
        "[~35s] Here is our main Training-Free ablation across 27 verified 80-case runs under strict outer 5-fold Nested CV. "
        "Track 1 reaches 0.6571 with zero external weights; 1mm liver-overlap gating alone jumps +1.33% to 0.6679; and adding 8% conditional "
        "intra-hepatic zero-shot calibration reaches 0.6715 Mean6 (+1.69% over Champ3, +17.96% over B1 raw) — improving ALL SIX official "
        "metrics simultaneously, including +3.80% strict precision and +4.64% any-overlap precision. Optional operating points also unlock "
        "sub-100mm³ strict recall from 0% to 17.9% or solve 6/6 empty scans.",
    )

    # =========================================================================
    # SLIDE 11: PART II RESULTS 2/2 — 5/5 STABILITY, CENTERS & DOCKER CHECK
    # =========================================================================
    s11 = add_blank_slide(prs)
    add_header_footer(
        s11,
        title="Part II Results: 5/5 Unanimous Stability, Center Gains & Docker Verification",
        badge_text="Part II · Results (Yuxiao)",
        badge_color=TEAL,
        slide_num=11,
        subtitle="Zero overfitting gap (in-sample 0.6715 = strict Nested-CV OOF 0.6715) + end-to-end offline GPU container verification.",
    )

    # Left Top: Table 7 (5/5 Unanimous Outer Nested-CV Convergence)
    add_textbox(s11, 0.42, 1.88, 4.55, 0.24, text="Table 7. Outer 5-Fold Nested-CV Parameter Stability (5/5 Unanimous)", size=9.8, bold=True, color=TEAL, margin=(0, 0, 0, 0))
    t7_headers = ["Outer Fold", "Train n", "τ_seed / τ_grow", "V_min", "φ_liv", "α_ZS", "Inner M6"]
    t7_rows = [
        ["Fold 0", "64", "0.58 / 0.15", "80 mm³", "0.15", "0.08", "0.6712"],
        ["Fold 1", "64", "0.58 / 0.15", "80 mm³", "0.15", "0.08", "0.6568"],
        ["Fold 2", "64", "0.58 / 0.15", "80 mm³", "0.15", "0.08", "0.6834"],
        ["Fold 3", "64", "0.58 / 0.15", "80 mm³", "0.15", "0.08", "0.6683"],
        ["Fold 4", "64", "0.58 / 0.15", "80 mm³", "0.15", "0.08", "0.6791"],
        ["Pooled OOF", "80", "0.58 / 0.15", "80 mm³", "0.15", "0.08", "0.6715"],
    ]
    add_styled_table(
        s11, 0.42, 2.14, 4.55, 2.08,
        headers=t7_headers, rows=t7_rows,
        col_widths=[0.82, 0.50, 0.92, 0.64, 0.48, 0.48, 0.71],
        header_fill=TEAL, highlight_rows={5: ROW_BEST}, bold_rows={5},
        font_size=8.2, header_size=8.1, left_cols={0},
    )

    # Left Bottom: Paired Bootstrap & Joint Center Gains Card
    add_card(
        s11, 0.42, 4.38, 4.55, 2.56,
        title="Statistical & Multi-Center Consistency (vs. Champ3)",
        accent=NAVY, bg=BG_BLUE, title_size=10.8, body_size=9.5, space_after=4.0,
        items=[
            ("Paired Bootstrap (2,000 rep.): ", "95% CI for ΔDice/c is strictly positive [+0.0003, +0.0077] (40 wins, 15 ties, 25 losses)."),
            ("Egypt Center (n = 60): ", "Dice 0.583 → 0.588 · Prec.5 0.670 → 0.701 · Prec0 0.821 → 0.869 · Rec0 0.609 → 0.616."),
            ("China Center (n = 20): ", "Dice 0.814 → 0.814 · Prec.5 0.546 → 0.581 · Prec0 0.606 → 0.645 · Rec.5 0.563 (0 loss)."),
        ],
    )

    # Right: Offline Docker Verification & Live 3-Case GPU Smoke Test
    add_card(
        s11, 5.15, 1.88, 4.43, 2.48,
        title="Offline Docker Build & Integrity Checks",
        accent=HKUST_PURPLE, bg=BG_PURPLE, title_size=11.0, body_size=9.6, space_after=4.0,
        items=[
            ("Image Archive: ", "finalproj-group02.tar.gz (8.9 GiB, linux/amd64, public HuggingFace HTTP 200 + SHA-256 verified)."),
            ("Bundled Offline: ", "15-fold specialist weights + 194.6 MB fp16 AtlasNet prior + unanimous V5 rules."),
            ("Contract & Tests: ", "Fixed starter ret==2 bug → strict binary {0,1} uint8; verify_bundle.py + 26 unit tests passed."),
        ],
    )

    add_textbox(s11, 5.15, 4.48, 4.43, 0.24, text="Live 3-Case Offline GPU Smoke Test (HF_HUB_OFFLINE=1)", size=9.8, bold=True, color=GREEN_DARK, margin=(0, 0, 0, 0))
    t_smk_headers = ["Scan (Cohort)", "Shape", "Pred Vox", "Peak VRAM"]
    t_smk_rows = [
        ["TriALS-12 (Egypt +)", "512×512×407", "4,559", "10.45 GiB"],
        ["TriALS-202 (China +)", "512×512×446", "15,703", "10.45 GiB"],
        ["TriALS-29 (Egypt Empty)", "512×512×701", "0 (0 FPs!)", "11.80 GiB"],
    ]
    add_styled_table(
        s11, 5.15, 4.74, 4.43, 1.38,
        headers=t_smk_headers, rows=t_smk_rows,
        col_widths=[1.48, 1.05, 0.92, 0.98],
        header_fill=GREEN_DARK, highlight_rows={2: ROW_BEST}, bold_rows={2},
        font_size=8.4, header_size=8.3, left_cols={0},
    )
    add_rect(s11, 5.15, 6.22, 4.43, 0.72, fill=BG_GREEN, border=GREEN, border_pt=0.9, rounded=True, radius=0.08)
    add_textbox(
        s11, 5.25, 6.26, 4.23, 0.64,
        text="Official evaluate.py on 3-case smoke outputs:\nDice/c = 0.9010  ·  LesDice = 0.8593  ·  Prec.5 = 1.000  ·  Prec0 = 1.000",
        size=9.1, bold=True, color=GREEN_DARK, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE,
    )

    set_notes(
        s11,
        "[~30s] Crucially, Slide 11 shows that V5 is not overfit: all 5 independent outer Nested-CV folds converged unanimously to the exact "
        "same parameters, giving zero gap between global and strict OOF Mean6 (0.6715). Paired bootstrap 95% CI is strictly positive, and "
        "both Egypt and China precision gain +3.1% to +4.8% with zero recall loss. On the right, our final 8.9 GiB offline Docker image "
        "passes verify_bundle, 26 unit tests, and live offline GPU smoke testing — staying under 11.80 GiB peak VRAM and predicting exact 0 voxels on the 701-slice empty scan.",
    )

    # =========================================================================
    # SLIDE 12: SUMMARY, TEAM DIVISION & Q&A
    # =========================================================================
    s12 = add_blank_slide(prs)
    add_header_footer(
        s12,
        title="Summary & Q&A",
        badge_text="Group02 · Summary",
        badge_color=HKUST_PURPLE,
        slide_num=12,
    )

    # 3 big milestone progression boxes across top
    milestones = [
        ("Stage 0 · Baseline", "0.4919", "B1 ResEnc-M Raw (250ep)\nDice/c 0.5174 · Prec.5 0.2005\nEmpty scans: 1/6", SLATE, BG_CARD),
        ("Stage 1 · From-Scratch Train", "0.6546", "+16.27% Mean6 · p = 2.8×10⁻⁵\nDual CT + Convex Blob + 500ep\nMemoized Hyst v3 · LOCO 25.7×", NAVY, BG_BLUE),
        ("Stage 2 · + Training-Free V5", "0.6715", "+17.96% Total · ALL 6 Metrics ↑\nHU + 1 mm LiverGate + 8% Intra-ZS\n5/5 Unanimous · 11.80 GiB Docker", TEAL, BG_TEAL),
    ]
    for mi, (mt, mv, md, mc, mbg) in enumerate(milestones):
        mx = 0.42 + mi * 3.12
        add_rect(s12, mx, 1.88, 2.92, 2.02, fill=mbg, border=mc, border_pt=1.3, rounded=True, radius=0.06)
        add_rect(s12, mx, 1.88, 2.92, 0.08, fill=mc, border=None, rounded=False)
        add_textbox(s12, mx + 0.12, 2.02, 2.68, 0.26, text=mt, size=10.5, bold=True, color=mc, align=PP_ALIGN.CENTER)
        add_textbox(s12, mx + 0.12, 2.30, 2.68, 0.52, text=mv, size=24.0, bold=True, color=SLATE_DARK, align=PP_ALIGN.CENTER)
        add_textbox(s12, mx + 0.12, 2.88, 2.68, 0.92, text=md, size=9.3, color=SLATE, align=PP_ALIGN.CENTER)

    # Team division compact row
    add_card(
        s12, 0.42, 4.08, 4.46, 1.66,
        title="Runze Liu — Part I (From-Scratch Training)",
        accent=NAVY, bg=BG_CARD, title_size=10.8, body_size=9.3, space_after=2.5,
        items=[
            ("Data & Core Pipeline: ", "80-scan audit, dual-stream + CT-physics aug., dust-filtered sampling, convex Blob Loss."),
            ("Scaling & Calibration: ", "7 five-fold models (197 runs), LOCO OOD discovery, ~800× memoized Hysteresis v3 & reranker."),
        ],
    )
    add_card(
        s12, 5.10, 4.08, 4.48, 1.66,
        title="Yuxiao Ye — Part II (Training-Free & Delivery)",
        accent=TEAL, bg=BG_CARD, title_size=10.8, body_size=9.3, space_after=2.5,
        items=[
            ("Training-Free V5: ", "80-scan prior safety audit, residual FP/FN diagnosis, Track 1 & Track 2 DualVerify (27 runs → 0.6715)."),
            ("Submission & Report: ", "194.6 MB fp16 prior compression, offline Docker build/smoke/HF hosting, CVPR report & slides."),
        ],
    )

    # Clean Thank You & Q&A Banner
    add_rect(s12, 0.42, 5.92, 9.16, 1.04, fill=HKUST_PURPLE, border=None, rounded=True, radius=0.08)
    add_textbox(
        s12, 0.52, 5.98, 8.96, 0.52,
        text="Thank You for Listening!   ·   Questions & Discussion",
        size=20.0, bold=True, color=WHITE, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE,
    )
    add_textbox(
        s12, 0.52, 6.52, 8.96, 0.34,
        text="Code: github.com/RyanLiu112/ELEC5690-Project   |   Offline Docker: huggingface.co/insomnia-ye/ELEC5690-Group02-Docker-Submission",
        size=9.0, color=RGBColor(0xE9, 0xD5, 0xFF), align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE,
    )

    set_notes(
        s12,
        "[~10s + 2min Q&A] In summary, combining our pure from-scratch multi-scale dual-representation training (0.6546) with strictly "
        "training-free 1mm liver-overlap gating and 8% intra-hepatic calibration lifts all six official metrics to 0.6715 Mean6 (+17.96% over B1 raw) "
        "inside a verified 11.8 GiB offline Docker container. Thank you — we are happy to take your questions!\n\n"
        "Q&A Backup Cues:\n"
        "- Why not fine-tune AtlasNet? Small 80-case dataset risks catastrophic forgetting & leakage; keeping AtlasNet frozen + 8% intra-hepatic "
        "calibration achieves 5/5 unanimous Nested-CV folds with zero overfitting gap.\n"
        "- Why did ResEnc-XL / Additive Blob / 3mm cropping fail? ResEnc-XL overfit 64-scan folds; Additive Blob inflated pos-patch gradients 1.5x; "
        "3mm cropping left 5/80 empty livers (73.9% GT cov.).\n"
        "- Is frozen AtlasNet permitted? Yes, explicitly approved via TA email when bundled completely offline in Docker (194.6 MB fp16, HF_HUB_OFFLINE=1).",
    )

    prs.save(str(OUT_PPTX))
    print(f"[OK] Saved {OUT_PPTX} ({OUT_PPTX.stat().st_size / 1024 / 1024:.2f} MB, {len(prs.slides)} slides)")


if __name__ == "__main__":
    build_deck()
