"""
Generador reproducible de la presentación científica (16:9, 9 diapositivas):
`Presentacion_Deteccion_Forense_IA.pptx`

Sigue estrictamente el hilo narrativo y cifras de `ESTUDIO_PRESENTACION.md`.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Sequence, Tuple

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parent
FIG_DIR = ROOT / "outputs" / "figuras_paper"
OUT_PPTX = ROOT / "Presentacion_Deteccion_Forense_IA.pptx"

# Dimensiones 16:9 panorámicas estándar (13.333 x 7.5 pulgadas)
SLIDE_W = 13.333
SLIDE_H = 7.500

# Paleta sobria, cálida y editorial
C_IVORY = RGBColor(0xFA, 0xF8, 0xF5)       # #FAF8F5 fondo contenido
C_SLATE = RGBColor(0x1E, 0x23, 0x21)       # #1E2321 portada y cierre
C_SLATE_CARD = RGBColor(0x28, 0x2F, 0x2C)  # Tarjeta sobre fondo oscuro
C_SLATE_LINE = RGBColor(0x3A, 0x43, 0x3F)  # Borde sutil sobre fondo oscuro
C_CHARCOAL = RGBColor(0x22, 0x26, 0x29)    # #222629 tinta principal
C_GRAY = RGBColor(0x52, 0x58, 0x60)        # #525860 tinta secundaria
C_MUTED_CREAM = RGBColor(0xC8, 0xC6, 0xC0) # Texto secundario sobre pizarra
C_TERRACOTTA = RGBColor(0xB8, 0x50, 0x42)  # #B85042 acento cálido
C_PETROL = RGBColor(0x2B, 0x5B, 0x6C)      # #2B5B6C acento frío
C_CARD = RGBColor(0xF2, 0xEE, 0xE7)        # Tarjeta marfil cálido
C_CARD_ALT = RGBColor(0xEC, 0xF1, 0xF2)    # Tarjeta matiz petróleo muy suave
C_CARD_TERRA = RGBColor(0xF6, 0xEC, 0xEA)  # Tarjeta matiz terracota muy suave
C_BORDER = RGBColor(0xDC, 0xD6, 0xCC)      # Borde cálido sutil
C_WHITE = RGBColor(0xFF, 0xFF, 0xFF)

FONT_MAIN = "DejaVu Sans"


def set_slide_bg(slide, color: RGBColor) -> None:
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_rect(
    slide,
    x: float,
    y: float,
    w: float,
    h: float,
    fill_color: RGBColor,
    border_color: Optional[RGBColor] = None,
    border_pt: float = 1.0,
    rounded: bool = True,
):
    shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
    shp = slide.shapes.add_shape(
        shape_type, Inches(x), Inches(y), Inches(w), Inches(h)
    )
    shp.fill.solid()
    shp.fill.fore_color.rgb = fill_color
    if rounded:
        shp.adjustments[0] = 0.04
    if border_color is not None:
        shp.line.color.rgb = border_color
        shp.line.width = Pt(border_pt)
    else:
        shp.line.fill.background()
    return shp


def add_textbox(
    slide,
    x: float,
    y: float,
    w: float,
    h: float,
    text: str = "",
    font_size: float = 14,
    color: RGBColor = C_CHARCOAL,
    bold: bool = False,
    italic: bool = False,
    align: PP_ALIGN = PP_ALIGN.LEFT,
    anchor: MSO_ANCHOR = MSO_ANCHOR.TOP,
):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = Inches(0.04)
    tf.margin_right = Inches(0.04)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)

    p = tf.paragraphs[0]
    p.alignment = align
    run = p.add_run()
    run.text = text
    run.font.name = FONT_MAIN
    run.font.size = Pt(font_size)
    run.font.bold = bold
    run.font.italic = italic
    run.font.color.rgb = color
    return tb


def add_bullets_box(
    slide,
    x: float,
    y: float,
    w: float,
    h: float,
    items: Sequence[Tuple[str, str]],
    font_size: float = 13.5,
    lead_color: RGBColor = C_CHARCOAL,
    body_color: RGBColor = C_GRAY,
    bullet_color: RGBColor = C_TERRACOTTA,
    space_after_pt: float = 10.0,
) -> None:
    """Añade una lista limpia de viñetas de 1 línea con prefijo en negrita."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.05)
    tf.margin_right = Inches(0.05)
    tf.margin_top = Inches(0.03)
    tf.margin_bottom = Inches(0.03)

    for idx, (lead, body) in enumerate(items):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.space_after = Pt(space_after_pt)
        p.line_spacing = 1.18

        r_bul = p.add_run()
        r_bul.text = "▪  "
        r_bul.font.name = FONT_MAIN
        r_bul.font.size = Pt(font_size)
        r_bul.font.bold = True
        r_bul.font.color.rgb = bullet_color

        if lead:
            r_lead = p.add_run()
            r_lead.text = lead + " "
            r_lead.font.name = FONT_MAIN
            r_lead.font.size = Pt(font_size)
            r_lead.font.bold = True
            r_lead.font.color.rgb = lead_color

        r_body = p.add_run()
        r_body.text = body
        r_body.font.name = FONT_MAIN
        r_body.font.size = Pt(font_size)
        r_body.font.bold = False
        r_body.font.color.rgb = body_color


def add_header_and_footer(
    slide,
    section_tag: str,
    title: str,
    slide_num: int,
    total_slides: int = 9,
    dark: bool = False,
) -> None:
    tag_color = C_TERRACOTTA
    title_color = C_IVORY if dark else C_CHARCOAL
    rule_color = C_SLATE_LINE if dark else C_BORDER
    foot_color = C_MUTED_CREAM if dark else C_GRAY

    add_textbox(
        slide, 0.60, 0.32, 10.5, 0.28,
        text=section_tag.upper(),
        font_size=10.5,
        color=tag_color,
        bold=True,
    )
    add_textbox(
        slide, 0.60, 0.58, 12.1, 0.50,
        text=title,
        font_size=22,
        color=title_color,
        bold=True,
    )
    # Línea editorial fina
    add_rect(
        slide, 0.60, 1.13, 12.13, 0.018,
        fill_color=rule_color, border_color=None, rounded=False
    )
    # Pie de página discreto
    add_textbox(
        slide, 0.60, 7.12, 9.5, 0.25,
        text="Métodos Generativos · ETSISI - UPM  |  Detección Forense de Imágenes IA",
        font_size=9.5,
        color=foot_color,
    )
    add_textbox(
        slide, 11.50, 7.12, 1.23, 0.25,
        text=f"{slide_num} / {total_slides}",
        font_size=9.5,
        color=foot_color,
        bold=True,
        align=PP_ALIGN.RIGHT,
    )


def add_picture_fit_box(
    slide,
    img_path: Path,
    box_x: float,
    box_y: float,
    box_w: float,
    box_h: float,
    frame_bg: Optional[RGBColor] = C_WHITE,
    border_color: Optional[RGBColor] = C_BORDER,
) -> None:
    """Incrusta una imagen preservando exactamente su relación de aspecto original."""
    if not img_path.exists():
        raise FileNotFoundError(f"Figura requerida no encontrada: {img_path}")

    if frame_bg is not None:
        add_rect(slide, box_x, box_y, box_w, box_h, fill_color=frame_bg, border_color=border_color, rounded=True)

    pad = 0.08 if frame_bg is not None else 0.0
    avail_w = box_w - 2 * pad
    avail_h = box_h - 2 * pad

    with Image.open(img_path) as im:
        iw, ih = im.size
    aspect = iw / float(ih)

    if avail_w / avail_h > aspect:
        render_h = avail_h
        render_w = render_h * aspect
    else:
        render_w = avail_w
        render_h = render_w / aspect

    px = box_x + pad + (avail_w - render_w) / 2.0
    py = box_y + pad + (avail_h - render_h) / 2.0

    slide.shapes.add_picture(
        str(img_path),
        Inches(px),
        Inches(py),
        width=Inches(render_w),
        height=Inches(render_h),
    )


def style_table(
    slide,
    x: float,
    y: float,
    w: float,
    h: float,
    headers: Sequence[str],
    rows: Sequence[Sequence[str]],
    col_widths: Sequence[float],
    font_size: float = 11.0,
    bold_cells: Optional[set[Tuple[int, int]]] = None,
    highlight_rows: Optional[set[int]] = None,
    left_align_cols: Tuple[int, ...] = (0,),
):
    n_rows = len(rows) + 1
    n_cols = len(headers)
    tbl_shape = slide.shapes.add_table(
        n_rows, n_cols, Inches(x), Inches(y), Inches(w), Inches(h)
    )
    tbl = tbl_shape.table

    for c_idx, cw in enumerate(col_widths):
        tbl.columns[c_idx].width = Inches(cw)

    # Cabecera
    for c_idx, h_text in enumerate(headers):
        cell = tbl.cell(0, c_idx)
        cell.fill.solid()
        cell.fill.fore_color.rgb = C_PETROL
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        cell.margin_left = Inches(0.08)
        cell.margin_right = Inches(0.08)
        cell.margin_top = Inches(0.04)
        cell.margin_bottom = Inches(0.04)
        p = cell.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.LEFT if c_idx in left_align_cols else PP_ALIGN.CENTER
        r = p.add_run()
        r.text = h_text
        r.font.name = FONT_MAIN
        r.font.size = Pt(font_size)
        r.font.bold = True
        r.font.color.rgb = C_IVORY

    bold_set = bold_cells or set()
    hl_rows = highlight_rows or set()

    for r_idx, row_vals in enumerate(rows):
        is_hl = r_idx in hl_rows
        bg = C_CARD_TERRA if is_hl else (C_WHITE if r_idx % 2 == 0 else C_CARD)
        for c_idx, val in enumerate(row_vals):
            cell = tbl.cell(r_idx + 1, c_idx)
            cell.fill.solid()
            cell.fill.fore_color.rgb = bg
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.margin_left = Inches(0.08)
            cell.margin_right = Inches(0.08)
            cell.margin_top = Inches(0.04)
            cell.margin_bottom = Inches(0.04)
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if c_idx in left_align_cols else PP_ALIGN.CENTER
            r = p.add_run()
            r.text = val
            r.font.name = FONT_MAIN
            r.font.size = Pt(font_size)
            is_b = ((r_idx, c_idx) in bold_set) or (c_idx == 0)
            r.font.bold = is_b
            if (r_idx, c_idx) in bold_set:
                r.font.color.rgb = C_TERRACOTTA
            elif c_idx == 0 and is_hl:
                r.font.color.rgb = C_TERRACOTTA
            else:
                r.font.color.rgb = C_CHARCOAL
    return tbl_shape


def build_deck() -> Path:
    prs = Presentation()
    prs.slide_width = Inches(SLIDE_W)
    prs.slide_height = Inches(SLIDE_H)
    blank = prs.slide_layouts[6]

    # =========================================================================
    # SLIDE 1: PORTADA OSCURA (#1E2321)
    # =========================================================================
    s1 = prs.slides.add_slide(blank)
    set_slide_bg(s1, C_SLATE)

    # Barra lateral de acento terracota + línea petróleo
    add_rect(s1, 0.85, 1.35, 0.10, 4.55, fill_color=C_TERRACOTTA, rounded=False)
    add_textbox(
        s1, 1.20, 1.35, 11.2, 0.35,
        text="ETSISI · UNIVERSIDAD POLITÉCNICA DE MADRID  |  MÉTODOS GENERATIVOS",
        font_size=11.5, color=C_TERRACOTTA, bold=True,
    )
    add_textbox(
        s1, 1.20, 1.85, 11.0, 1.55,
        text="Detección Forense Multimodal de\nImágenes Generadas por IA",
        font_size=36, color=C_IVORY, bold=True,
    )
    add_textbox(
        s1, 1.20, 3.55, 10.6, 0.65,
        text="Análisis espacial, de ruido residual y espectral sobre parches nativos 64×64",
        font_size=18, color=C_MUTED_CREAM,
    )

    # Autores
    add_rect(s1, 1.20, 4.45, 10.9, 0.018, fill_color=C_SLATE_LINE, rounded=False)
    add_textbox(
        s1, 1.20, 4.70, 10.9, 0.45,
        text="Miguel Ángel Morera Hernández   ·   Pablo Moreno   ·   Xia Rui Dong",
        font_size=15.5, color=C_IVORY, bold=True,
    )

    # Tres píldoras sobrias de arquitectura
    pillars = [
        ("Rama Espacial RGB", "SE-ResNet · Stem stride=1", C_PETROL),
        ("30 Filtros SRM + TLU", "Residuo paso alto suma nula", C_TERRACOTTA),
        ("FFT 2D + Radial 1D", "Espectro Hann + 32 anillos", C_PETROL),
    ]
    for i, (p_title, p_sub, accent) in enumerate(pillars):
        bx = 1.20 + i * 3.72
        add_rect(s1, bx, 5.55, 3.48, 0.98, fill_color=C_SLATE_CARD, border_color=C_SLATE_LINE)
        add_rect(s1, bx, 5.55, 0.08, 0.98, fill_color=accent, rounded=False)
        add_textbox(s1, bx + 0.20, 5.67, 3.15, 0.34, text=p_title, font_size=12.5, color=C_IVORY, bold=True)
        add_textbox(s1, bx + 0.20, 6.03, 3.15, 0.34, text=p_sub, font_size=11.0, color=C_MUTED_CREAM)

    # =========================================================================
    # SLIDE 2: 1. PROBLEMÁTICA Y MOTIVACIÓN
    # =========================================================================
    s2 = prs.slides.add_slide(blank)
    set_slide_bg(s2, C_IVORY)
    add_header_and_footer(
        s2, "1 · Problemática y Motivación",
        "De la apariencia visual a la huella física del píxel", slide_num=2
    )

    # Tarjeta izquierda: Problemática
    add_rect(s2, 0.60, 1.42, 5.88, 3.95, fill_color=C_CARD, border_color=C_BORDER)
    add_rect(s2, 0.60, 1.42, 5.88, 0.08, fill_color=C_TERRACOTTA, rounded=False)
    add_textbox(s2, 0.85, 1.65, 5.4, 0.40, text="¿Qué falla hoy al detectar IA?", font_size=16, color=C_TERRACOTTA, bold=True)
    add_bullets_box(
        s2, 0.85, 2.18, 5.40, 3.00,
        items=[
            ("Fin de fallos visuales obvios:", "difusión y GANs actuales ya no fallan en anatomía ni iluminación."),
            ("Caída al cambiar de dominio:", "un detector semántico memoriza escenas y cae al azar en caras nuevas."),
            ("Brecha de resolución:", "GenImage (256–512 px) frente a nuestra Práctica 2 (64×64 px)."),
        ],
        font_size=13.2, bullet_color=C_TERRACOTTA, space_after_pt=14,
    )

    # Tarjeta derecha: Motivación
    add_rect(s2, 6.85, 1.42, 5.88, 3.95, fill_color=C_CARD_ALT, border_color=C_BORDER)
    add_rect(s2, 6.85, 1.42, 5.88, 0.08, fill_color=C_PETROL, rounded=False)
    add_textbox(s2, 7.10, 1.65, 5.4, 0.40, text="Nuestra apuesta: física de la señal desde cero", font_size=16, color=C_PETROL, bold=True)
    add_bullets_box(
        s2, 7.10, 2.18, 5.40, 3.00,
        items=[
            ("Cambio de pregunta:", "no miramos qué objeto aparece, sino qué proceso matemático creó el píxel."),
            ("100 % desde cero (pretrained: false):", "evitamos sesgos semánticos de ImageNet y submuestreo inicial."),
            ("Ablación controlada (seed=42):", "medimos por separado espacio RGB, ruido residual SRM y frecuencia FFT."),
        ],
        font_size=13.2, bullet_color=C_PETROL, space_after_pt=14,
    )

    # Franja inferior de armonización de escala
    add_rect(s2, 0.60, 5.65, 12.13, 1.15, fill_color=C_WHITE, border_color=C_BORDER)
    add_textbox(
        s2, 0.85, 5.80, 3.4, 0.35,
        text="ARMONIZACIÓN EXPERIMENTAL", font_size=10.5, color=C_TERRACOTTA, bold=True
    )
    add_textbox(
        s2, 0.85, 6.14, 11.6, 0.45,
        text="GenImage SD v1.4 (256–512 px)   +   Práctica 2 cGAN Pix2Pix y Difusión DDIM (64×64 px)   →   Evaluación 1:1 en parches nativos 64×64 sin Resize",
        font_size=13.0, color=C_CHARCOAL, bold=True,
    )

    # =========================================================================
    # SLIDE 3: 2. TEORÍA DE DETECCIÓN — HUELLAS FÍSICAS + FIG 1
    # =========================================================================
    s3 = prs.slides.add_slide(blank)
    set_slide_bg(s3, C_IVORY)
    add_header_and_footer(
        s3, "2 · Teoría de Detección — Huellas Físicas",
        "Cámara real vs. GAN / VAE vs. Difusión pura en píxeles", slide_num=3
    )

    traces = [
        (
            "1. Sensor Óptico Real (PRNU + Bayer)",
            "Filtro Bayer y ruido térmico dejan grano local único y caída espectral suave 1/f^α.",
            C_PETROL, C_CARD_ALT,
        ),
        (
            "2. GAN y VAE Latente (Pix2Pix / SD v1.4)",
            "El upsampling ×2 inserta ceros y replica el espectro creando picos periódicos checkerboard.",
            C_TERRACOTTA, C_CARD_TERRA,
        ),
        (
            "3. Difusión en Píxeles (U-Net DDIM P2)",
            "El promediado iterativo MMSE sin VAE suaviza en exceso las altas frecuencias.",
            C_CHARCOAL, C_CARD,
        ),
    ]
    for idx, (t_head, t_desc, accent, bg_c) in enumerate(traces):
        cy = 1.42 + idx * 1.85
        add_rect(s3, 0.60, cy, 4.95, 1.62, fill_color=bg_c, border_color=C_BORDER)
        add_rect(s3, 0.60, cy, 0.09, 1.62, fill_color=accent, rounded=False)
        add_textbox(s3, 0.84, cy + 0.18, 4.55, 0.36, text=t_head, font_size=13.5, color=accent, bold=True)
        add_textbox(s3, 0.84, cy + 0.60, 4.55, 0.88, text=t_desc, font_size=12.2, color=C_CHARCOAL)

    # Figura 1 a la derecha manteniendo aspect ratio 1.610
    add_picture_fit_box(
        s3, FIG_DIR / "fig1_espectro_fft2d_promedio.png",
        box_x=5.80, box_y=1.42, box_w=6.93, box_h=4.55,
    )
    add_textbox(
        s3, 5.80, 6.06, 6.93, 0.70,
        text="FFT 2D promedio sobre parches nativos 64×64: diferencia espectral nítida en SD v1.4 (arriba) y contraste directo entre CelebA real, DDIM y Pix2Pix (abajo).",
        font_size=11.0, color=C_GRAY, italic=True,
    )

    # =========================================================================
    # SLIDE 4: 2. TEORÍA — PERFIL ESPECTRAL (FIG 2) Y 3 RAMAS
    # =========================================================================
    s4 = prs.slides.add_slide(blank)
    set_slide_bg(s4, C_IVORY)
    add_header_and_footer(
        s4, "2 · Teoría — Perfil Radial y Arquitectura Propuesta",
        "Caída azimutal 1D y fusión adaptativa ForensicFusionNet", slide_num=4
    )

    # Arriba: fig2_caida_radial_azimutal_1d.png (aspect=2.851 -> caja ancha panorámica)
    add_picture_fit_box(
        s4, FIG_DIR / "fig2_caida_radial_azimutal_1d.png",
        box_x=0.60, box_y=1.30, box_w=12.13, box_h=3.62,
    )

    # Abajo: Esquema limpio de las 3 ramas + GatedAttentionFusion
    # Nodo entrada
    add_rect(s4, 0.60, 5.20, 1.85, 1.62, fill_color=C_CARD, border_color=C_BORDER)
    add_textbox(
        s4, 0.68, 5.48, 1.70, 1.10,
        text="Parche Nativo\n64×64 px\n(Escala 1:1)",
        font_size=12.0, color=C_CHARCOAL, bold=True, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE,
    )
    add_textbox(s4, 2.48, 5.82, 0.35, 0.40, text="→", font_size=18, color=C_GRAY, bold=True, align=PP_ALIGN.CENTER)

    branches = [
        ("Rama 1 · RGB (2,97 M)", "SE-ResNet stride=1 + pooling (μ, σ)", C_PETROL, C_CARD_ALT),
        ("Rama 2 · 30-SRM + TLU (2,98 M)", "30 filtros fijos ΣK=0 · recorte ±3", C_TERRACOTTA, C_CARD_TERRA),
        ("Rama 3 · FFT 2D + Radial 1D (1,53 M)", "Hann 2D + CoordConv + 32 anillos", C_PETROL, C_CARD_ALT),
    ]
    for i, (b_name, b_desc, b_col, b_bg) in enumerate(branches):
        by = 5.06 + i * 0.64
        add_rect(s4, 2.85, by, 5.35, 0.56, fill_color=b_bg, border_color=C_BORDER)
        add_rect(s4, 2.85, by, 0.08, 0.56, fill_color=b_col, rounded=False)
        add_textbox(s4, 3.02, by + 0.04, 2.45, 0.46, text=b_name, font_size=11.0, color=b_col, bold=True, anchor=MSO_ANCHOR.MIDDLE)
        add_textbox(s4, 5.48, by + 0.04, 2.65, 0.46, text=b_desc, font_size=10.5, color=C_CHARCOAL, anchor=MSO_ANCHOR.MIDDLE)

    add_textbox(s4, 8.24, 5.82, 0.35, 0.40, text="→", font_size=18, color=C_GRAY, bold=True, align=PP_ALIGN.CENTER)

    # Nodo Fusión
    add_rect(s4, 8.62, 5.15, 4.11, 1.72, fill_color=C_SLATE, border_color=C_TERRACOTTA, border_pt=1.5)
    add_textbox(
        s4, 8.80, 5.28, 3.75, 0.36,
        text="GatedAttentionFusion (7,88 M)",
        font_size=13.0, color=C_IVORY, bold=True,
    )
    add_textbox(
        s4, 8.80, 5.68, 3.75, 1.05,
        text="Compuertas Softmax por imagen:\n[g_RGB, g_SRM, g_FFT]  →  P(IA)\nReequilibrio dinámico ante JPEG",
        font_size=11.2, color=C_MUTED_CREAM,
    )

    # =========================================================================
    # SLIDE 5: 3. PROBLEMAS ENCONTRADOS Y DECISIONES DE DISEÑO
    # =========================================================================
    s5 = prs.slides.add_slide(blank)
    set_slide_bg(s5, C_IVORY)
    add_header_and_footer(
        s5, "3 · Problemas Encontrados y Decisiones de Diseño",
        "Cuatro retos técnicos que determinan la validez forense", slide_num=5
    )

    p5_headers = ["Reto Encontrado", "Impacto si no se corrige", "Decisión de Diseño Implementada"]
    p5_rows = [
        [
            "1. Resoluciones dispares\n(64×64 vs. 256–512 px)",
            "Resize bilineal/bicúbico filtra altas frecuencias e inyecta picos falsos en FFT.",
            "Parches nativos 64×64 sin Resize: RandomCrop(64) en train, CenterCrop(64) y 4-Quad en test.",
        ],
        [
            "2. Submuestreo inicial\nen CNNs estándar",
            "Conv stride=2 + MaxPool inicial destruye el 75 % de las altas frecuencias.",
            "Stem stride=1 sin MaxPool inicial: preserva banda de Nyquist y mapas 8×8 para Grad-CAM.",
        ],
        [
            "3. Sesgo de formato\nJPEG vs. PNG",
            "ImageNet es JPEG y SD v1.4 es PNG: riesgo de detectar compresión y no IA.",
            "Aumento JPEG aleatorio Q∈[50,95] (p=0,4) y tablas JPEG igualadas (Q≈75) en Experimento 2.",
        ],
        [
            "4. Descalibración OOD\nen umbral τ = 0,50",
            "DDIM sin VAE ordena bien pero desplaza probabilidades bajo 0,50 (Corvi 2023).",
            "Evaluación con AUC-ROC / EER y calibración operativa τ*≈0,20 (sube F1 de 0,12 a 0,69).",
        ],
    ]
    style_table(
        s5, x=0.60, y=1.45, w=12.13, h=5.30,
        headers=p5_headers, rows=p5_rows,
        col_widths=[2.75, 4.45, 4.93],
        font_size=12.0,
        left_align_cols=(0, 1, 2),
    )

    # =========================================================================
    # SLIDE 6: 4. RESULTADOS EXP. 1 — GENIMAGE SD v1.4 Y ROBUSTEZ + FIG 6
    # =========================================================================
    s6 = prs.slides.add_slide(blank)
    set_slide_bg(s6, C_IVORY)
    add_header_and_footer(
        s6, "4 · Resultados Experimento 1 — GenImage SD v1.4 y Robustez",
        "Ablación in-domain, degradación post-procesado y salto zero-shot a P2", slide_num=6
    )

    e1_headers = [
        "Modelo (desde cero)", "Clean AUC", "Clean EER", "4-Quad AUC",
        "JPEG Q=50", "Resize 0,5×", "OOD Pix2Pix", "OOD DDIM"
    ]
    e1_rows = [
        ["rgb_only (2,97 M)", "0,9603", "11,07 %", "0,9772", "0,9117", "0,7981", "0,3849", "0,3762"],
        ["srm_only (2,98 M)", "0,9977", "1,00 %", "0,9983", "0,8512", "0,6091", "0,8056", "0,7016"],
        ["fft_only (1,53 M)", "0,9867", "5,47 %", "0,9988", "0,7706", "0,5385", "0,5298", "0,4574"],
        ["forensic_fusion (7,88 M)", "0,9997", "0,87 %", "0,9997", "0,8885", "0,7745", "0,7738", "0,5662"],
    ]
    e1_bold = {
        (0, 4), (0, 5),
        (1, 6), (1, 7),
        (3, 1), (3, 2), (3, 3),
    }
    style_table(
        s6, x=0.60, y=1.32, w=12.13, h=2.18,
        headers=e1_headers, rows=e1_rows,
        col_widths=[2.53, 1.32, 1.32, 1.40, 1.36, 1.40, 1.40, 1.40],
        font_size=11.2,
        bold_cells=e1_bold,
        highlight_rows={3},
    )

    # Abajo izquierda: fig6_adaptacion_compuertas_gates.png (aspect=2.279)
    add_picture_fit_box(
        s6, FIG_DIR / "fig6_adaptacion_compuertas_gates.png",
        box_x=0.60, box_y=3.68, box_w=7.45, box_h=3.26,
    )

    # Abajo derecha: 3 claves de lectura
    add_rect(s6, 8.25, 3.68, 4.48, 3.26, fill_color=C_CARD, border_color=C_BORDER)
    add_rect(s6, 8.25, 3.68, 4.48, 0.08, fill_color=C_TERRACOTTA, rounded=False)
    add_textbox(s6, 8.45, 3.86, 4.10, 0.34, text="Lectura física de las compuertas", font_size=14.0, color=C_TERRACOTTA, bold=True)
    add_bullets_box(
        s6, 8.45, 4.28, 4.10, 2.55,
        items=[
            ("En limpio (0,9997):", "92,3 % del peso va a SRM (0,48) y FFT (0,44)."),
            ("Bajo JPEG 50 / Resize:", "g_RGB sube solo de 0,08 → 0,54–0,57 y evita el colapso."),
            ("Salto a caras P2:", "gana SRM (0,8056) al anular el cambio de escena."),
        ],
        font_size=12.0, bullet_color=C_PETROL, space_after_pt=10,
    )

    # =========================================================================
    # SLIDE 7: 4. RESULTADOS EXP. 2 — CRUCE PIX2PIX <-> DDIM EN CELEBA
    # =========================================================================
    s7 = prs.slides.add_slide(blank)
    set_slide_bg(s7, C_IVORY)
    add_header_and_footer(
        s7, "4 · Resultados Experimento 2 — Cruce en Dominio Fijo (CelebA 64×64)",
        "Entrenamiento cruzado Pix2Pix ↔ DDIM con tablas JPEG Q≈75 igualadas", slide_num=7
    )

    e2_headers = [
        "Modelo", "Exp. 2A Clean\n(Pix2Pix)", "Exp. 2A\nJPEG Q=50",
        "Exp. 2A Cruzado\n(→ DDIM)", "Exp. 2B Clean\n(DDIM)", "Exp. 2B\nJPEG Q=50",
        "Exp. 2B Cruzado\n(→ Pix2Pix)"
    ]
    e2_rows = [
        ["rgb_only", "0,9855", "0,9562", "0,6477", "0,9037", "0,8479", "0,7536"],
        ["srm_only", "0,9871", "0,9497", "0,5981", "0,9508", "0,8722", "0,6119"],
        ["fft_only", "0,9047", "0,8162", "0,7285", "0,8257", "0,7298", "0,7595"],
        ["forensic_fusion", "0,9963", "0,9711", "0,5397", "0,9725", "0,9019", "0,6895"],
    ]
    e2_bold = {
        (2, 3), (2, 6),
        (3, 1), (3, 2), (3, 4), (3, 5),
    }
    style_table(
        s7, x=0.60, y=1.38, w=12.13, h=2.55,
        headers=e2_headers, rows=e2_rows,
        col_widths=[2.23, 1.65, 1.55, 1.75, 1.65, 1.55, 1.75],
        font_size=11.5,
        bold_cells=e2_bold,
        highlight_rows={2, 3},
    )

    # Síntesis científica en 3 tarjetas horizontales
    synth_cards = [
        (
            "1. Mismo Generador → Gana Fusión",
            "0,9963 (Pix2Pix) y 0,9725 (DDIM)",
            "Combina las 3 ramas con la mayor precisión y lidera también bajo compresión JPEG Q=50.",
            C_TERRACOTTA, C_CARD_TERRA,
        ),
        (
            "2. Cambio de Escena → Gana SRM",
            "0,8056 (ImageNet → CelebA, Exp. 1)",
            "Los 30 filtros de suma nula borran objetos y caras, conservando solo estadística local de ruido.",
            C_PETROL, C_CARD_ALT,
        ),
        (
            "3. Cambio de Generador → Gana FFT",
            "0,7285 (→DDIM) y 0,7595 (→Pix2Pix)",
            "Con dominio facial fijo y JPEG Q≈75 igualado, el espectro medio global transfiere entre GAN y Difusión.",
            C_TERRACOTTA, C_CARD_TERRA,
        ),
    ]
    for i, (c_head, c_metric, c_body, c_col, c_bg) in enumerate(synth_cards):
        cx = 0.60 + i * 4.11
        add_rect(s7, cx, 4.22, 3.91, 2.68, fill_color=c_bg, border_color=C_BORDER)
        add_rect(s7, cx, 4.22, 3.91, 0.08, fill_color=c_col, rounded=False)
        add_textbox(s7, cx + 0.18, 4.40, 3.55, 0.36, text=c_head, font_size=12.8, color=c_col, bold=True)
        add_textbox(s7, cx + 0.18, 4.82, 3.55, 0.34, text=c_metric, font_size=12.2, color=C_CHARCOAL, bold=True)
        add_textbox(s7, cx + 0.18, 5.26, 3.55, 1.45, text=c_body, font_size=11.5, color=C_GRAY)

    # =========================================================================
    # SLIDE 8: 4. EXPLICABILIDAD — MAPAS GRAD-CAM (FIG 4)
    # =========================================================================
    s8 = prs.slides.add_slide(blank)
    set_slide_bg(s8, C_IVORY)
    add_header_and_footer(
        s8, "4 · Explicabilidad Científica — Atribución Espacial y Espectral",
        "¿Dónde mira ForensicFusionNet en sus aciertos y en sus fallos?", slide_num=8
    )

    # Izquierda: fig4_gradcam_espacial_espectral_aciertos_fallos.png (aspect=1.230 -> 6.88 x 5.58)
    add_picture_fit_box(
        s8, FIG_DIR / "fig4_gradcam_espacial_espectral_aciertos_fallos.png",
        box_x=0.60, box_y=1.32, box_w=7.00, box_h=5.62,
    )

    # Derecha: 3 tarjetas limpias de análisis de casos
    cam_notes = [
        (
            "Aciertos (TN Real · TP Sintética)",
            "El Grad-CAM espacial evita el fondo semántico y activa micro-texturas; el Grad-CAM espectral concentra atención en anillos periféricos de alta frecuencia.",
            C_PETROL, C_CARD_ALT,
        ),
        (
            "Falsa Alarma (FP — Real clasificada IA)",
            "Aparece en parches reales con desenfoque óptico o bloques JPEG intensos que imitan la pérdida sintética de grano.",
            C_TERRACOTTA, C_CARD_TERRA,
        ),
        (
            "Fuga Forense (FN — IA clasificada Real)",
            "Ocurre en texturas estocásticas muy densas de un parche aislado; se corrige al evaluar los 4 cuadrantes (EER baja a 0,40 %).",
            C_CHARCOAL, C_CARD,
        ),
    ]
    for i, (n_head, n_body, n_col, n_bg) in enumerate(cam_notes):
        ny = 1.32 + i * 1.92
        add_rect(s8, 7.85, ny, 4.88, 1.74, fill_color=n_bg, border_color=C_BORDER)
        add_rect(s8, 7.85, ny, 0.09, 1.74, fill_color=n_col, rounded=False)
        add_textbox(s8, 8.08, ny + 0.16, 4.48, 0.34, text=n_head, font_size=13.0, color=n_col, bold=True)
        add_textbox(s8, 8.08, ny + 0.56, 4.48, 1.05, text=n_body, font_size=11.6, color=C_CHARCOAL)

    # =========================================================================
    # SLIDE 9: 5. CONCLUSIONES Y PASO A DEMO EN VIVO (FONDO OSCURO #1E2321)
    # =========================================================================
    s9 = prs.slides.add_slide(blank)
    set_slide_bg(s9, C_SLATE)
    add_header_and_footer(
        s9, "5 · Conclusiones, Limitaciones y Demostración Interactiva",
        "Síntesis del estudio y paso a la consola forense en vivo", slide_num=9, dark=True
    )

    # Columna izquierda: 3 Conclusiones concretas
    add_rect(s9, 0.60, 1.42, 6.05, 5.35, fill_color=C_SLATE_CARD, border_color=C_SLATE_LINE)
    add_rect(s9, 0.60, 1.42, 6.05, 0.08, fill_color=C_PETROL, rounded=False)
    add_textbox(s9, 0.88, 1.66, 5.5, 0.38, text="Tres conclusiones demostradas", font_size=16, color=C_IVORY, bold=True)
    add_bullets_box(
        s9, 0.88, 2.22, 5.50, 4.30,
        items=[
            ("1. Pipeline físico sin artefactos:", "parches nativos 64×64 y stem stride=1 logran AUC = 0,9997 desde cero."),
            ("2. Complementariedad real:", "RGB resiste JPEG, SRM transfiere entre escenas (0,8056) y FFT cruza generadores (0,7595)."),
            ("3. Atención interpretable:", "GatedAttentionFusion reequilibra sola las ramas cuando se pierden altas frecuencias."),
        ],
        font_size=13.2, lead_color=C_IVORY, body_color=C_MUTED_CREAM, bullet_color=C_PETROL, space_after_pt=18,
    )

    # Columna derecha arriba: 2 Limitaciones honestas
    add_rect(s9, 6.90, 1.42, 5.83, 2.75, fill_color=C_SLATE_CARD, border_color=C_SLATE_LINE)
    add_rect(s9, 6.90, 1.42, 5.83, 0.08, fill_color=C_TERRACOTTA, rounded=False)
    add_textbox(s9, 7.16, 1.64, 5.3, 0.36, text="Limitaciones honestas", font_size=15.5, color=C_IVORY, bold=True)
    add_bullets_box(
        s9, 7.16, 2.12, 5.32, 1.90,
        items=[
            ("Umbral sensible en OOD:", "saltar de difusión con VAE a DDIM en píxeles exige recalibrar τ (≈ 0,20)."),
            ("Pérdida física irreversible:", "un reescalado 0,5× borra la banda alta y limita las ramas SRM y FFT."),
        ],
        font_size=12.5, lead_color=C_IVORY, body_color=C_MUTED_CREAM, bullet_color=C_TERRACOTTA, space_after_pt=12,
    )

    # Columna derecha abajo: Llamada a Demo en Vivo app.py
    add_rect(s9, 6.90, 4.42, 5.83, 2.35, fill_color=C_TERRACOTTA, border_color=None)
    add_textbox(
        s9, 7.18, 4.60, 5.3, 0.34,
        text="DEMOSTRACIÓN EN VIVO  ·  app.py", font_size=12.0, color=C_IVORY, bold=True
    )
    add_textbox(
        s9, 7.18, 5.00, 5.30, 1.55,
        text="1. Imagen SD v1.4 limpia → compuertas SRM + FFT (92 %)\n"
             "2. Slider JPEG 100 → 50 → subida dinámica de rama RGB\n"
             "3. Rostros 64×64 de Práctica 2 (Pix2Pix y DDIM)",
        font_size=12.8, color=C_IVORY, bold=True,
    )

    prs.save(str(OUT_PPTX))
    return OUT_PPTX


def verify_deck(pptx_path: Path) -> None:
    """Verifica número de slides, límites del lienzo y preservación exacta de aspect ratio."""
    prs = Presentation(str(pptx_path))
    assert len(prs.slides) == 9, f"Se esperaban 9 diapositivas, encontradas {len(prs.slides)}"

    w_emu = prs.slide_width
    h_emu = prs.slide_height
    pic_count = 0

    for s_idx, slide in enumerate(prs.slides, start=1):
        for shp in slide.shapes:
            assert shp.left >= -1000 and shp.top >= -1000, f"Slide {s_idx}: shape fuera de borde sup/izq"
            assert shp.left + shp.width <= w_emu + 5000, f"Slide {s_idx}: shape desborda ancho"
            assert shp.top + shp.height <= h_emu + 5000, f"Slide {s_idx}: shape desborda alto"
            if shp.shape_type == 13:  # PICTURE
                pic_count += 1
                blob_im = Image.open(__import__("io").BytesIO(shp.image.blob))
                orig_ar = blob_im.size[0] / float(blob_im.size[1])
                rend_ar = shp.width / float(shp.height)
                assert abs(orig_ar - rend_ar) < 1e-3, (
                    f"Slide {s_idx}: aspect ratio deformado ({rend_ar:.4f} vs {orig_ar:.4f})"
                )

    print(
        f"OK -> {pptx_path.name} generado y verificado: {len(prs.slides)} diapositivas (16:9), "
        f"{pic_count} figuras reales incrustadas sin deformación ni desbordes."
    )


if __name__ == "__main__":
    out = build_deck()
    verify_deck(out)
