"""Reusable ReportLab layout helpers for the two PDF deliverables."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Iterable, Sequence
from xml.sax.saxutils import escape

import matplotlib
from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    BaseDocTemplate,
    Flowable,
    Frame,
    HRFlowable,
    Image,
    KeepTogether,
    NextPageTemplate,
    PageBreak,
    PageTemplate,
    Paragraph,
    Preformatted,
    Spacer,
    Table,
    TableStyle,
)

PAGE_WIDTH, PAGE_HEIGHT = A4
MARGIN_LEFT = MARGIN_RIGHT = 2.0 * cm
MARGIN_TOP = 2.35 * cm
MARGIN_BOTTOM = 1.95 * cm
CONTENT_WIDTH = PAGE_WIDTH - MARGIN_LEFT - MARGIN_RIGHT

TEAL = colors.HexColor("#0B4F4A")
TEAL_LIGHT = colors.HexColor("#E8F3F0")
TEAL_MID = colors.HexColor("#CBE6E1")
ACCENT = colors.HexColor("#C0392B")
GOLD = colors.HexColor("#C99A2E")
DARK = colors.HexColor("#203038")
MUTED = colors.HexColor("#5B6A72")
LIGHT = colors.HexColor("#F4F8F7")
GRID = colors.HexColor("#D7E2E6")
WHITE = colors.white

FONT_BODY = "Body"
FONT_HEADING = "Heading"
FONT_MONO = "Mono"


def register_fonts() -> None:
    """Register DejaVu fonts (shipped with Matplotlib) for PDF output."""
    if FONT_BODY in pdfmetrics.getRegisteredFontNames():
        return
    font_dir = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
    files = {
        "Body": "DejaVuSerif.ttf",
        "BodyBold": "DejaVuSerif-Bold.ttf",
        "BodyItalic": "DejaVuSerif-Italic.ttf",
        "BodyBoldItalic": "DejaVuSerif-BoldItalic.ttf",
        "Heading": "DejaVuSans.ttf",
        "HeadingBold": "DejaVuSans-Bold.ttf",
        "HeadingItalic": "DejaVuSans-Oblique.ttf",
        "HeadingBoldItalic": "DejaVuSans-BoldOblique.ttf",
        "Mono": "DejaVuSansMono.ttf",
        "MonoBold": "DejaVuSansMono-Bold.ttf",
    }
    for name, filename in files.items():
        pdfmetrics.registerFont(TTFont(name, str(font_dir / filename)))
    pdfmetrics.registerFontFamily(
        FONT_BODY,
        normal="Body",
        bold="BodyBold",
        italic="BodyItalic",
        boldItalic="BodyBoldItalic",
    )
    pdfmetrics.registerFontFamily(
        FONT_HEADING,
        normal="Heading",
        bold="HeadingBold",
        italic="HeadingItalic",
        boldItalic="HeadingBoldItalic",
    )
    pdfmetrics.registerFontFamily(
        FONT_MONO,
        normal="Mono",
        bold="MonoBold",
        italic="Mono",
        boldItalic="MonoBold",
    )


def make_styles() -> dict[str, ParagraphStyle]:
    register_fonts()
    base = getSampleStyleSheet()["Normal"]
    styles: dict[str, ParagraphStyle] = {}
    styles["body"] = ParagraphStyle(
        "BodyText",
        parent=base,
        fontName=FONT_BODY,
        fontSize=9.8,
        leading=13.6,
        alignment=TA_JUSTIFY,
        textColor=DARK,
        spaceAfter=5.2,
    )
    styles["body_left"] = ParagraphStyle(
        "BodyLeft",
        parent=styles["body"],
        alignment=TA_LEFT,
    )
    styles["equation"] = ParagraphStyle(
        "Equation",
        parent=base,
        fontName=FONT_BODY,
        fontSize=9.8,
        leading=14.0,
        alignment=TA_CENTER,
        textColor=DARK,
        spaceBefore=2,
        spaceAfter=6,
    )
    styles["small"] = ParagraphStyle(
        "Small",
        parent=base,
        fontName=FONT_BODY,
        fontSize=8.7,
        leading=11.8,
        alignment=TA_LEFT,
        textColor=DARK,
        spaceAfter=3,
    )
    styles["abstract"] = ParagraphStyle(
        "Abstract",
        parent=styles["body"],
        fontSize=9.7,
        leading=13.5,
        leftIndent=8,
        rightIndent=8,
        spaceAfter=7,
    )
    styles["caption"] = ParagraphStyle(
        "Caption",
        parent=base,
        fontName=FONT_BODY,
        fontSize=8.0,
        leading=10.4,
        alignment=TA_LEFT,
        textColor=MUTED,
        spaceBefore=2.5,
        spaceAfter=7,
    )
    styles["h1"] = ParagraphStyle(
        "H1",
        parent=base,
        fontName=FONT_HEADING,
        fontSize=14.0,
        leading=17.5,
        textColor=TEAL,
        spaceBefore=13,
        spaceAfter=2,
        keepWithNext=True,
    )
    styles["h2"] = ParagraphStyle(
        "H2",
        parent=base,
        fontName=FONT_HEADING,
        fontSize=11.0,
        leading=14.0,
        textColor=TEAL,
        spaceBefore=9,
        spaceAfter=2.5,
        keepWithNext=True,
    )
    styles["h3"] = ParagraphStyle(
        "H3",
        parent=base,
        fontName=FONT_HEADING,
        fontSize=9.8,
        leading=12.5,
        textColor=DARK,
        spaceBefore=6,
        spaceAfter=2,
        keepWithNext=True,
    )
    styles["bullet"] = ParagraphStyle(
        "Bullet",
        parent=styles["body"],
        leftIndent=13,
        bulletIndent=3,
        spaceAfter=2.2,
    )
    styles["bullet_small"] = ParagraphStyle(
        "BulletSmall",
        parent=styles["small"],
        leftIndent=13,
        bulletIndent=3,
        alignment=TA_LEFT,
        spaceAfter=1.5,
    )
    styles["reference"] = ParagraphStyle(
        "Reference",
        parent=base,
        fontName=FONT_BODY,
        fontSize=8.4,
        leading=10.9,
        textColor=DARK,
        leftIndent=14,
        firstLineIndent=-14,
        spaceAfter=2.4,
    )
    styles["table_cell"] = ParagraphStyle(
        "TableCell",
        parent=base,
        fontName=FONT_BODY,
        fontSize=8.15,
        leading=10.15,
        textColor=DARK,
    )
    styles["table_cell_small"] = ParagraphStyle(
        "TableCellSmall",
        parent=base,
        fontName=FONT_BODY,
        fontSize=7.35,
        leading=9.25,
        textColor=DARK,
    )
    styles["table_header"] = ParagraphStyle(
        "TableHeader",
        parent=base,
        fontName=FONT_HEADING,
        fontSize=7.55,
        leading=9.4,
        alignment=TA_CENTER,
        textColor=WHITE,
    )
    styles["table_header_small"] = ParagraphStyle(
        "TableHeaderSmall",
        parent=base,
        fontName=FONT_HEADING,
        fontSize=6.95,
        leading=8.7,
        alignment=TA_CENTER,
        textColor=WHITE,
    )
    styles["code"] = ParagraphStyle(
        "Code",
        parent=base,
        fontName=FONT_MONO,
        fontSize=8.1,
        leading=10.5,
        textColor=DARK,
        backColor=colors.HexColor("#F3F6F7"),
        borderColor=GRID,
        borderWidth=0.5,
        borderPadding=5,
        spaceBefore=4,
        spaceAfter=8,
    )
    styles["callout"] = ParagraphStyle(
        "Callout",
        parent=base,
        fontName=FONT_BODY,
        fontSize=8.8,
        leading=12.1,
        textColor=DARK,
        spaceAfter=2,
    )
    styles["cover_small"] = ParagraphStyle(
        "CoverSmall",
        parent=base,
        fontName=FONT_HEADING,
        fontSize=8.0,
        leading=11,
        textColor=WHITE,
    )
    return styles


class ContentBuilder:
    """Collect flowables with automatic table/figure numbering."""

    def __init__(self, styles: dict[str, ParagraphStyle]):
        self.styles = styles
        self.story: list[Flowable] = []
        self.table_count = 0
        self.figure_count = 0
        self.default_body_style = "body"

    # -- text -------------------------------------------------------------
    def h1(self, text: str) -> None:
        self.story.append(Paragraph(text, self.styles["h1"]))
        self.story.append(
            HRFlowable(
                width="100%",
                thickness=0.7,
                color=TEAL,
                spaceBefore=0,
                spaceAfter=7,
            )
        )

    def h2(self, text: str) -> None:
        self.story.append(Paragraph(text, self.styles["h2"]))

    def h3(self, text: str) -> None:
        self.story.append(Paragraph(text, self.styles["h3"]))

    def p(self, text: str, style: str | None = None) -> None:
        selected_style = style or self.default_body_style
        self.story.append(Paragraph(text, self.styles[selected_style]))

    def bullets(self, items: Iterable[str], small: bool = False) -> None:
        style = "bullet_small" if small else "bullet"
        for item in items:
            self.story.append(
                Paragraph(escape(item), self.styles[style], bulletText="•")
            )

    def numbered(self, items: Iterable[str]) -> None:
        for index, item in enumerate(items, start=1):
            self.story.append(
                Paragraph(escape(item), self.styles["bullet"], bulletText=f"{index}.")
            )

    def spacer(self, height_pt: float = 4) -> None:
        self.story.append(Spacer(1, height_pt))

    def page_break(self) -> None:
        self.story.append(PageBreak())

    # -- tables -----------------------------------------------------------
    def table(
        self,
        data: Sequence[Sequence[Any]],
        caption: str,
        col_widths_cm: Sequence[float] | None = None,
        header: bool = True,
        small: bool = False,
        right_cols: Iterable[int] = (),
        center_cols: Iterable[int] = (),
        keep_together: bool = True,
    ) -> int:
        self.table_count += 1
        cell_style = self.styles["table_cell_small" if small else "table_cell"]
        header_style = self.styles["table_header_small" if small else "table_header"]
        rows: list[list[Flowable]] = []
        for row_index, row in enumerate(data):
            output_row: list[Flowable] = []
            for cell in row:
                if isinstance(cell, Flowable):
                    output_row.append(cell)
                else:
                    style = header_style if (header and row_index == 0) else cell_style
                    output_row.append(Paragraph(escape(str(cell)), style))
            rows.append(output_row)
        if col_widths_cm is None:
            widths = [CONTENT_WIDTH / max(len(data[0]), 1)] * len(data[0])
        else:
            widths = [width * cm for width in col_widths_cm]
        table = Table(rows, colWidths=widths, repeatRows=1 if header else 0, hAlign="LEFT")
        commands: list[tuple[Any, ...]] = [
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("LEFTPADDING", (0, 0), (-1, -1), 4),
            ("RIGHTPADDING", (0, 0), (-1, -1), 4),
            ("TOPPADDING", (0, 0), (-1, -1), 3),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
            ("LINEBELOW", (0, 0), (-1, -1), 0.25, GRID),
            ("BOX", (0, 0), (-1, -1), 0.45, colors.HexColor("#B9CDD4")),
        ]
        if header:
            commands.extend(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), TEAL),
                    ("TEXTCOLOR", (0, 0), (-1, 0), WHITE),
                    ("LINEBELOW", (0, 0), (-1, 0), 0.8, TEAL),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [WHITE, colors.HexColor("#F3F8F6")]),
                ]
            )
        else:
            commands.append(("ROWBACKGROUNDS", (0, 0), (-1, -1), [WHITE, colors.HexColor("#F3F8F6")]))
        for column in right_cols:
            commands.append(("ALIGN", (column, 0), (column, -1), "RIGHT"))
        for column in center_cols:
            commands.append(("ALIGN", (column, 0), (column, -1), "CENTER"))
        table.setStyle(TableStyle(commands))
        caption_paragraph = Paragraph(
            f"<b>Table {self.table_count}.</b> {caption}", self.styles["caption"]
        )
        group: list[Flowable] = [caption_paragraph, table, Spacer(1, 3)]
        if keep_together:
            self.story.append(KeepTogether(group))
        else:
            self.story.extend(group)
        return self.table_count

    # -- figures ----------------------------------------------------------
    def figure(
        self,
        filename: Path,
        caption: str,
        width_cm: float = 16.0,
        max_height_cm: float = 18.0,
        keep_together: bool = True,
    ) -> int:
        self.figure_count += 1
        image = Image(str(filename))
        with PILImage.open(filename) as source:
            aspect = source.height / source.width
        width = min(width_cm * cm, CONTENT_WIDTH)
        height = width * aspect
        max_height = max_height_cm * cm
        if height > max_height:
            height = max_height
            width = height / aspect
        image.drawWidth = width
        image.drawHeight = height
        image.hAlign = "CENTER"
        caption_paragraph = Paragraph(
            f"<b>Figure {self.figure_count}.</b> {caption}", self.styles["caption"]
        )
        group: list[Flowable] = [image, Spacer(1, 1.5), caption_paragraph, Spacer(1, 5)]
        if keep_together:
            self.story.append(KeepTogether(group))
        else:
            self.story.extend(group)
        return self.figure_count

    # -- code and callouts ------------------------------------------------
    def code(self, text: str) -> None:
        self.story.append(Preformatted(text.strip("\n"), self.styles["code"]))

    def callout(self, title: str, body: str) -> None:
        cell = [
            Paragraph(f"<b>{escape(title)}</b>", self.styles["body_left"]),
            Spacer(1, 1),
            Paragraph(body, self.styles["callout"]),
        ]
        table = Table([[cell]], colWidths=[CONTENT_WIDTH], hAlign="LEFT")
        table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, -1), TEAL_LIGHT),
                    ("BOX", (0, 0), (-1, -1), 0.45, TEAL_MID),
                    ("LEFTPADDING", (0, 0), (-1, -1), 8),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                    ("TOPPADDING", (0, 0), (-1, -1), 6),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                ]
            )
        )
        self.story.append(KeepTogether([table, Spacer(1, 6)]))


class PdfReport:
    """Two-page-template PDF: a canvas-drawn cover and content pages."""

    def __init__(
        self,
        path: Path,
        title: str,
        author: str,
        subject: str,
        header_left: str,
        header_right: str,
        footer_left: str,
        cover_draw: Callable[[Any, Any], None],
    ):
        self.path = Path(path)
        self.title = title
        self.author = author
        self.subject = subject
        self.header_left = header_left
        self.header_right = header_right
        self.footer_left = footer_left
        self.cover_draw = cover_draw

    def _draw_cover(self, canvas, doc) -> None:  # noqa: ANN001
        self.cover_draw(canvas, doc)

    def _draw_content_page(self, canvas, doc) -> None:  # noqa: ANN001
        canvas.saveState()
        canvas.setFont(FONT_HEADING, 7.3)
        canvas.setFillColor(MUTED)
        baseline = PAGE_HEIGHT - 1.25 * cm
        canvas.drawString(MARGIN_LEFT, baseline, self.header_left)
        canvas.drawRightString(
            PAGE_WIDTH - MARGIN_RIGHT,
            baseline,
            self.header_right,
        )
        canvas.setStrokeColor(GRID)
        canvas.setLineWidth(0.5)
        canvas.line(
            MARGIN_LEFT,
            baseline - 0.25 * cm,
            PAGE_WIDTH - MARGIN_RIGHT,
            baseline - 0.25 * cm,
        )
        canvas.setFont(FONT_HEADING, 7.0)
        canvas.setFillColor(MUTED)
        footer_baseline = 1.05 * cm
        canvas.drawString(MARGIN_LEFT, footer_baseline, self.footer_left)
        canvas.drawRightString(
            PAGE_WIDTH - MARGIN_RIGHT,
            footer_baseline,
            f"Page {max(doc.page - 1, 1)}",
        )
        canvas.restoreState()

    def build(self, story: list[Flowable]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        doc = BaseDocTemplate(
            str(self.path),
            pagesize=A4,
            leftMargin=MARGIN_LEFT,
            rightMargin=MARGIN_RIGHT,
            topMargin=MARGIN_TOP,
            bottomMargin=MARGIN_BOTTOM,
            title=self.title,
            author=self.author,
            subject=self.subject,
            creator="ReportLab",
        )
        cover_frame = Frame(
            MARGIN_LEFT,
            MARGIN_BOTTOM,
            CONTENT_WIDTH,
            PAGE_HEIGHT - MARGIN_TOP - MARGIN_BOTTOM,
            id="cover",
            showBoundary=0,
        )
        content_frame = Frame(
            MARGIN_LEFT,
            MARGIN_BOTTOM,
            CONTENT_WIDTH,
            PAGE_HEIGHT - MARGIN_TOP - MARGIN_BOTTOM,
            id="content",
            showBoundary=0,
        )
        doc.addPageTemplates(
            [
                PageTemplate(
                    id="cover",
                    frames=[cover_frame],
                    onPage=self._draw_cover,
                    pagesize=A4,
                ),
                PageTemplate(
                    id="content",
                    frames=[content_frame],
                    onPage=self._draw_content_page,
                    pagesize=A4,
                ),
            ]
        )
        document_story = [
            NextPageTemplate("content"),
            Spacer(1, 1),
            PageBreak(),
            *story,
        ]
        doc.build(document_story)


def validate_pdf(path: Path) -> tuple[int, str]:
    """Return (page_count, first_bytes) and assert a valid PDF header."""
    data = Path(path).read_bytes()
    if not data.startswith(b"%PDF-"):
        raise ValueError(f"{path} is not a valid PDF file (bad header).")
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    return len(reader.pages), data[:8].decode("ascii", errors="replace")


def source_cover_styles(styles: dict[str, ParagraphStyle]) -> dict[str, ParagraphStyle]:
    """Convenience return for cover text that may be drawn with flowables."""
    return styles
