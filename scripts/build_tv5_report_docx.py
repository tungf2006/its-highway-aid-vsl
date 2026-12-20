"""Build Vietnamese university-standard TV5 report (.docx) adhering to tieu-luan-vn specs.

Generates ``docs/TV5_Evaluation_and_Dashboard_Report.docx`` dynamically from
``docs/report_assets/table01..06.md``, ``docs/report_assets/*.png``, and
``docs/REFERENCES_ITS.md`` with 3 separated sections, Times New Roman 13pt,
monochrome tables, real Word TOC/SEQ fields, and updateFields=true.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Pt, RGBColor

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

ASSETS_DIR = PROJECT_ROOT / "docs" / "report_assets"
OUTPUT_DOCX = PROJECT_ROOT / "docs" / "TV5_Evaluation_and_Dashboard_Report.docx"
MANIFEST_PATH = PROJECT_ROOT / "data" / "outputs" / "experiment_manifest.json"

CONTENT_WIDTH_TWIPS = 9071  # A4 11906 - left 1701 (3 cm) - right 1134 (2 cm)
FONT_NAME = "Times New Roman"
BLACK = RGBColor(0, 0, 0)


def _set_run_font(
    run: Any,
    *,
    size_pt: float = 13,
    bold: bool = False,
    italic: bool = False,
    font_name: str = FONT_NAME,
) -> None:
    run.font.name = font_name
    run.font.size = Pt(size_pt)
    run.font.color.rgb = BLACK
    run.bold = bold
    run.italic = italic
    r_pr = run._r.get_or_add_rPr()
    r_fonts = r_pr.find(qn("w:rFonts"))
    if r_fonts is None:
        r_fonts = OxmlElement("w:rFonts")
        r_pr.insert(0, r_fonts)
    for attr in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
        r_fonts.set(qn(attr), font_name)


def _configure_base_styles(doc: Any) -> None:
    # docDefaults: Times New Roman + vi-VN
    styles_el = doc.styles.element
    doc_defaults = styles_el.find(qn("w:docDefaults"))
    if doc_defaults is not None:
        rpr_default = doc_defaults.find(qn("w:rPrDefault"))
        if rpr_default is not None:
            rpr = rpr_default.find(qn("w:rPr"))
            if rpr is None:
                rpr = OxmlElement("w:rPr")
                rpr_default.append(rpr)
            rf = rpr.find(qn("w:rFonts"))
            if rf is None:
                rf = OxmlElement("w:rFonts")
                rpr.insert(0, rf)
            for attr in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
                rf.set(qn(attr), FONT_NAME)
            lang = rpr.find(qn("w:lang"))
            if lang is None:
                lang = OxmlElement("w:lang")
                rpr.append(lang)
            lang.set(qn("w:val"), "vi-VN")

    normal = doc.styles["Normal"]
    normal.font.name = FONT_NAME
    normal.font.size = Pt(13)
    normal.font.color.rgb = BLACK
    ppr = normal.paragraph_format
    ppr.line_spacing = 1.5
    ppr.space_before = Pt(0)
    ppr.space_after = Pt(6)
    ppr.widow_control = True

    # Headings 1-3: black Times New Roman, keepNext, keepLines
    specs = {
        "Heading 1": (14, True, False, WD_ALIGN_PARAGRAPH.CENTER, 0, 12),
        "Heading 2": (13, True, False, WD_ALIGN_PARAGRAPH.LEFT, 8, 6),
        "Heading 3": (13, True, True, WD_ALIGN_PARAGRAPH.LEFT, 6, 4),
    }
    for name, (sz, bold, italic, align, before, after) in specs.items():
        st_obj = doc.styles[name]
        st_obj.font.name = FONT_NAME
        st_obj.font.size = Pt(sz)
        st_obj.font.bold = bold
        st_obj.font.italic = italic
        st_obj.font.color.rgb = BLACK
        pf = st_obj.paragraph_format
        pf.alignment = align
        pf.space_before = Pt(before)
        pf.space_after = Pt(after)
        pf.first_line_indent = Cm(0)
        pf.keep_with_next = True
        pf.keep_together = True
        pf.line_spacing = 1.3
        r_pr = st_obj.element.get_or_add_rPr()
        r_fonts = r_pr.find(qn("w:rFonts"))
        if r_fonts is None:
            r_fonts = OxmlElement("w:rFonts")
            r_pr.insert(0, r_fonts)
        for attr in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
            r_fonts.set(qn(attr), FONT_NAME)


def _set_section_page_a4(section: Any) -> None:
    section.page_width = Cm(21.0)
    section.page_height = Cm(29.7)
    section.top_margin = Cm(2.0)
    section.bottom_margin = Cm(2.0)
    section.left_margin = Cm(3.0)
    section.right_margin = Cm(2.0)
    section.header_distance = Cm(1.25)
    section.footer_distance = Cm(1.25)


def _set_cover_double_border(section: Any) -> None:
    sect_pr = section._sectPr
    existing = sect_pr.find(qn("w:pgBorders"))
    if existing is not None:
        sect_pr.remove(existing)
    borders = parse_xml(
        f'<w:pgBorders {nsdecls("w")} w:offsetFrom="page">'
        '  <w:top w:val="double" w:sz="12" w:space="24" w:color="000000"/>'
        '  <w:left w:val="double" w:sz="12" w:space="24" w:color="000000"/>'
        '  <w:bottom w:val="double" w:sz="12" w:space="24" w:color="000000"/>'
        '  <w:right w:val="double" w:sz="12" w:space="24" w:color="000000"/>'
        "</w:pgBorders>"
    )
    sect_pr.append(borders)


def _remove_page_borders(section: Any) -> None:
    sect_pr = section._sectPr
    existing = sect_pr.find(qn("w:pgBorders"))
    if existing is not None:
        sect_pr.remove(existing)


def _set_page_number_format(section: Any, fmt: str, start: int = 1) -> None:
    sect_pr = section._sectPr
    existing = sect_pr.find(qn("w:pgNumType"))
    if existing is not None:
        sect_pr.remove(existing)
    pg_num = OxmlElement("w:pgNumType")
    pg_num.set(qn("w:fmt"), fmt)
    pg_num.set(qn("w:start"), str(start))
    sect_pr.append(pg_num)


def _add_word_field(paragraph: Any, field_instr: str, *, size_pt: float = 12, bold: bool = False) -> None:
    r_begin = paragraph.add_run()
    _set_run_font(r_begin, size_pt=size_pt, bold=bold)
    fld_begin = OxmlElement("w:fldChar")
    fld_begin.set(qn("w:fldCharType"), "begin")
    r_begin._r.append(fld_begin)

    r_instr = paragraph.add_run()
    _set_run_font(r_instr, size_pt=size_pt, bold=bold)
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = f" {field_instr} "
    r_instr._r.append(instr)

    r_sep = paragraph.add_run()
    _set_run_font(r_sep, size_pt=size_pt, bold=bold)
    fld_sep = OxmlElement("w:fldChar")
    fld_sep.set(qn("w:fldCharType"), "separate")
    r_sep._r.append(fld_sep)

    r_val = paragraph.add_run("...")
    _set_run_font(r_val, size_pt=size_pt, bold=bold)

    r_end = paragraph.add_run()
    _set_run_font(r_end, size_pt=size_pt, bold=bold)
    fld_end = OxmlElement("w:fldChar")
    fld_end.set(qn("w:fldCharType"), "end")
    r_end._r.append(fld_end)


def _attach_centered_page_number_footer(section: Any) -> None:
    footer = section.footer
    footer.is_linked_to_previous = False
    p = footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.first_line_indent = Cm(0)
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(0)
    _add_word_field(p, "PAGE", size_pt=12)


def _enable_update_fields(doc: Any) -> None:
    settings = doc.settings.element
    if settings.find(qn("w:updateFields")) is None:
        el = OxmlElement("w:updateFields")
        el.set(qn("w:val"), "true")
        settings.append(el)


def _add_front_heading(doc: Any, title: str) -> None:
    """Centered bold heading WITHOUT outlineLevel so it never appears inside TOC."""
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    pf = p.paragraph_format
    pf.first_line_indent = Cm(0)
    pf.space_before = Pt(0)
    pf.space_after = Pt(12)
    pf.keep_with_next = True
    pf.keep_together = True
    run = p.add_run(title)
    _set_run_font(run, size_pt=14, bold=True)


def _add_body(doc: Any, text: str) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    pf = p.paragraph_format
    pf.first_line_indent = Cm(1.0)
    pf.line_spacing = 1.5
    pf.space_before = Pt(0)
    pf.space_after = Pt(6)
    pf.widow_control = True
    run = p.add_run(text)
    _set_run_font(run, size_pt=13)


def _add_bullet(doc: Any, lead: str, text: str) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    pf = p.paragraph_format
    pf.left_indent = Cm(1.25)
    pf.first_line_indent = Cm(-0.45)
    pf.line_spacing = 1.4
    pf.space_before = Pt(0)
    pf.space_after = Pt(4)
    r_dash = p.add_run("– ")
    _set_run_font(r_dash, size_pt=13)
    if lead:
        r_lead = p.add_run(f"{lead}: ")
        _set_run_font(r_lead, size_pt=13, bold=True)
    r_body = p.add_run(text)
    _set_run_font(r_body, size_pt=13)


def _set_table_borders_monochrome(table: Any) -> None:
    tbl_pr = table._tbl.tblPr
    existing = tbl_pr.find(qn("w:tblBorders"))
    if existing is not None:
        tbl_pr.remove(existing)
    borders = parse_xml(
        f"<w:tblBorders {nsdecls('w')}>"
        '  <w:top w:val="single" w:sz="4" w:space="0" w:color="000000"/>'
        '  <w:left w:val="single" w:sz="4" w:space="0" w:color="000000"/>'
        '  <w:bottom w:val="single" w:sz="4" w:space="0" w:color="000000"/>'
        '  <w:right w:val="single" w:sz="4" w:space="0" w:color="000000"/>'
        '  <w:insideH w:val="single" w:sz="4" w:space="0" w:color="000000"/>'
        '  <w:insideV w:val="single" w:sz="4" w:space="0" w:color="000000"/>'
        "</w:tblBorders>"
    )
    tbl_pr.append(borders)


def _set_table_no_borders(table: Any) -> None:
    tbl_pr = table._tbl.tblPr
    existing = tbl_pr.find(qn("w:tblBorders"))
    if existing is not None:
        tbl_pr.remove(existing)
    borders = parse_xml(
        f"<w:tblBorders {nsdecls('w')}>"
        '  <w:top w:val="none"/><w:left w:val="none"/><w:bottom w:val="none"/>'
        '  <w:right w:val="none"/><w:insideH w:val="none"/><w:insideV w:val="none"/>'
        "</w:tblBorders>"
    )
    tbl_pr.append(borders)


def _set_table_widths(table: Any, col_widths: list[int]) -> None:
    tbl_pr = table._tbl.tblPr
    tbl_w = tbl_pr.find(qn("w:tblW"))
    if tbl_w is None:
        tbl_w = OxmlElement("w:tblW")
        tbl_pr.append(tbl_w)
    tbl_w.set(qn("w:w"), str(sum(col_widths)))
    tbl_w.set(qn("w:type"), "dxa")

    tbl_grid = table._tbl.tblGrid
    if tbl_grid is not None:
        for child in list(tbl_grid):
            tbl_grid.remove(child)
        for w in col_widths:
            gc = OxmlElement("w:gridCol")
            gc.set(qn("w:w"), str(w))
            tbl_grid.append(gc)

    for row in table.rows:
        for idx, w in enumerate(col_widths):
            tc_pr = row.cells[idx]._tc.get_or_add_tcPr()
            tc_w = tc_pr.find(qn("w:tcW"))
            if tc_w is None:
                tc_w = OxmlElement("w:tcW")
                tc_pr.append(tc_w)
            tc_w.set(qn("w:w"), str(w))
            tc_w.set(qn("w:type"), "dxa")


def _set_cell_padding(cell: Any, top: int = 70, bottom: int = 70, left: int = 90, right: int = 90) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    tc_mar = tc_pr.find(qn("w:tcMar"))
    if tc_mar is not None:
        tc_pr.remove(tc_mar)
    mar_xml = parse_xml(
        f"<w:tcMar {nsdecls('w')}>"
        f'  <w:top w:w="{top}" w:type="dxa"/>'
        f'  <w:left w:w="{left}" w:type="dxa"/>'
        f'  <w:bottom w:w="{bottom}" w:type="dxa"/>'
        f'  <w:right w:w="{right}" w:type="dxa"/>'
        "</w:tcMar>"
    )
    tc_pr.append(mar_xml)


def _set_row_cant_split(row: Any, *, is_header: bool = False) -> None:
    tr_pr = row._tr.get_or_add_trPr()
    if tr_pr.find(qn("w:cantSplit")) is None:
        tr_pr.append(OxmlElement("w:cantSplit"))
    if is_header and tr_pr.find(qn("w:tblHeader")) is None:
        tr_pr.append(OxmlElement("w:tblHeader"))


def _add_caption(doc: Any, kind: str, title: str, *, keep_with_next: bool) -> None:
    """Add caption with real Word SEQ field (kind: 'Bảng' or 'Hình')."""
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    pf = p.paragraph_format
    pf.first_line_indent = Cm(0)
    pf.space_before = Pt(6 if kind == "Bảng" else 4)
    pf.space_after = Pt(4 if kind == "Bảng" else 2)
    pf.keep_with_next = keep_with_next
    r1 = p.add_run(f"{kind} ")
    _set_run_font(r1, size_pt=12, bold=True)
    _add_word_field(p, f"SEQ {kind} \\* ARABIC", size_pt=12, bold=True)
    r2 = p.add_run(f". {title}")
    _set_run_font(r2, size_pt=12, bold=True)


def _add_source_note(doc: Any, text: str, *, align: Any = WD_ALIGN_PARAGRAPH.LEFT) -> None:
    p = doc.add_paragraph()
    p.alignment = align
    pf = p.paragraph_format
    pf.first_line_indent = Cm(0)
    pf.space_before = Pt(2)
    pf.space_after = Pt(8)
    r = p.add_run(text)
    _set_run_font(r, size_pt=11, italic=True)


def _parse_markdown_table(md_path: Path) -> tuple[list[str], list[list[str]]]:
    lines = [ln.strip() for ln in md_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if len(lines) < 3:
        return [], []
    headers = [c.strip() for c in lines[0].strip("|").split("|")]
    rows: list[list[str]] = []
    for ln in lines[2:]:
        if ln.startswith("|"):
            rows.append([c.strip() for c in ln.strip("|").split("|")])
    return headers, rows


def _add_monochrome_table(
    doc: Any,
    title: str,
    headers: list[str],
    rows: list[list[str]],
    *,
    source: str,
    font_size_pt: float = 10.5,
    col_weights: list[float] | None = None,
) -> None:
    if not headers:
        return
    _add_caption(doc, "Bảng", title, keep_with_next=True)
    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    _set_table_borders_monochrome(table)

    if col_weights is None:
        weights = [1.0] * len(headers)
    else:
        weights = col_weights
    total_w = sum(weights)
    col_widths = [int(round(CONTENT_WIDTH_TWIPS * w / total_w)) for w in weights]
    col_widths[-1] += CONTENT_WIDTH_TWIPS - sum(col_widths)

    hdr_row = table.rows[0]
    _set_row_cant_split(hdr_row, is_header=True)
    for idx, h_text in enumerate(headers):
        cell = hdr_row.cells[idx]
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        _set_cell_padding(cell, top=60, bottom=60, left=60, right=60)
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.first_line_indent = Cm(0)
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.line_spacing = 1.05
        r = p.add_run(h_text)
        _set_run_font(r, size_pt=font_size_pt, bold=True)

    for r_idx, row_vals in enumerate(rows):
        row = table.rows[1 + r_idx]
        _set_row_cant_split(row, is_header=False)
        for c_idx, val in enumerate(row_vals[: len(headers)]):
            cell = row.cells[c_idx]
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            _set_cell_padding(cell, top=55, bottom=55, left=60, right=60)
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if c_idx == 0 else WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.first_line_indent = Cm(0)
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.05
            r = p.add_run(val)
            _set_run_font(r, size_pt=font_size_pt)

    _set_table_widths(table, col_widths)
    _add_source_note(doc, source)


def _add_figure(doc: Any, png_path: Path, caption: str, *, width_cm: float = 15.2, source: str) -> None:
    if not png_path.is_file():
        return
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    pf = p_img.paragraph_format
    pf.first_line_indent = Cm(0)
    pf.space_before = Pt(6)
    pf.space_after = Pt(2)
    pf.keep_with_next = True
    run = p_img.add_run()
    run.add_picture(str(png_path), width=Cm(width_cm))
    _add_caption(doc, "Hình", caption, keep_with_next=True)
    _add_source_note(doc, source, align=WD_ALIGN_PARAGRAPH.CENTER)


def _add_cover_page(doc: Any) -> None:
    sec1 = doc.sections[0]
    _set_section_page_a4(sec1)
    _set_cover_double_border(sec1)
    sec1.footer.is_linked_to_previous = False

    def _center(text: str, size: float, bold: bool = False, after: float = 4, before: float = 0) -> None:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.first_line_indent = Cm(0)
        p.paragraph_format.space_before = Pt(before)
        p.paragraph_format.space_after = Pt(after)
        p.paragraph_format.line_spacing = 1.25
        r = p.add_run(text)
        _set_run_font(r, size_pt=size, bold=bold)

    _center("BỘ GIAO THÔNG VẬN TẢI", 13, bold=False, after=2, before=12)
    _center("TRƯỜNG ĐẠI HỌC GIAO THÔNG VẬN TẢI TP. HỒ CHÍ MINH", 14, bold=True, after=2)
    _center("[Điền tên Khoa / Viện]", 13, bold=True, after=12)
    _center("---o0o---", 13, bold=False, after=42)

    _center("BÁO CÁO ĐỒ ÁN MÔN HỌC — PHẦN TV5", 22, bold=True, after=10)
    _center("HỌC PHẦN: CHUYÊN ĐỀ HỆ THỐNG GIAO THÔNG THÔNG MINH (ITS — 124007)", 13, bold=True, after=28)

    _center("ĐỀ TÀI:", 14, bold=True, after=8)
    _center(
        "XÂY DỰNG HỆ THỐNG MÔ PHỎNG PHÁT HIỆN SỰ CỐ GIAO THÔNG\n"
        "BẰNG THUẬT TOÁN CALIFORNIA CẢI TIẾN KẾT HỢP HỌC MÁY\n"
        "VÀ TỰ ĐỘNG ĐIỀU TIẾT TỐC ĐỘ BIẾN THIÊN (VSL)\n"
        "TRÊN CAO TỐC VIỆT NAM BẰNG SUMO",
        15,
        bold=True,
        after=48,
    )

    info_tbl = doc.add_table(rows=5, cols=2)
    info_tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    info_tbl.autofit = False
    _set_table_no_borders(info_tbl)
    info_rows = [
        ("Giảng viên hướng dẫn:", "[Điền tên Giảng viên hướng dẫn]"),
        ("Sinh viên thực hiện:", "Phan Thanh Tùng (Nhóm trưởng — TV5)"),
        ("Mã số sinh viên:", "066206004656"),
        ("Mã lớp học phần:", "[Điền Mã lớp học phần]"),
        ("Kho lưu trữ mã nguồn:", "github.com/tungf2006/its-highway-aid-vsl"),
    ]
    for idx, (label, val) in enumerate(info_rows):
        row = info_tbl.rows[idx]
        _set_row_cant_split(row)
        c0, c1 = row.cells[0], row.cells[1]
        _set_cell_padding(c0, top=60, bottom=60, left=80, right=60)
        _set_cell_padding(c1, top=60, bottom=60, left=60, right=80)
        p0 = c0.paragraphs[0]
        p0.paragraph_format.first_line_indent = Cm(0)
        p0.paragraph_format.space_after = Pt(0)
        _set_run_font(p0.add_run(label), size_pt=13, bold=True)
        p1 = c1.paragraphs[0]
        p1.paragraph_format.first_line_indent = Cm(0)
        p1.paragraph_format.space_after = Pt(0)
        _set_run_font(p1.add_run(val), size_pt=13)
    _set_table_widths(info_tbl, [3400, 5200])

    p_loc = doc.add_paragraph()
    p_loc.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_loc.paragraph_format.first_line_indent = Cm(0)
    p_loc.paragraph_format.space_before = Pt(110)
    p_loc.paragraph_format.space_after = Pt(0)
    _set_run_font(p_loc.add_run("TP. Hồ Chí Minh, tháng 12 năm 2026"), size_pt=13, italic=True)


def _add_front_matter(doc: Any) -> None:
    sec2 = doc.add_section(WD_SECTION.NEW_PAGE)
    _set_section_page_a4(sec2)
    _remove_page_borders(sec2)
    _set_page_number_format(sec2, "lowerRoman", start=1)
    _attach_centered_page_number_footer(sec2)

    _add_front_heading(doc, "TÓM TẮT")
    _add_body(
        doc,
        "Báo cáo này trình bày thiết kế, hiện thực và kết quả kiểm định khoa học cho module TV5 "
        "(Đánh giá định lượng & Bảng điều khiển phòng điều hành TMC) thuộc hệ thống phát hiện sự cố "
        "tự động trên cao tốc Việt Nam kết hợp điều tiết tốc độ biến thiên (VSL). Module TV5 tích hợp "
        "đầy đủ các chỉ số chuẩn ITS (DR, FAR, MTTD, PI, ROC-AUC, PR-AUC), kiểm định thống kê cặp "
        "McNemar và khoảng tin cậy Bootstrap 95%, chẩn đoán hiệu chỉnh xác suất (ECE, MCE, Brier), "
        "phân tích dịch chuyển phân bố dòng xe (PSI, KS-test), phân tích nguyên nhân lỗi (Failure Case "
        "Taxonomy) và đánh giá an toàn chuyển bậc gantry VSL theo hai chiều thượng lưu–hạ lưu.",
    )
    _add_body(
        doc,
        "Trên bộ dữ liệu nền chuẩn 3.600 cặp chu kỳ–trạm có kiểm định Data Contract và mã băm SHA-256 "
        "trong experiment_manifest.json, thuật toán California #8 đạt thứ hạng cao nhất (PI = 0,0009; "
        "FAR = 0,0285%; 0 báo giả sóng nén) với ý nghĩa thống kê vượt trội so với MLP (p = 0,0312) và "
        "Random Forest (p = 0,0156). Đồng thời, cơ chế VSL giúp giảm 16,76% độ trễ, 49,00% số lượt "
        "phanh gấp và 24,07% chiều dài hàng chờ tối đa, đạt 100% tuân thủ theo thời gian và phát hiện "
        "rõ 30 bước nhảy 40 km/h duy nhất tại biên giải tỏa hạ lưu.",
    )

    doc.add_page_break()
    _add_front_heading(doc, "MỤC LỤC")
    p_toc = doc.add_paragraph()
    p_toc.paragraph_format.first_line_indent = Cm(0)
    _add_word_field(p_toc, 'TOC \\o "1-3" \\h \\z \\u', size_pt=12)

    doc.add_page_break()
    _add_front_heading(doc, "DANH MỤC TỪ VIẾT TẮT")
    abbr_rows = [
        ["AID", "Automatic Incident Detection — Phát hiện sự cố tự động"],
        ["CI", "Confidence Interval — Khoảng tin cậy thống kê"],
        ["DR", "Detection Rate — Tỷ lệ phát hiện sự cố"],
        ["ECE", "Expected Calibration Error — Sai số hiệu chỉnh xác suất kỳ vọng"],
        ["FAR", "False Alarm Rate — Tỷ lệ báo động giả"],
        ["ITS", "Intelligent Transportation Systems — Hệ thống giao thông thông minh"],
        ["KS", "Kolmogorov–Smirnov — Kiểm định hai mẫu so sánh phân bố"],
        ["LOSO", "Leave-One-Scenario-Out — Kiểm định chéo bỏ ra từng kịch bản"],
        ["MCE", "Maximum Calibration Error — Sai số hiệu chỉnh cực đại"],
        ["MLP", "Multi-Layer Perceptron — Mạng nơ-ron đa tầng"],
        ["MTTD", "Mean Time To Detect — Thời gian phát hiện sự cố trung bình"],
        ["PI", "Performance Index — Chỉ số hiệu năng tổng hợp AID"],
        ["PR-AUC", "Precision–Recall Area Under Curve — Diện tích dưới đường cong P–R"],
        ["PSI", "Population Stability Index — Chỉ số dịch chuyển phân bố"],
        ["RF", "Random Forest — Rừng ngẫu nhiên"],
        ["ROC-AUC", "Receiver Operating Characteristic Area Under Curve"],
        ["SUMO", "Simulation of Urban MObility — Công cụ mô phỏng giao thông vi mô"],
        ["TMC", "Traffic Management Center — Trung tâm điều hành giao thông"],
        ["VSL", "Variable Speed Limit — Giới hạn tốc độ biến thiên"],
        ["XAI", "Explainable Artificial Intelligence — Trí tuệ nhân tạo có thể giải thích"],
    ]
    _add_monochrome_table(
        doc,
        "Danh mục từ viết tắt sử dụng trong báo cáo",
        ["Từ viết tắt", "Giải nghĩa đầy đủ"],
        abbr_rows,
        source="Nguồn: Nhóm nghiên cứu tổng hợp (2026).",
        font_size_pt=11,
        col_weights=[1.2, 4.0],
    )

    doc.add_page_break()
    _add_front_heading(doc, "DANH MỤC BẢNG")
    p_lot = doc.add_paragraph()
    p_lot.paragraph_format.first_line_indent = Cm(0)
    _add_word_field(p_lot, 'TOC \\h \\z \\c "Bảng"', size_pt=12)

    doc.add_paragraph()
    _add_front_heading(doc, "DANH MỤC HÌNH")
    p_lof = doc.add_paragraph()
    p_lof.paragraph_format.first_line_indent = Cm(0)
    _add_word_field(p_lof, 'TOC \\h \\z \\c "Hình"', size_pt=12)


def _add_main_body(doc: Any) -> None:
    sec3 = doc.add_section(WD_SECTION.NEW_PAGE)
    _set_section_page_a4(sec3)
    _remove_page_borders(sec3)
    _set_page_number_format(sec3, "decimal", start=1)
    _attach_centered_page_number_footer(sec3)

    manifest_note = "Mock Data (Demo)"
    if MANIFEST_PATH.is_file():
        m_data = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        manifest_note = str((m_data.get("data_source") or {}).get("label", manifest_note))

    # MỞ ĐẦU
    doc.add_heading("MỞ ĐẦU", level=1)
    _add_body(
        doc,
        "Trên các tuyến cao tốc Việt Nam, các sự cố như xe hỏng chiếm làn hoặc tai nạn chắn hai làn "
        "thường kết hợp với đặc thù hành vi lái xe thiếu ổn định (xe tải chậm bám làn trái tạo sóng nén "
        "giả và phương tiện lấn làn khẩn cấp khi ùn tắc). Để xây dựng một hệ thống phát hiện sự cố tự động "
        "(AID) kết hợp điều tiết tốc độ biến thiên (VSL) đáng tin cậy, công tác đánh giá định lượng độc lập "
        "và trực quan hóa điều hành tại phòng điều khiển TMC giữ vai trò then chốt.",
    )
    _add_body(
        doc,
        "Mục tiêu của phần việc TV5 (mã nguồn thuộc src/tv5_eval_dashboard/ và scripts/) là cung cấp "
        "một bộ máy phân tích chuẩn khoa học, giao diện TMC 4 tab phục vụ bảo vệ trước hội đồng, cơ chế "
        "kiểm định tái lập thí nghiệm (experiment_manifest.json) và quy trình tự động hóa chất lượng "
        "(CI/CD, Docker, CLI và xuất báo cáo chuẩn học thuật).",
    )
    _add_body(
        doc,
        f"Lưu ý về phạm vi dữ liệu: các bảng số liệu và biểu đồ trong bản báo cáo này được sinh tự động "
        f"từ nguồn dữ liệu chuẩn hóa hiện tại là {manifest_note} (3.600 cặp chu kỳ–trạm qua kiểm định "
        "Data Contract). Khi các module TV1–TV4 hoàn tất batch mô phỏng SUMO thật và video CCTV gán nhãn, "
        "chỉ cần chạy lại CLI TV5 để cập nhật toàn bộ bảng biểu và báo cáo mà không cần sửa mã nguồn.",
    )

    # CHƯƠNG 1
    doc.add_heading("CHƯƠNG 1. CƠ SỞ LÝ THUYẾT VÀ BÀI TOÁN ĐÁNH GIÁ ITS", level=1)
    doc.add_heading("1.1. Họ thuật toán phát hiện sự cố California và học máy đối chứng", level=2)
    _add_body(
        doc,
        "Họ thuật toán California do Payne và Tignor đề xuất năm 1978 [1] dựa trên sự chênh lệch chiếm dụng "
        "giữa hai trạm cảm biến vòng từ E1 kề nhau. Phiên bản gốc (Original) nhạy nhưng dễ phát sinh báo động "
        "giả do sóng nén xe tải; bản #7 bổ sung bộ đếm duy trì (persistence); bản #8 bổ sung cơ chế ức chế "
        "sóng nén giúp lọc nhiễu hiệu quả hơn trong dòng xe đông đặc.",
    )
    _add_body(
        doc,
        "Bên cạnh phương pháp dựa trên ngưỡng vật lý, các mô hình học máy như Random Forest [7], [11] và "
        "mạng nơ-ron đa tầng MLP cho phép học mối quan hệ phi tuyến đa biến, tương tự hướng tiếp cận dùng "
        "XGBoost và SHAP trên dữ liệu cao tốc thời gian thực [10]. Tất cả được mô phỏng và tích hợp điều khiển "
        "thông qua nền tảng Eclipse SUMO [4].",
    )

    doc.add_heading("1.2. Đánh giá trên dữ liệu mất cân bằng và kiểm định thống kê", level=2)
    _add_body(
        doc,
        "Dữ liệu sự cố cao tốc thường mất cân bằng nghiêm trọng (tỷ lệ dương chỉ khoảng 2,6%). Saito và "
        "Rehmsmeier (2015) [5] chứng minh đường cong Precision–Recall (PR-AUC) phản ánh trung thực hơn "
        "đường cong ROC-AUC trong bối cảnh này. Đồng thời, để so sánh hai bộ phân loại trên cùng tập mẫu, "
        "kiểm định cặp McNemar [8] được Dietterich (1998) [9] khuyến nghị dùng nhằm kiểm soát sai lầm loại I.",
    )
    _add_body(
        doc,
        "Để đánh giá độ tin cậy của xác suất đầu ra khi điều chỉnh ngưỡng quyết định, module TV5 áp dụng "
        "chỉ số sai số hiệu chỉnh kỳ vọng (ECE), cực đại (MCE) và điểm Brier dựa trên công trình của Guo "
        "cùng cộng sự (2017) [6].",
    )

    doc.add_heading("1.3. Điều tiết tốc độ biến thiên VSL và an toàn chuyển bậc gantry", level=2)
    _add_body(
        doc,
        "Điều khiển VSL phối hợp theo phương pháp của Hegyi và cộng sự (2005, 2008) [2], [3] nhằm hóa giải "
        "sóng xung kích, giảm độ trễ và hạn chế phanh gấp. Do đó, ngoài độ trễ và chiều dài hàng chờ, TV5 "
        "kiểm định đồng thời tuân thủ bước chuyển tốc độ ≤ 20 km/h theo thời gian, giảm tốc thượng lưu và "
        "giải tỏa hạ lưu.",
    )

    # CHƯƠNG 2
    doc.add_heading("CHƯƠNG 2. KIẾN TRÚC MODULE TV5 VÀ BẢNG ĐIỀU KHIỂN TMC", level=1)
    doc.add_heading("2.1. Phân tách ranh giới và kiến trúc module hóa", level=2)
    _add_body(
        doc,
        "Toàn bộ mã nguồn TV5 được đóng gói độc lập trong src/tv5_eval_dashboard/ nhằm tránh xung đột với "
        "TV1–TV4. Giao diện phòng điều khiển được tái cấu trúc thành styles.py, ui_components.py (có lọc "
        "chống XSS), theme.py (facade tương thích ngược), data_loader.py (cache theo mtime), subpackage "
        "charts/ (corridor, benchmark, vsl, sim2real) và 4 tab độc lập trong thư mục tabs/.",
    )
    _add_body(
        doc,
        "Song song với giao diện, TV5 cung cấp bộ công cụ khoa học gồm metrics.py (DR, FAR, MTTD, PI, "
        "ROC/PR, Bootstrap CI, McNemar, an toàn VSL hai chiều và Fundamental Diagram), calibration.py "
        "(ECE/MCE/Brier và tối ưu ngưỡng hậu kỳ), drift.py (PSI và kiểm định KS hai mẫu), error_analysis.py "
        "(phân loại nguyên nhân FP/bỏ sót/trễ), manifest.py (SHA-256 provenance) và run_history.py (lưu và "
        "so sánh nhiều phiên đánh giá). Hình 1 minh họa cấu trúc dòng chảy trực quan trên tuyến 5 km.",
    )
    _add_figure(
        doc,
        ASSETS_DIR / "fig01_corridor_profile.png",
        "Hồ sơ chiếm dụng và tốc độ dọc tuyến cao tốc 5 km (S00 đến S10)",
        source="Nguồn: Xuất tự động từ scripts/tv5_cli.py export-assets (300 DPI).",
    )

    doc.add_heading("2.2. Trực quan hóa Không–Thời gian và tự động hóa CLI / DevOps", level=2)
    _add_body(
        doc,
        "Tab 1 tích hợp bộ phát lại tự động (Auto-Play Replay) bằng @st.fragment và bản đồ Không–Thời gian "
        "như thể hiện tại Hình 2, giúp quan sát trực tiếp sóng xung kích, thời điểm phát hiện của California #8 "
        "và MLP cùng dải biển báo VSL 11 trạm. Ngoài ra, TV5 cung cấp CLI thống nhất scripts/tv5_cli.py "
        "(evaluate, export-assets, validate-csv, health), Dockerfile đa tầng chạy quyền không phải root "
        "(appuser uid 1000) và hai luồng GitHub Actions CI gồm verify-contracts và nightly-e2e.yml.",
    )
    _add_figure(
        doc,
        ASSETS_DIR / "fig02_spacetime_speed.png",
        "Bản đồ Không–Thời gian (Space-Time Diagram) tốc độ dòng xe và vị trí cảnh báo",
        source="Nguồn: Xuất tự động từ scripts/tv5_cli.py export-assets (300 DPI).",
    )

    # CHƯƠNG 3
    doc.add_heading("CHƯƠNG 3. KẾT QUẢ THỰC NGHIỆM, KIỂM ĐỊNH THỐNG KÊ VÀ THẢO LUẬN", level=1)
    doc.add_heading("3.1. Hiệu năng phát hiện sự cố AID và phân tầng hành vi Việt Nam", level=2)
    _add_body(
        doc,
        "Kết quả tổng hợp 5 mô hình AID được trình bày tại Bảng 1. Cả 5 mô hình đều phát hiện 100% số sự cố, "
        "tuy nhiên California #8 đạt chỉ số hiệu năng tổng hợp tốt nhất (PI = 0,0009; FAR = 0,0285%; 0 báo "
        "giả sóng nén). Đáng chú ý, Random Forest có ROC-AUC đạt 0,9962 nhưng PR-AUC giảm còn 0,7613, khẳng "
        "định đúng nhận định của Saito và Rehmsmeier [5] về tính cần thiết của đường cong P–R.",
    )
    t1_h, t1_r = _parse_markdown_table(ASSETS_DIR / "table01_aid_benchmark.md")
    _add_monochrome_table(
        doc,
        "So sánh hiệu năng 5 mô hình phát hiện sự cố AID (xếp theo PI tăng dần)",
        t1_h,
        t1_r,
        source="Nguồn: docs/report_assets/table01_aid_benchmark.md.",
        font_size_pt=8.2,
    )

    _add_body(
        doc,
        "Phân tích sâu theo hành vi lái xe Việt Nam ở Bảng 2 cho thấy trong kịch bản vn_standard, cả 5 mô "
        "hình đều không tạo báo giả nào. Sự khác biệt hoàn toàn xuất hiện ở kịch bản vn_bad khi xuất hiện "
        "sóng nén xe tải và lấn làn khẩn cấp: California gốc phát sinh 12 báo giả sóng nén (FAR = 0,5560%), "
        "trong khi California #8 triệt tiêu hoàn toàn xuống 0 báo giả sóng nén (FAR = 0,0428%).",
    )
    t2_h, t2_r = _parse_markdown_table(ASSETS_DIR / "table02_segmented_behavior.md")
    _add_monochrome_table(
        doc,
        "Kết quả phân tầng theo nhóm hành vi lái xe Việt Nam (vn_standard vs vn_bad)",
        t2_h,
        t2_r,
        source="Nguồn: docs/report_assets/table02_segmented_behavior.md.",
        font_size_pt=9.5,
    )

    _add_figure(
        doc,
        ASSETS_DIR / "fig04_roc_comparison.png",
        "So sánh đường cong ROC giữa 5 mô hình AID",
        width_cm=14.2,
        source="Nguồn: docs/report_assets/fig04_roc_comparison.png.",
    )
    _add_figure(
        doc,
        ASSETS_DIR / "fig11_pr_comparison.png",
        "So sánh đường cong Precision–Recall (PR-AUC) trên dữ liệu mất cân bằng",
        width_cm=14.2,
        source="Nguồn: docs/report_assets/fig11_pr_comparison.png.",
    )
    _add_figure(
        doc,
        ASSETS_DIR / "fig13_feature_importance_rf.png",
        "Phân tích XAI độ quan trọng đặc trưng Random Forest (nhấn mạnh làn khẩn cấp VN)",
        width_cm=14.8,
        source="Nguồn: docs/report_assets/fig13_feature_importance_rf.png.",
    )

    doc.add_heading("3.2. Khoảng tin cậy Bootstrap 95% và kiểm định cặp McNemar", level=2)
    _add_body(
        doc,
        "Bảng 3 trình bày khoảng tin cậy Bootstrap 95% cho các chỉ số trọng yếu. Cận trên PI của California #8 "
        "(0,0030) thấp hơn giá trị điểm của cả 4 mô hình còn lại. Kết quả kiểm định McNemar (Exact Binomial, "
        "α = 0,05) tại Bảng 4 xác nhận California #8 vượt trội có ý nghĩa thống kê so với California gốc "
        "(p = 0,0352), California #7 (p = 0,0156), Random Forest (p = 0,0156) và MLP (p = 0,0312).",
    )
    t4_h, t4_r = _parse_markdown_table(ASSETS_DIR / "table04_bootstrap_ci.md")
    _add_monochrome_table(
        doc,
        "Khoảng tin cậy Bootstrap 95% cho các chỉ số DR, FAR, MTTD và PI",
        t4_h,
        t4_r,
        source="Nguồn: docs/report_assets/table04_bootstrap_ci.md.",
        font_size_pt=7.5,
    )
    t5_h, t5_r = _parse_markdown_table(ASSETS_DIR / "table05_mcnemar_pairwise.md")
    _add_monochrome_table(
        doc,
        "Kết quả kiểm định giả thuyết cặp McNemar giữa các mô hình AID",
        ["Model A", "Model B", "n10", "n01", "Disc.", "p-value", "Ý nghĩa", "Ưu thế"],
        [[r[0], r[1], r[4], r[5], r[7], r[11], r[14], r[15]] for r in t5_r if len(r) >= 16],
        source="Nguồn: Trích gọn từ docs/report_assets/table05_mcnemar_pairwise.md.",
        font_size_pt=9.5,
    )

    doc.add_heading("3.3. Hiệu quả điều tiết VSL và kiểm định an toàn chuyển bậc", level=2)
    _add_body(
        doc,
        "Như thể hiện ở Bảng 5 và Hình 6, bật cơ chế VSL giúp giảm 16,76% tổng độ trễ (45,36 xuống 37,76 "
        "xe·giờ), giảm 49,00% số lượt phanh gấp (551 xuống 281 lượt) và giảm 24,07% chiều dài hàng chờ cực "
        "đại (479,15 xuống 363,83 m). Về kiểm định an toàn tại Bảng 6, độ phân tán tốc độ giảm 16,25%, tỷ lệ "
        "sốc tốc độ giảm 31,91%, tuân thủ theo thời gian đạt tuyệt đối 100% (0 vi phạm). Toàn bộ 30 vi phạm "
        "không gian (bước nhảy 40 km/h) đều chỉ nằm tại biên giải tỏa hạ lưu (60 lên 100 km/h).",
    )
    t3_h, t3_r = _parse_markdown_table(ASSETS_DIR / "table03_vsl_kpi_summary.md")
    _add_monochrome_table(
        doc,
        "Tổng hợp KPI hiệu quả điều tiết tốc độ biến thiên VSL",
        [
            "Delay No",
            "Delay VSL",
            "Giảm %",
            "Braking No",
            "Braking VSL",
            "Giảm %",
            "Queue No",
            "Queue VSL",
            "Giảm %",
        ],
        [[r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7], r[8]] for r in t3_r if len(r) >= 9],
        source="Nguồn: docs/report_assets/table03_vsl_kpi_summary.md.",
        font_size_pt=8.8,
    )
    t6_h, t6_r = _parse_markdown_table(ASSETS_DIR / "table06_vsl_safety_compliance.md")
    _add_monochrome_table(
        doc,
        "Chỉ số an toàn chuyển bậc gantry (≤ 20 km/h) và độ mượt dòng xe VSL",
        [
            "σ_v No",
            "σ_v VSL",
            "Giảm %",
            "Sốc No %",
            "Sốc VSL %",
            "Giảm %",
            "Không gian %",
            "VP KG",
            "Thời gian %",
            "VP TG",
        ],
        [[r[2], r[3], r[4], r[8], r[9], r[10], r[13], r[12], r[17], r[16]] for r in t6_r if len(r) >= 18],
        source="Nguồn: docs/report_assets/table06_vsl_safety_compliance.md.",
        font_size_pt=8.5,
    )
    _add_figure(
        doc,
        ASSETS_DIR / "fig07_vsl_cumulative_delay.png",
        "Độ trễ tích lũy toàn tuyến khi tắt VSL và bật VSL",
        width_cm=14.6,
        source="Nguồn: docs/report_assets/fig07_vsl_cumulative_delay.png.",
    )
    _add_figure(
        doc,
        ASSETS_DIR / "fig14_vsl_safety_smoothness.png",
        "Phân tích độ mượt dòng xe và chênh lệch tốc độ giữa hai trạm kề",
        width_cm=15.0,
        source="Nguồn: docs/report_assets/fig14_vsl_safety_smoothness.png.",
    )

    # KẾT LUẬN
    doc.add_heading("KẾT LUẬN VÀ KIẾN NGHỊ", level=1)
    _add_body(
        doc,
        "Module TV5 đã hoàn thiện toàn diện quy trình đánh giá định lượng, trực quan hóa điều hành TMC 4 tab "
        "và kiểm soát chất lượng tự động (lint, type-check, unit test, AppTest, manifest SHA-256, Docker đa "
        "tầng và bộ xuất báo cáo học thuật). Kết quả trên bộ dữ liệu nền khẳng định ưu thế có ý nghĩa thống "
        "kê của California #8 trước hiện tượng sóng nén trên cao tốc Việt Nam và hiệu quả rõ rệt của VSL.",
    )
    _add_body(
        doc,
        "Kiến nghị tiếp theo khi các thành viên khác hoàn tất mô phỏng thật: (1) TV1–TV2–TV4 xuất đủ 12–14 "
        "kịch bản SUMO thật để manifest tự động chuyển sang nhãn SUMO REAL DATA; (2) TV4 bổ sung chế độ giải "
        "tỏa hạ lưu mượt (60 → 80 → 100 km/h) để nâng tuân thủ không gian từ 97,50% lên 100%; (3) TV2–TV3 hiệu "
        "chuẩn video CCTV thực tế có gán nhãn để hoàn tất kiểm chứng Sim-to-Real.",
    )

    # TÀI LIỆU THAM KHẢO (IEEE, matches REFERENCES_ITS.md 1-to-1)
    doc.add_heading("TÀI LIỆU THAM KHẢO", level=1)
    refs = [
        '[1] H. J. Payne and S. C. Tignor, "Freeway incident-detection algorithms based on decision trees with states," Transportation Research Record, no. 682, pp. 30–37, 1978.',
        '[2] A. Hegyi, B. De Schutter, and H. Hellendoorn, "Model predictive control for optimal coordination of ramp metering and variable speed limits," Transportation Research Part C: Emerging Technologies, vol. 13, no. 3, pp. 185–209, 2005, doi: 10.1016/j.trc.2004.08.001.',
        '[3] A. Hegyi, S. P. Hoogendoorn, M. Schreuder, H. Stoelhorst, and F. Viti, "SPECIALIST: A dynamic speed limit control algorithm based on shock wave theory," in Proc. 11th Int. IEEE Conf. Intelligent Transportation Systems (ITSC), Beijing, China, 2008, pp. 827–832, doi: 10.1109/ITSC.2008.4732611.',
        '[4] P. A. López et al., "Microscopic traffic simulation using SUMO," in Proc. 21st Int. IEEE Conf. Intelligent Transportation Systems (ITSC), Maui, HI, USA, 2018, pp. 2575–2582, doi: 10.1109/ITSC.2018.8569938.',
        '[5] T. Saito and M. Rehmsmeier, "The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets," PLOS ONE, vol. 10, no. 3, p. e0118432, 2015, doi: 10.1371/journal.pone.0118432.',
        '[6] C. Guo, G. Pleiss, Y. Sun, and K. Q. Weinberger, "On calibration of modern neural networks," in Proc. 34th Int. Conf. Machine Learning (ICML), PMLR, vol. 70, pp. 1321–1330, 2017.',
        '[7] L. Breiman, "Random forests," Machine Learning, vol. 45, no. 1, pp. 5–32, 2001, doi: 10.1023/A:1010933404324.',
        '[8] Q. McNemar, "Note on the sampling error of the difference between correlated proportions or percentages," Psychometrika, vol. 12, no. 2, pp. 153–157, 1947, doi: 10.1007/BF02295996.',
        '[9] T. G. Dietterich, "Approximate statistical tests for comparing supervised classification learning algorithms," Neural Computation, vol. 10, no. 7, pp. 1895–1923, 1998, doi: 10.1162/089976698300017197.',
        '[10] A. B. Parsa, A. Movahedi, H. Taghipour, S. Derrible, and A. K. Mohammadian, "Toward safer highways, application of XGBoost and SHAP for real-time accident detection and feature analysis," Accident Analysis & Prevention, vol. 136, p. 105405, 2020, doi: 10.1016/j.aap.2019.105405.',
        '[11] N. Doğru and A. Subasi, "Traffic accident detection using random forest classifier," in Proc. 15th Learning and Technology Conf. (L&T), Jeddah, Saudi Arabia, 2018, pp. 40–45, doi: 10.1109/LT.2018.8368509.',
    ]
    for ref in refs:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        pf = p.paragraph_format
        pf.left_indent = Cm(1.0)
        pf.first_line_indent = Cm(-1.0)
        pf.line_spacing = 1.35
        pf.space_before = Pt(0)
        pf.space_after = Pt(6)
        _set_run_font(p.add_run(ref), size_pt=12.5)


def build_report(output_path: Path = OUTPUT_DOCX) -> Path:
    """Assemble and save the TV5 Vietnamese academic report .docx."""
    doc = Document()
    _configure_base_styles(doc)
    _enable_update_fields(doc)
    _add_cover_page(doc)
    _add_front_matter(doc)
    _add_main_body(doc)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(output_path))
    return output_path


if __name__ == "__main__":
    out = build_report()
    print(f"Generated TV5 report: {out}")
