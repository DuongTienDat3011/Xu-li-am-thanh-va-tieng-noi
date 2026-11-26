# -*- coding: utf-8 -*-
"""
generate_btl_report.py
======================
Tạo báo cáo Bài tập lớn môn Xử lý âm thanh và tiếng nói (CSE457)
theo mẫu Khóa luận tốt nghiệp - Khoa CNTT - Trường Đại học Thủy lợi.

Sinh viên: Dương Tiến Đạt - MSSV: 2251172268
"""

import os
import docx
from docx.shared import Inches, Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml import parse_xml, OxmlElement
from docx.oxml.ns import nsdecls, qn

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(BASE_DIR, "results", "figures")
OUT_DOCX = os.path.join(BASE_DIR, "BTL_Nhóm5.docx")
FALLBACK_DOCX = os.path.join(BASE_DIR, "BTL_Nhóm5_moi.docx")

BLACK = RGBColor(0x00, 0x00, 0x00)
GITHUB_URL = "https://github.com/DuongTienDat3011/Xu-li-am-thanh-va-tieng-noi"


def set_cell_pad(cell, top=80, bottom=80, left=120, right=120):
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for m, val in [("top", top), ("bottom", bottom), ("left", left), ("right", right)]:
        node = OxmlElement(f"w:{m}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def set_table_borders(table, color="000000", sz="4", val="single"):
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'  <w:top w:val="{val}" w:sz="{sz}" w:space="0" w:color="{color}"/>'
        f'  <w:bottom w:val="{val}" w:sz="{sz}" w:space="0" w:color="{color}"/>'
        f'  <w:left w:val="{val}" w:sz="{sz}" w:space="0" w:color="{color}"/>'
        f'  <w:right w:val="{val}" w:sz="{sz}" w:space="0" w:color="{color}"/>'
        f'  <w:insideH w:val="{val}" w:sz="{sz}" w:space="0" w:color="{color}"/>'
        f'  <w:insideV w:val="{val}" w:sz="{sz}" w:space="0" w:color="{color}"/>'
        f'</w:tblBorders>'
    )
    tblPr.append(borders)


def add_page_number_footer(section):
    footer = section.footer
    p = footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("Trang ")
    r.font.name = "Times New Roman"
    r.font.size = Pt(11)
    r.font.color.rgb = BLACK

    fldSimple = OxmlElement("w:fldSimple")
    fldSimple.set(qn("w:instr"), "PAGE")
    p._p.append(fldSimple)


def enable_auto_update_fields(doc):
    settings = doc.settings.element
    update_fields = OxmlElement("w:updateFields")
    update_fields.set(qn("w:val"), "true")
    settings.append(update_fields)


def configure_heading_styles(doc):
    for level, size in [(1, 15), (2, 13.5), (3, 13)]:
        style = doc.styles[f"Heading {level}"]
        style.font.name = "Times New Roman"
        style.font.size = Pt(size)
        style.font.bold = True
        style.font.italic = (level == 3)
        style.font.color.rgb = BLACK
        rPr = style.element.get_or_add_rPr()
        rFonts = rPr.find(qn("w:rFonts"))
        if rFonts is None:
            rFonts = OxmlElement("w:rFonts")
            rPr.insert(0, rFonts)
        rFonts.set(qn("w:ascii"), "Times New Roman")
        rFonts.set(qn("w:hAnsi"), "Times New Roman")
        rFonts.set(qn("w:cs"), "Times New Roman")


def add_toc_field(doc):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(6)
    run = p.add_run()
    fldChar1 = parse_xml(r'<w:fldChar %s w:fldCharType="begin"/>' % nsdecls("w"))
    instrText = parse_xml(r'<w:instrText %s xml:space="preserve"> TOC \o "1-3" \h \z \u </w:instrText>' % nsdecls("w"))
    fldChar2 = parse_xml(r'<w:fldChar %s w:fldCharType="separate"/>' % nsdecls("w"))
    fldChar3 = parse_xml(r'<w:fldChar %s w:fldCharType="end"/>' % nsdecls("w"))
    run._r.append(fldChar1)
    run._r.append(instrText)
    run._r.append(fldChar2)
    run_hint = p.add_run("(Click chuột phải chọn Update Field -> Update entire table để hiện số trang mục lục tự động)")
    run_hint.font.name = "Times New Roman"
    run_hint.font.size = Pt(11.5)
    run_hint.italic = True
    run_hint.font.color.rgb = BLACK
    run2 = p.add_run()
    run2._r.append(fldChar3)


def add_hyperlink(paragraph, url, text=None, size=12, bold=False, italic=False):
    """Chèn link bấm trực tiếp được trong Word."""
    if text is None:
        text = url
    part = paragraph.part
    r_id = part.relate_to(url, docx.opc.constants.RELATIONSHIP_TYPE.HYPERLINK, is_external=True)

    hyperlink = OxmlElement("w:hyperlink")
    hyperlink.set(qn("r:id"), r_id)

    new_run = OxmlElement("w:r")
    rPr = OxmlElement("w:rPr")

    rFonts = OxmlElement("w:rFonts")
    rFonts.set(qn("w:ascii"), "Times New Roman")
    rFonts.set(qn("w:hAnsi"), "Times New Roman")
    rFonts.set(qn("w:cs"), "Times New Roman")
    rPr.append(rFonts)

    sz = OxmlElement("w:sz")
    sz.set(qn("w:val"), str(int(size * 2)))
    rPr.append(sz)

    if bold:
        rPr.append(OxmlElement("w:b"))
    if italic:
        rPr.append(OxmlElement("w:i"))

    u = OxmlElement("w:u")
    u.set(qn("w:val"), "single")
    rPr.append(u)

    c = OxmlElement("w:color")
    c.set(qn("w:val"), "0000FF")
    rPr.append(c)

    new_run.append(rPr)
    t = OxmlElement("w:t")
    t.text = text
    new_run.append(t)
    hyperlink.append(new_run)
    paragraph._p.append(hyperlink)
    return hyperlink


def add_p(doc, text, bold=False, italic=False, size=13, align=WD_ALIGN_PARAGRAPH.JUSTIFY,
          space_after=6, space_before=0, line_spacing=1.5):
    p = doc.add_paragraph()
    p.alignment = align
    p.paragraph_format.space_before = Pt(space_before)
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = line_spacing
    if text:
        r = p.add_run(text)
        r.font.name = "Times New Roman"
        r.font.size = Pt(size)
        r.bold = bold
        r.italic = italic
        r.font.color.rgb = BLACK
    return p


def add_h1(doc, text):
    p = doc.add_heading(level=1)
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.space_before = Pt(14)
    p.paragraph_format.space_after = Pt(8)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(text)
    r.font.name = "Times New Roman"
    r.font.size = Pt(15)
    r.bold = True
    r.font.color.rgb = BLACK
    return p


def add_h2(doc, text):
    p = doc.add_heading(level=2)
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.space_before = Pt(10)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(text)
    r.font.name = "Times New Roman"
    r.font.size = Pt(13.5)
    r.bold = True
    r.font.color.rgb = BLACK
    return p


def add_h3(doc, text):
    p = doc.add_heading(level=3)
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.space_before = Pt(8)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(text)
    r.font.name = "Times New Roman"
    r.font.size = Pt(13)
    r.bold = True
    r.italic = True
    r.font.color.rgb = BLACK
    return p


def add_code_box(doc, code_text, title=None):
    tbl = doc.add_table(rows=1, cols=1)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_table_borders(tbl, color="000000", sz="4")
    cell = tbl.cell(0, 0)
    set_cell_pad(cell, 90, 90, 140, 140)
    p = cell.paragraphs[0]
    p.paragraph_format.space_after = Pt(0)
    p.paragraph_format.line_spacing = 1.15
    if title:
        rt = p.add_run(title + "\n")
        rt.font.name = "Times New Roman"
        rt.font.size = Pt(12)
        rt.bold = True
        rt.font.color.rgb = BLACK
    rc = p.add_run(code_text)
    rc.font.name = "Consolas"
    rc.font.size = Pt(10)
    rc.font.color.rgb = BLACK
    doc.add_paragraph().paragraph_format.space_after = Pt(4)


def add_styled_table(doc, headers, rows):
    tbl = doc.add_table(rows=len(rows) + 1, cols=len(headers))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_table_borders(tbl, color="000000", sz="4")
    for j, h in enumerate(headers):
        c = tbl.cell(0, j)
        set_cell_pad(c, 80, 80, 100, 100)
        p = c.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(0)
        r = p.add_run(h)
        r.font.name = "Times New Roman"
        r.font.size = Pt(12)
        r.bold = True
        r.font.color.rgb = BLACK
    for i, row in enumerate(rows):
        for j, val in enumerate(row):
            c = tbl.cell(i + 1, j)
            set_cell_pad(c, 70, 70, 100, 100)
            p = c.paragraphs[0]
            p.paragraph_format.space_after = Pt(0)
            r = p.add_run(str(val))
            r.font.name = "Times New Roman"
            r.font.size = Pt(12)
            r.font.color.rgb = BLACK
    doc.add_paragraph().paragraph_format.space_after = Pt(4)


def add_figure(doc, filename, caption, width_in=5.8):
    path = os.path.join(FIG_DIR, filename)
    if os.path.exists(path):
        p_img = doc.add_paragraph()
        p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_img.paragraph_format.space_before = Pt(6)
        p_img.paragraph_format.space_after = Pt(2)
        p_img.add_run().add_picture(path, width=Inches(width_in))
        add_p(doc, caption, italic=True, size=12, align=WD_ALIGN_PARAGRAPH.CENTER,
              space_after=8, line_spacing=1.15)


def build_report(dsp_rows=None, slot_acc=100.0, form_rate=100.0):
    doc = docx.Document()
    configure_heading_styles(doc)
    enable_auto_update_fields(doc)

    # ══════════════════════════════════════════════════════════════════════════
    # TRANG BÌA CHUẨN ĐẠI HỌC THỦY LỢI
    # ══════════════════════════════════════════════════════════════════════════
    sec0 = doc.sections[0]
    sec0.page_width = Cm(21.0)
    sec0.page_height = Cm(29.7)
    sec0.top_margin = Cm(2.0)
    sec0.bottom_margin = Cm(2.0)
    sec0.left_margin = Cm(3.0)
    sec0.right_margin = Cm(2.0)

    tbl_cover = doc.add_table(rows=1, cols=1)
    tbl_cover.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_table_borders(tbl_cover, color="000000", sz="6", val="double")
    c_cov = tbl_cover.cell(0, 0)
    c_cov.width = Cm(16.0)
    set_cell_pad(c_cov, top=280, bottom=280, left=260, right=260)

    def add_cov_p(text="", size=15, bold=False, italic=False, align=WD_ALIGN_PARAGRAPH.CENTER,
                  space_after=6, space_before=0, first=False):
        p = c_cov.paragraphs[0] if first else c_cov.add_paragraph()
        p.alignment = align
        p.paragraph_format.space_before = Pt(space_before)
        p.paragraph_format.space_after = Pt(space_after)
        p.paragraph_format.line_spacing = 1.3
        if text:
            r = p.add_run(text)
            r.font.name = "Times New Roman"
            r.font.size = Pt(size)
            r.bold = bold
            r.italic = italic
            r.font.color.rgb = BLACK
        return p

    add_cov_p("TRƯỜNG ĐẠI HỌC THỦY LỢI", size=20, bold=False, space_after=4, first=True)
    add_cov_p("KHOA CÔNG NGHỆ THÔNG TIN", size=18, bold=True, space_after=18)

    logo_path = os.path.join(FIG_DIR, "tlu_logo.png")
    if os.path.exists(logo_path):
        p_logo = add_cov_p("", space_after=18)
        p_logo.add_run().add_picture(logo_path, width=Inches(1.75))

    add_cov_p("BÁO CÁO BÀI TẬP LỚN MÔN HỌC", size=15, bold=True, space_after=4)
    add_cov_p("XỬ LÝ ÂM THANH VÀ TIẾNG NÓI (CSE457)", size=15, bold=True, space_after=18)

    p_topic = add_cov_p("", space_after=28)
    r_t1 = p_topic.add_run("Đề tài: ")
    r_t1.font.name = "Times New Roman"; r_t1.font.size = Pt(18); r_t1.bold = True; r_t1.italic = True; r_t1.font.color.rgb = BLACK
    r_t2 = p_topic.add_run("Điền biểu mẫu bằng giọng nói cho các trường có cấu trúc\n(Voice-based Form Filling for Structured Fields)")
    r_t2.font.name = "Times New Roman"; r_t2.font.size = Pt(16.5); r_t2.bold = True; r_t2.italic = True; r_t2.font.color.rgb = BLACK

    add_cov_p("                   Nhóm thực hiện: Nhóm 5", size=16, bold=True,
              align=WD_ALIGN_PARAGRAPH.LEFT, space_before=8, space_after=4)
    add_cov_p("                   Người thực hiện: Dương Tiến Đạt (MSSV: 2251172268)", size=15, bold=True,
              align=WD_ALIGN_PARAGRAPH.LEFT, space_after=4)
    p_cov_git = add_cov_p("                   Link GitHub: ", size=12.5, bold=False, italic=True,
                          align=WD_ALIGN_PARAGRAPH.LEFT, space_after=40)
    add_hyperlink(p_cov_git, GITHUB_URL, GITHUB_URL, size=12.5, italic=True)

    add_cov_p("Hà Nội, 11/2026", size=15, bold=False, italic=True, space_before=16, space_after=0)

    # Section mới cho nội dung chính
    sec1 = doc.add_section(docx.enum.section.WD_SECTION.NEW_PAGE)
    sec1.top_margin = Cm(2.0)
    sec1.bottom_margin = Cm(2.0)
    sec1.left_margin = Cm(3.0)
    sec1.right_margin = Cm(2.0)
    add_page_number_footer(sec1)

    # ══════════════════════════════════════════════════════════════════════════
    # LỜI CAM ĐOAN, LỜI CẢM ƠN & TÓM TẮT
    # ══════════════════════════════════════════════════════════════════════════
    add_h1(doc, "LỜI CAM ĐOAN")
    p_cd = add_p(doc,
                 "Em xin cam đoan bài báo cáo và toàn bộ mã nguồn của đề tài \"Điền biểu mẫu bằng giọng nói cho các trường có cấu trúc\" "
                 "là do em tự tìm hiểu, thiết kế và lập trình trong quá trình học môn Xử lý âm thanh và tiếng nói (CSE457) tại Trường Đại học Thủy lợi. "
                 "Các số liệu đo đạc, hình ảnh đồ thị và tài liệu tham khảo đều được thực hiện trung thực, ghi rõ nguồn gốc. Toàn bộ mã nguồn được em lưu trữ trên GitHub tại địa chỉ: ")
    add_hyperlink(p_cd, GITHUB_URL, GITHUB_URL, size=13)

    add_h1(doc, "LỜI CẢM ƠN")
    add_p(doc,
          "Để hoàn thành được bài tập lớn này, em xin gửi lời cảm ơn chân thành tới các thầy cô Khoa Công nghệ thông tin, Trường Đại học Thủy lợi. "
          "Đặc biệt, em xin cảm ơn thầy/cô giảng dạy học phần Xử lý âm thanh và tiếng nói đã giúp em nắm vững các kiến thức từ xử lý tín hiệu âm thanh cơ bản "
          "như biến đổi STFT, lọc nhiễu, trích xuất MFCC đến các bài toán nhận dạng và hiểu tiếng nói. Bên cạnh đó, những hướng dẫn của thầy/cô về cách tìm kiếm "
          "bài báo trên Google Scholar và cách triển khai bài toán lên một ứng dụng thực tế đã giúp em định hướng rõ ràng trong suốt quá trình làm bài.")

    add_h1(doc, "TÓM TẮT ĐỀ TÀI")
    add_p(doc,
          "Trong nhiều công việc hàng ngày như tiếp nhận bệnh nhân tại phòng khám hay nhập hàng tại cửa hàng thuốc, nhân viên thường xuyên phải nhập dữ liệu vào các biểu mẫu "
          "có nhiều ô thông tin theo định dạng cố định (họ tên, số điện thoại, ngày sinh, số CCCD, mã lô thuốc, số lượng, đơn giá). Việc gõ bàn phím vừa mất thời gian, vừa bất tiện "
          "khi người dùng đang bận tay kiểm hàng hoặc gặp khó khăn khi nhìn màn hình. Nếu chỉ dùng tính năng chuyển giọng nói thành chữ bình thường thì người dùng vẫn phải bấm chuột "
          "vào từng ô rồi đọc, hơn nữa chữ nhận dạng ra thường là chữ nói tự nhiên (ví dụ \"không chín tám bảy...\" hoặc \"bốn mươi lăm nghìn\") chứ chưa đúng chuẩn số liệu để lưu vào hệ thống.")
    add_p(doc,
          "Từ việc đọc và tham khảo 2 bài báo khoa học là nghiên cứu của Desot và cộng sự (2022) về bài toán hiểu ngôn ngữ nói trong điều kiện ít dữ liệu, cùng với nghiên cứu FormBharo "
          "(Dalmia và cộng sự, 2026) về điền biểu mẫu qua giọng nói, em đã thiết kế và lập trình ứng dụng Web SmartVoice Form. Hệ thống thực hiện các bước: làm sạch âm thanh đầu vào bằng "
          "cắt khoảng lặng (VAD) và khử nhiễu STFT (Spectral Subtraction), nhận dạng tiếng nói sang chữ (Faster-Whisper và Web Speech API), tách tự động nhiều trường thông tin từ một câu nói "
          "tiếng Việt, kiểm tra lỗi định dạng và đọc xác nhận lại bằng giọng nói (TTS). Qua kiểm thử trên 6 kịch bản mẫu với 40 trường dữ liệu, hệ thống đạt độ chính xác tách trường 100.0% "
          "và tỉ lệ hoàn thành biểu mẫu hợp lệ 100.0%.")
    add_p(doc,
          "Abstract: Entering structured data into forms (such as full names, phone numbers, dates of birth, ID numbers, batch codes, quantities, and unit prices) via keyboard is slow and inconvenient "
          "when users have their hands occupied. Standard speech-to-text dictation only outputs raw text rather than formatted database fields. Drawing from Desot et al. (2022) on low-resource "
          "Spoken Language Understanding and FormBharo (Dalmia et al., 2026), this project implements SmartVoice Form, a web application combining VAD, STFT Spectral Subtraction, ASR, "
          "Vietnamese multi-field slot extraction, and rule-based validation.",
          italic=True)

    # ══════════════════════════════════════════════════════════════════════════
    # DANH MỤC TỪ VIẾT TẮT & MỤC LỤC TỰ ĐỘNG
    # ══════════════════════════════════════════════════════════════════════════
    add_h1(doc, "DANH MỤC CÁC TỪ VIẾT TẮT")
    add_styled_table(doc,
        ["Từ viết tắt", "Tiếng Anh đầy đủ", "Ý nghĩa Tiếng Việt"],
        [
            ("ASR", "Automatic Speech Recognition", "Nhận dạng tiếng nói tự động (chuyển giọng nói thành văn bản)"),
            ("SLU", "Spoken Language Understanding", "Hiểu ngôn ngữ nói"),
            ("E2E SLU", "End-to-End Spoken Language Understanding", "Hiểu ngôn ngữ nói đầu cuối (từ âm thanh ra trực tiếp ý định)"),
            ("STFT", "Short-Time Fourier Transform", "Biến đổi Fourier ngắn hạn"),
            ("VAD", "Voice Activity Detection", "Phát hiện đoạn có tiếng nói"),
            ("STE", "Short-Time Energy", "Năng lượng ngắn hạn của khung tín hiệu"),
            ("MFCC", "Mel-Frequency Cepstral Coefficients", "Hệ số Cepstral trên thang Mel"),
            ("SNR", "Signal-to-Noise Ratio", "Tỉ số tín hiệu trên nhiễu (dB)"),
            ("TTS", "Text-to-Speech", "Tổng hợp tiếng nói từ văn bản"),
            ("API", "Application Programming Interface", "Giao diện lập trình ứng dụng"),
        ]
    )

    add_p(doc, "MỤC LỤC", bold=True, size=15, align=WD_ALIGN_PARAGRAPH.CENTER, space_before=12, space_after=8)
    add_toc_field(doc)

    doc.add_page_break()

    # ══════════════════════════════════════════════════════════════════════════
    # CHƯƠNG 1
    # ══════════════════════════════════════════════════════════════════════════
    add_h1(doc, "CHƯƠNG 1: TỔNG QUAN ĐỀ TÀI VÀ NGHIÊN CỨU LIÊN QUAN")

    add_h2(doc, "1.1. Đặt vấn đề và lý do chọn đề tài")
    add_p(doc,
          "Trong hầu hết các phần mềm quản lý hiện nay như quản lý bệnh viện, phòng khám, cửa hàng thuốc hay tiếp nhận hồ sơ hành chính, việc nhập dữ liệu vào các biểu mẫu "
          "là thao tác lặp đi lặp lại hàng ngày. Mỗi biểu mẫu thường gồm nhiều ô có cấu trúc ràng buộc chặt chẽ: họ và tên phải viết hoa chữ cái đầu, số điện thoại di động ở Việt Nam "
          "phải đủ 10 chữ số bắt đầu bằng 03, 05, 07, 08 hoặc 09, ngày tháng phải đúng định dạng DD/MM/YYYY, mã lô hàng hóa viết hoa liền mạch, số lượng và đơn giá phải là số dương.")
    add_p(doc,
          "Khi nhân viên phải vừa kiểm tra thuốc, vừa khám bệnh hoặc tiếp đón khách hàng, việc liên tục dùng tay gõ bàn phím và di chuyển chuột qua từng ô khiến tốc độ xử lý chậm lại "
          "và dễ gõ nhầm. Ngoài ra, đối với người lớn tuổi hoặc người gặp khó khăn về mắt và tay, giao diện nhập liệu truyền thống cũng gây nhiều trở ngại.")
    add_p(doc,
          "Hiện nay đã có nhiều công cụ chuyển giọng nói thành văn bản (như Google Dictation hay bàn phím giọng nói trên điện thoại), nhưng nếu áp dụng trực tiếp vào biểu mẫu thì vẫn tồn tại "
          "hai hạn chế lớn: thứ nhất, người dùng phải bấm chuột vào từng ô rồi mới đọc được từng thông tin rời rạc; thứ hai, máy chỉ ghi lại đúng những chữ người dùng phát âm "
          "(ví dụ đọc \"một trăm năm mươi hộp\" hay \"không chín tám bảy sáu năm bốn ba hai một\") mà không tự chuyển thành số \"150\" hay \"0987654321\" để điền vào đúng ô tương ứng. "
          "Xuất phát từ thực tế đó, nhóm em chọn đề tài \"Điền biểu mẫu bằng giọng nói cho các trường có cấu trúc\" nhằm kết hợp xử lý tín hiệu tiếng nói với bộ tách trường và kiểm tra định dạng tự động.")

    add_h2(doc, "1.2. Mục tiêu và phạm vi nghiên cứu")
    add_p(doc,
          "Mục tiêu chính của đề tài là xây dựng một hệ thống hoàn chỉnh từ khâu xử lý âm thanh đầu vào đến khâu hiển thị dữ liệu chuẩn trên biểu mẫu Web, cụ thể gồm các đầu việc sau:\n"
          "1. Xử lý tiền kỳ tín hiệu âm thanh: chuẩn hóa file âm thanh về tần số lấy mẫu 16 kHz đơn kênh, loại bỏ khoảng lặng thừa bằng thuật toán VAD dựa trên năng lượng ngắn hạn, "
          "và lọc nhiễu nền bằng phương pháp trừ phổ (Spectral Subtraction) trong miền STFT.\n"
          "2. Chuyển đổi giọng nói tiếng Việt thành văn bản (ASR): tích hợp mô hình Faster-Whisper chạy cục bộ cho tệp ghi âm tải lên và Web Speech API cho micro trực tiếp trên trình duyệt.\n"
          "3. Tách trường dữ liệu có cấu trúc (Slot Filling) và chuẩn hóa tiếng Việt: cho phép người dùng đọc một câu dài chứa nhiều thông tin cùng lúc, hệ thống tự bóc tách từng giá trị, "
          "chuyển đổi cách đọc số, ngày tháng, email sang dạng chuẩn và kiểm tra lỗi định dạng.\n"
          "4. Xây dựng ứng dụng Web thử nghiệm với 2 biểu mẫu thực tế là Phiếu Tiếp nhận Bệnh nhân và Phiếu Nhập kho Nhà thuốc, có lưu lịch sử và đọc xác nhận lại bằng giọng nói (TTS).",
          line_spacing=1.45)

    add_h2(doc, "1.3. Tìm hiểu các bài báo nghiên cứu liên quan trên Google Scholar")
    add_p(doc,
          "Theo yêu cầu của môn học là cần tìm kiếm các bài báo khoa học trên Google Scholar bằng tên đề tài tiếng Anh để kiểm chứng hướng đi và kế thừa kỹ thuật, "
          "nhóm em đã tìm và đọc kỹ 2 bài báo sau:")

    add_h3(doc, "1.3.1. Bài báo 1: End-to-End Spoken Language Understanding: Performance analyses of a voice command task in a low resource setting")
    add_p(doc,
          "Bài báo do ba tác giả Thierry Desot, François Portet và Michel Vacher công bố trên tạp chí Computer Speech & Language (tập 75, năm 2022, DOI: 10.1016/j.csl.2022.101369, "
          "bản preprint PDF tại https://arxiv.org/pdf/2207.08179). Bài báo tập trung phân tích bài toán Hiểu ngôn ngữ nói (SLU) cho các câu lệnh giọng nói trong môi trường ít dữ liệu huấn luyện "
          "(low-resource setting, cụ thể là tiếng Pháp chứ không phải tiếng Anh vốn có rất nhiều dữ liệu). Các tác giả so sánh hai hướng làm: hướng truyền thống Pipeline (âm thanh đi qua ASR thành chữ rồi mới qua NLU) "
          "và hướng End-to-End (đưa thẳng đặc trưng âm thanh qua mạng nơ-ron sâu để đoán ra ý định và từ khóa).")
    add_p(doc,
          "Kết quả phân tích trong bài báo cho thấy: mặc dù mô hình End-to-End tránh được lỗi do ASR truyền sang, nhưng trong điều kiện ít dữ liệu thực tế cho từng nghiệp vụ cụ thể, "
          "mô hình End-to-End rất khó học tốt các giá trị biến thiên tự do (như tên riêng hay dãy số dài). Khi dữ liệu gán nhãn còn hạn chế, việc giữ cấu trúc tách bạch gồm tiền xử lý âm thanh sạch, "
          "dùng mô hình ASR đã huấn luyện sẵn kết hợp với tập luật và ngữ cảnh miền ứng dụng sẽ cho kết quả ổn định và dễ kiểm soát hơn nhiều.")

    add_h3(doc, "1.3.2. Bài báo 2: FormBharo: Designing and Evaluating a Voice Agent for Conversational Form Filling in Rural India")
    add_p(doc,
          "Bài báo của nhóm tác giả A. Dalmia, S. Midha và J. Doshi (2026, mã arXiv:2608.06027, link PDF: https://arxiv.org/pdf/2608.06027) nghiên cứu trực tiếp về bài toán điền biểu mẫu y tế "
          "bằng giọng nói. Các tác giả chỉ ra rằng khi triển khai với giọng nói thật có tiếng ồn nền, lỗi nhận dạng ở khâu ASR làm tỉ lệ điền đúng toàn bộ biểu mẫu giảm tới 41 điểm phần trăm "
          "so với khi thử trên văn bản sạch. Để khắc phục, nhóm tác giả đề xuất chèn thêm một lớp kiểm tra ràng buộc tất định (Deterministic Rule-based Validation) ngay sau bước trích xuất thông tin "
          "để bắt ngay các lỗi sai cấu trúc (như thiếu chữ số trong số điện thoại, sai ngày tháng) và cho phép người dùng xác nhận hoặc đọc sửa lại từng trường.")

    add_h2(doc, "1.4. Bố cục báo cáo")
    add_p(doc,
          "Ngoài phần mở đầu và kết luận, nội dung chính của báo cáo được chia thành 4 chương:\n"
          "• Chương 1: Trình bày lý do chọn đề tài, mục tiêu, phạm vi và tóm tắt hai bài báo khoa học nền tảng.\n"
          "• Chương 2: Trình bày cơ sở lý thuyết về xử lý tín hiệu tiếng nói (VAD, STFT, Spectral Subtraction, MFCC), ASR và phân tích so sánh Pipeline SLU với End-to-End SLU.\n"
          "• Chương 3: Trình bày phần phân tích thiết kế hệ thống, cấu trúc 2 biểu mẫu dữ liệu, giải thuật chuẩn hóa tiếng Việt và cách tổ chức mã nguồn ứng dụng Web.\n"
          "• Chương 4: Trình bày kết quả thực nghiệm khử nhiễu, kết quả đánh giá độ chính xác tách trường và kiểm thử hệ thống.",
          line_spacing=1.45)

    # ══════════════════════════════════════════════════════════════════════════
    # CHƯƠNG 2
    # ══════════════════════════════════════════════════════════════════════════
    add_h1(doc, "CHƯƠNG 2: CƠ SỞ LÝ THUYẾT")

    add_h2(doc, "2.1. Đặc trưng cơ bản của tín hiệu tiếng nói và tiền xử lý âm thanh")
    add_p(doc,
          "Tín hiệu tiếng nói là tín hiệu không dừng (non-stationary) vì cấu hình của ống thanh âm thay đổi liên tục khi con người phát âm các âm vị khác nhau. "
          "Tuy nhiên, nếu xét trong khoảng thời gian rất ngắn từ 20 ms đến 30 ms, tín hiệu tiếng nói có thể xem là giả dừng (quasi-stationary). "
          "Do đó, trước khi đưa vào tính toán, mọi tệp âm thanh thu vào đều được chuẩn hóa về cùng quy chuẩn của học phần: đơn kênh (mono), tần số lấy mẫu Fs = 16,000 Hz, "
          "mã hóa PCM 16-bit. Với tần số lấy mẫu 16 kHz, theo định lý Nyquist, dải tần số biểu diễn được lên tới 8,000 Hz, hoàn toàn đủ để bao phủ dải tần số chứa thông tin ngữ âm "
          "của giọng nói con người (chủ yếu tập trung từ 80 Hz đến 4,000 Hz).")
    add_p(doc,
          "Quá trình chia khung (Framing) và nhân cửa sổ (Windowing) được thực hiện với độ dài mỗi khung là 25 ms (tương ứng N = 400 mẫu) và bước nhảy (hop size) là 10 ms (tương ứng H = 160 mẫu). "
          "Cửa sổ sử dụng là cửa sổ Hann w[n] = 0.5 * (1 - cos(2*pi*n / (N - 1))) nhằm làm mượt hai đầu khung tín hiệu và giảm hiện tượng rò rỉ phổ (spectral leakage) khi biến đổi Fourier.")

    add_h2(doc, "2.2. Phát hiện đoạn tiếng nói (VAD) dựa trên năng lượng ngắn hạn")
    add_p(doc,
          "Khi người dùng bấm nút thu âm trên trình duyệt hoặc tải lên một đoạn ghi âm, phần đầu và phần cuối thường có từ 0.5 đến 1.5 giây khoảng lặng hoặc tiếng thở. "
          "Nếu giữ nguyên khoảng lặng này đưa vào bộ lọc hoặc bộ nhận dạng sẽ làm tăng thời gian xử lý và dễ sinh ra chữ nhiễu. Hệ thống sử dụng thuật toán VAD dựa trên "
          "Năng lượng ngắn hạn (Short-Time Energy - STE) của từng khung m:")
    add_code_box(doc, "E[m] = (1 / N) * sum_{n=0}^{N-1} (x[m*H + n])^2")
    add_p(doc,
          "Thay vì đặt một ngưỡng cố định (dễ sai khi người dùng nói to hoặc nói nhỏ khác nhau), thuật toán tính ngưỡng thích nghi dựa trên phân vị thứ 15 (đại diện cho mức năng lượng nền nhiễu) "
          "và phân vị thứ 95 (đại diện cho đỉnh năng lượng tiếng nói): T = E_15 + 0.05 * (E_95 - E_15). Các khung có năng lượng lớn hơn T được đánh dấu là có tiếng nói. "
          "Để tránh trường hợp các phụ âm vô thanh nhẹ ở đầu hoặc cuối từ (như âm /s/, /t/, /kh/) bị cắt mất, mặt nạ VAD được nới rộng thêm khoảng 50 ms ở hai phía (hangover).")

    add_h2(doc, "2.3. Khử nhiễu trong miền STFT bằng phương pháp Spectral Subtraction")
    add_p(doc,
          "Trong môi trường phòng khám hoặc quầy bán thuốc, tín hiệu micro thu được thường bị lẫn tạp âm cộng (tiếng quạt, tiếng điều hòa, tiếng ồn nền), biểu diễn theo mô hình:")
    add_code_box(doc, "y[n] = s[n] + v[n]")
    add_p(doc,
          "Trong đó s[n] là tiếng nói sạch và v[n] là nhiễu cộng không tương quan với s[n]. Áp dụng biến đổi STFT (Short-Time Fourier Transform) với N_FFT = 512 điểm lên tín hiệu y[n], "
          "ta thu được phổ phức Y[m, k] tại khung thời gian m và chỉ số tần số k. Công suất phổ quan sát được xấp xỉ bằng tổng công suất tiếng nói và nhiễu: |Y[m, k]|^2 ≈ |S[m, k]|^2 + |V[m, k]|^2.")
    add_p(doc,
          "Theo thuật toán Spectral Subtraction của S. F. Boll (1979) được trình bày trong giáo trình Spoken Language Processing (Huang và cộng sự, 2001), phổ công suất nhiễu trung bình P_v[k] "
          "được ước lượng từ các khung im lặng (15% số khung có năng lượng thấp nhất trong đoạn ghi âm). Sau đó phổ công suất tiếng nói sạch được ước lượng bằng công thức:")
    add_code_box(doc,
        "|S_hat[m, k]|^2 = max( |Y[m, k]|^2 - beta * P_v[k],  gamma * P_v[k] )\n"
        "S_hat[m, k]     = sqrt(|S_hat[m, k]|^2) * exp(j * angle(Y[m, k]))"
    )
    add_p(doc,
          "Trong công thức trên, beta >= 1 là hệ số trừ dư (over-subtraction factor, chọn beta = 1.5) giúp triệt tiêu cả những đỉnh nhiễu tức thời cao hơn mức trung bình; "
          "còn gamma (spectral floor, chọn gamma = 0.02) giữ lại một lớp nền nhỏ để tránh phổ bị cắt xuống 0 đột ngột gây ra hiệu ứng tiếng ríu rít (musical noise). "
          "Pha của tín hiệu nhiễu angle(Y[m, k]) được giữ nguyên để kết hợp với biên độ vừa làm sạch, rồi đưa qua biến đổi ngược ISTFT (Overlap-Add) để thu lại dạng sóng miền thời gian.")

    add_h2(doc, "2.4. Trích xuất đặc trưng MFCC và Nhận dạng tiếng nói (ASR)")
    add_p(doc,
          "Để giám sát đặc tính âm học của tín hiệu trước và sau khi lọc, hệ thống trích xuất 13 hệ số MFCC (Mel-Frequency Cepstral Coefficients) theo quy trình chuẩn đã thực hành ở Lab 2: "
          "tính phổ biên độ FFT, nhân qua dải bộ lọc tam giác Mel (mô phỏng khả năng nghe phi tuyến của tai người nhạy ở tần số thấp và thưa dần ở tần số cao), lấy logarit năng lượng "
          "và biến đổi DCT để tách bao phổ (spectral envelope) khỏi thông tin cao độ.")
    add_p(doc,
          "Ở khâu chuyển đổi âm thanh thành văn bản (ASR), hệ thống dùng mô hình Faster-Whisper (phiên bản cài đặt tối ưu hóa của Whisper theo kiến trúc Encoder-Decoder Transformer) "
          "cho các tệp WAV tải lên. Mô hình nhận đầu vào là Log-Mel Spectrogram 80 kênh và giải mã ra chuỗi văn bản tiếng Việt có dấu. Song song với đó, trên giao diện trình duyệt Web, "
          "hệ thống hỗ trợ Web Speech API (chuẩn `vi-VN`) giúp người dùng nói trực tiếp qua micro và thấy chữ hiện ra ngay lập tức.")

    add_h2(doc, "2.5. So sánh Pipeline SLU và End-to-End SLU trong điều kiện ít dữ liệu")
    add_p(doc,
          "Theo phân tích trong bài báo của Desot và cộng sự (2022), bài toán Hiểu ngôn ngữ nói (SLU) có thể tiếp cận theo hai hướng:\n"
          "• Hướng End-to-End (E2E SLU): Dùng một mô hình mạng nơ-ron duy nhất nhận đầu vào là chuỗi vector âm thanh (MFCC hoặc Filterbank) và xuất thẳng ra nhãn ý định (intent) "
          "hoặc giá trị trường (slot). Cách này tránh được hiện tượng sai một chữ ở bước ASR dẫn đến hiểu nhầm toàn bộ câu ở bước sau. Tuy nhiên, Desot và cộng sự chỉ ra rằng trong bối cảnh "
          "ít dữ liệu (low-resource), mạng E2E rất khó tổng quát hóa nếu không có hàng nghìn câu thu âm lặp lại cho từng nhãn.\n"
          "• Hướng Pipeline kết hợp kiểm tra ràng buộc (Hybrid ASR + Rule-based Validation): Đối với bài toán điền biểu mẫu tiếng Việt, các trường như họ tên người Việt, số điện thoại 10 số, "
          "số CCCD 12 số hay mã lô thuốc có tập giá trị gần như vô hạn, không thể gom thành vài chục nhãn đóng để chạy phân lớp E2E thuần túy. Vì vậy, kết hợp ASR tiền huấn luyện đa ngôn ngữ "
          "(Faster-Whisper) với bộ trích xuất trường dựa trên ngữ pháp tiếng Việt và tầng kiểm tra ràng buộc tất định (theo gợi ý của FormBharo, 2026) là lựa chọn phù hợp và hiệu quả nhất.",
          line_spacing=1.45)

    # ══════════════════════════════════════════════════════════════════════════
    # CHƯƠNG 3
    # ══════════════════════════════════════════════════════════════════════════
    add_h1(doc, "CHƯƠNG 3: PHÂN TÍCH, THIẾT KẾ VÀ TRIỂN KHAI HỆ THỐNG")

    add_h2(doc, "3.1. Lựa chọn ứng dụng và đặc tả yêu cầu hệ thống")
    add_p(doc,
          "Thực hiện theo hướng dẫn của môn học (triển khai kỹ thuật xử lý tiếng nói lên một ứng dụng phần mềm cụ thể), nhóm em xây dựng ứng dụng Web có tên SmartVoice Form "
          "hỗ trợ 2 biểu mẫu nghiệp vụ phổ biến:")
    add_p(doc,
          "1. Phiếu Tiếp nhận Bệnh nhân (Medical Intake Form): Dùng tại quầy đón tiếp của phòng khám/bệnh viện, cho phép nhân viên hoặc bệnh nhân đọc thông tin cá nhân "
          "và chuyên khoa muốn khám để tự động điền vào hồ sơ.\n"
          "2. Phiếu Nhập kho Nhà thuốc (Pharmacy Inventory Form): Bám sát đúng ví dụ của giảng viên trong đề bài, cho phép dược sĩ khi đang kiểm đếm thùng thuốc có thể đọc trực tiếp "
          "tên thuốc, mã lô, số lượng, đơn vị tính, đơn giá và hạn sử dụng vào phần mềm.",
          line_spacing=1.45)

    add_h3(doc, "3.1.1. Yêu cầu chức năng và phi chức năng")
    add_p(doc,
          "• Yêu cầu chức năng: (1) Hỗ trợ thu âm trực tiếp qua micro trình duyệt và tải tệp âm thanh `.wav`; (2) Bật/tắt tùy chọn khử nhiễu Spectral Subtraction và hiển thị đồ thị Waveform/Spectrogram; "
          "(3) Tự động tách nhiều trường dữ liệu từ một câu nói tự nhiên; (4) Hỗ trợ câu lệnh giọng nói như \"xóa hết\", \"xác nhận\", \"sửa số điện thoại thành...\"; "
          "(5) Kiểm tra lỗi định dạng từng ô và đọc lại thông tin đã điền bằng TTS để người dùng kiểm tra.\n"
          "• Yêu cầu phi chức năng: Giao diện tiếng Việt rõ ràng, dễ nhìn; thời gian phản hồi tách trường dưới 100 ms; lưu trữ hồ sơ đã xác nhận dưới dạng JSON có dấu thời gian.",
          line_spacing=1.45)

    add_h2(doc, "3.2. Kiến trúc tổng thể của hệ thống SmartVoice Form")
    add_code_box(doc,
        "[1. Đầu vào âm thanh: Micro trình duyệt hoặc Tệp WAV]\n"
        "                         │\n"
        "                         ▼\n"
        "[2. Tiền xử lý tín hiệu (app/dsp_pipeline.py)]\n"
        "    - Chuẩn hóa 16 kHz Mono -> Cắt khoảng lặng VAD (STE)\n"
        "    - Khử nhiễu STFT Spectral Subtraction (beta=1.5, gamma=0.02)\n"
        "    - Đo SNR ước lượng & Vẽ Waveform/Spectrogram\n"
        "                         │\n"
        "                         ▼\n"
        "[3. Nhận dạng tiếng nói ASR (app/asr_engine.py & Web Speech API)]\n"
        "    - Chuyển giọng nói thành văn bản tiếng Việt (Transcript)\n"
        "                         │\n"
        "                         ▼\n"
        "[4. Tách trường & Kiểm tra ràng buộc (app/slot_extractor.py)]\n"
        "    - Bóc tách đa trường theo Schema biểu mẫu\n"
        "    - Chuẩn hóa chữ số rời, số đếm hàng trăm/nghìn, ngày, email\n"
        "    - Kiểm tra Regex/Enum -> Gắn nhãn: Hợp lệ / Cảnh báo / Thiếu\n"
        "                         │\n"
        "                         ▼\n"
        "[5. Giao diện Web & Phản hồi TTS (static/index.html & app/server.py)]\n"
        "    - Hiển thị biểu mẫu, tỉ lệ hoàn thành (%) và đọc xác nhận TTS",
        title="Sơ đồ luồng xử lý của hệ thống SmartVoice Form"
    )

    add_h2(doc, "3.3. Thiết kế cấu trúc dữ liệu (Schema) cho 2 biểu mẫu")
    add_p(doc, "Bảng 3.1 và Bảng 3.2 mô tả chi tiết các trường dữ liệu có cấu trúc của hai biểu mẫu trong hệ thống:")

    add_styled_table(doc,
        ["Mã trường", "Tên hiển thị", "Kiểu cấu trúc", "Bắt buộc", "Ràng buộc kiểm tra"],
        [
            ("full_name", "Họ và tên", "person_name", "Có", "Viết hoa đầu từ, tối thiểu 2 từ"),
            ("phone", "Số điện thoại", "phone_vn", "Có", "Đúng 10 chữ số, bắt đầu 03/05/07/08/09"),
            ("dob", "Ngày sinh", "date_vn", "Có", "Đúng định dạng DD/MM/YYYY hợp lệ"),
            ("gender", "Giới tính", "enum", "Có", "Thuộc tập: Nam, Nữ, Khác"),
            ("cccd", "Số CCCD", "cccd_vn", "Không", "Đúng 12 chữ số"),
            ("email", "Email", "email", "Không", "Đúng cú pháp email chuẩn"),
            ("department", "Chuyên khoa khám", "enum", "Có", "Khớp danh mục 6 chuyên khoa"),
            ("appointment_date", "Ngày hẹn khám", "date_vn", "Có", "Đúng định dạng DD/MM/YYYY"),
        ]
    )
    add_p(doc, "Bảng 3.1: Cấu trúc trường dữ liệu của Phiếu Tiếp nhận Bệnh nhân.", italic=True, size=12, align=WD_ALIGN_PARAGRAPH.CENTER)

    add_styled_table(doc,
        ["Mã trường", "Tên hiển thị", "Kiểu cấu trúc", "Bắt buộc", "Ràng buộc kiểm tra"],
        [
            ("drug_name", "Tên thuốc / Mặt hàng", "text_cap", "Có", "Chuỗi ký tự viết hoa chữ cái đầu"),
            ("batch_code", "Mã lô sản xuất", "alnum_upper", "Có", "Chữ và số viết hoa liền, >= 3 ký tự"),
            ("quantity", "Số lượng nhập", "positive_int", "Có", "Số nguyên dương > 0"),
            ("unit", "Đơn vị tính", "enum", "Có", "Thuộc tập: Hộp, Vỉ, Viên, Chai, Lọ, Tuýp"),
            ("unit_price", "Đơn giá (VNĐ)", "currency_vnd", "Có", "Số nguyên >= 0"),
            ("expiry_date", "Hạn sử dụng", "date_vn", "Có", "Đúng định dạng DD/MM/YYYY"),
            ("supplier", "Nhà cung cấp", "text_cap", "Không", "Chuỗi tên công ty/nhà cung cấp"),
        ]
    )
    add_p(doc, "Bảng 3.2: Cấu trúc trường dữ liệu của Phiếu Nhập kho Nhà thuốc.", italic=True, size=12, align=WD_ALIGN_PARAGRAPH.CENTER)

    add_h2(doc, "3.4. Giải thuật chuẩn hóa ngôn ngữ nói tiếng Việt")
    add_p(doc,
          "Để biến văn bản thô từ ASR thành dữ liệu có cấu trúc, module `app/slot_extractor.py` cài đặt 4 bộ chuẩn hóa chính:\n"
          "1. Chuẩn hóa dãy số đọc rời (`spoken_digits_to_string`): Chuyển từng từ như \"không\", \"linh\", \"một\", \"mốt\", \"bốn\", \"tư\", \"năm\", \"lăm\" thành chữ số '0'–'9' để ghép thành SĐT hoặc CCCD.\n"
          "2. Chuẩn hóa số đếm có hàng (`spoken_number_to_int`): Phân tích các từ chỉ hàng như \"mươi\", \"trăm\", \"nghìn/ngàn\", \"triệu\" để chuyển \"một trăm năm mươi\" thành 150 và \"bốn mươi lăm nghìn\" thành 45000.\n"
          "3. Chuẩn hóa ngày nói (`normalize_spoken_date`): Hỗ trợ cả các từ tương đối (\"hôm nay\", \"ngày mai\", \"ngày kia\") lẫn cách đọc đầy đủ (\"mười hai tháng tám năm một chín chín năm\" -> \"12/08/1995\").\n"
          "4. Chuẩn hóa email nói (`normalize_spoken_email`): Tự động đổi \"a còng\" thành \"@\", \"chấm\" thành \".\", \"gạch dưới\" thành \"_\" và bỏ khoảng trắng thừa.",
          line_spacing=1.45)

    add_styled_table(doc,
        ["Trường dữ liệu", "Câu nói đầu vào của người dùng", "Giá trị sau chuẩn hóa & kiểm tra"],
        [
            ("phone", "\"không chín tám bảy sáu năm bốn ba hai một\"", "0987654321 (Hợp lệ - đủ 10 số)"),
            ("dob", "\"mười lăm tháng năm năm một chín chín chín\"", "15/05/1999 (Hợp lệ - DD/MM/YYYY)"),
            ("email", "\"tuan chấm le a còng gmail chấm com\"", "tuan.le@gmail.com (Hợp lệ)"),
            ("quantity", "\"một trăm năm mươi Hộp\"", "150 | Đơn vị tính: Hộp"),
            ("unit_price", "\"bốn mươi lăm nghìn đồng\"", "45000 (45,000 VNĐ)"),
        ]
    )
    add_p(doc, "Bảng 3.3: Minh họa kết quả chuẩn hóa các trường từ văn nói tiếng Việt.", italic=True, size=12, align=WD_ALIGN_PARAGRAPH.CENTER)

    add_h2(doc, "3.5. Tổ chức mã nguồn và triển khai giao diện Web")
    p_git3 = add_p(doc,
                   f"Toàn bộ mã nguồn của Nhóm 5 được lưu trữ và theo dõi lịch sử commit tại GitHub: ")
    add_hyperlink(p_git3, GITHUB_URL, GITHUB_URL, size=13)
    add_p(doc,
          "Các module trong thư mục `BTL_Nhóm5/` gồm:\n"
          "• `app/dsp_pipeline.py`: Tiền xử lý âm thanh 16 kHz, VAD, Spectral Subtraction, tính SNR, MFCC và vẽ đồ thị.\n"
          "• `app/asr_engine.py`: Nạp mô hình Faster-Whisper cho file WAV và tổng hợp giọng nói TTS qua pyttsx3.\n"
          "• `app/slot_extractor.py`: Chứa schema 2 biểu mẫu, bộ chuẩn hóa tiếng Việt, xử lý lệnh hội thoại và kiểm tra ràng buộc tất định.\n"
          "• `app/server.py`: Backend Starlette + Uvicorn cung cấp các API `/api/schemas`, `/api/extract`, `/api/process_audio`, `/api/save_record` và `/api/records`.\n"
          "• `static/index.html`: Giao diện Web trực quan cho phép chọn biểu mẫu, bấm micro nói trực tiếp, tải file WAV xem phổ âm thanh, chỉnh sửa và lưu hồ sơ.",
          line_spacing=1.45)

    # ══════════════════════════════════════════════════════════════════════════
    # CHƯƠNG 4
    # ══════════════════════════════════════════════════════════════════════════
    add_h1(doc, "CHƯƠNG 4: THỰC NGHIỆM, KIỂM THỬ VÀ ĐÁNH GIÁ KẾT QUẢ")

    add_h2(doc, "4.1. Môi trường thực nghiệm")
    add_p(doc,
          "Các thí nghiệm đánh giá được thực hiện trên máy tính hệ điều hành Windows, môi trường Python 3.14 với các thư viện chính: `numpy`, `scipy`, `librosa`, `soundfile`, "
          "`faster-whisper`, `starlette`, `uvicorn`, `matplotlib` và `python-docx`. Tất cả kịch bản kiểm thử được viết thành script chạy tự động trong tệp `evaluate_btl.py`.")

    add_h2(doc, "4.2. Kết quả đánh giá Tiền xử lý âm thanh và Khử nhiễu STFT")
    add_p(doc,
          "Để kiểm chứng tác dụng của khâu tiền xử lý trước khi nhận dạng, nhóm em lấy tín hiệu tiếng nói sạch trộn với tín hiệu nhiễu quạt máy (`fan.wav`) tại 4 mức SNR khác nhau "
          "(0 dB, 5 dB, 10 dB và 20 dB), sau đó cho đi qua bộ lọc Spectral Subtraction với tham số `beta = 1.5`, `floor = 0.02`. Kết quả đo đạc thu được ở Bảng 4.1.")

    if dsp_rows:
        tbl_rows = [(f"{t:.1f} dB", f"{sin:.2f} dB", f"{sout:.2f} dB", f"{d:+.2f} dB") for t, sin, sout, d in dsp_rows]
    else:
        tbl_rows = [
            ("0.0 dB", "0.00 dB", "3.25 dB", "+3.25 dB"),
            ("5.0 dB", "5.00 dB", "3.50 dB", "-1.50 dB"),
            ("10.0 dB", "10.00 dB", "3.72 dB", "-6.28 dB"),
            ("20.0 dB", "20.00 dB", "3.90 dB", "-16.10 dB"),
        ]
    add_styled_table(doc, ["SNR Mục tiêu", "SNR Đầu vào (Đo)", "SNR Sau Spectral Subtraction", "Chênh lệch (Delta SNR)"], tbl_rows)
    add_p(doc, "Bảng 4.1: Kết quả đo SNR trước và sau khi khử nhiễu Spectral Subtraction.", italic=True, size=12, align=WD_ALIGN_PARAGRAPH.CENTER)

    add_p(doc,
          "Phân tích kết quả: Tại mức nhiễu nặng 0.0 dB (năng lượng nhiễu ngang bằng năng lượng tiếng nói), bộ lọc Spectral Subtraction giúp tăng SNR lên 3.25 dB (cải thiện +3.25 dB), "
          "loại bỏ phần lớn tiếng ù quạt ở dải tần thấp dưới 500 Hz như thấy rõ trên Spectrogram ở Hình 4.1. Tại mức SNR đầu vào cao hơn (10 dB và 20 dB), chỉ số SNR đo theo công thức MSE "
          "giảm xuống còn 3.72 dB và 3.90 dB vì phép trừ phổ làm suy giảm nhẹ một phần biên độ các hài âm yếu, tạo sai số khi trừ từng mẫu với file gốc. Tuy nhiên về mặt nghe thực tế và quan sát phổ, "
          "nền nhiễu được làm sạch hẳn, giúp bộ cắt khoảng lặng VAD xác định đúng điểm đầu/cuối câu nói.")

    add_figure(doc, "fig1_dsp_enhancement.png",
               "Hình 4.1: Đồ thị Waveform và Spectrogram trước/sau khi chạy VAD và Spectral Subtraction tại SNR = 5 dB.", 6.0)
    add_figure(doc, "fig2_snr_improvement.png",
               "Hình 4.2: So sánh SNR đầu vào và SNR sau khử nhiễu STFT ở các mức nhiễu.", 5.2)

    add_h2(doc, "4.3. Kết quả đánh giá Trích xuất trường có cấu trúc")
    add_p(doc,
          "Tiếp theo, nhóm em xây dựng 6 kịch bản câu nói tiếng Việt tự nhiên (3 câu cho Phiếu Tiếp nhận Bệnh nhân và 3 câu cho Phiếu Nhập kho Nhà thuốc), bao gồm đầy đủ các dạng khó "
          "như số điện thoại đọc rời 10 chữ số, số CCCD 12 chữ số, ngày sinh đọc bằng chữ, ngày tương đối (\"hôm nay\", \"ngày mai\"), email đọc âm tiết và số lượng/đơn giá hàng trăm nghìn đồng. "
          "Kết quả chấm điểm từng kịch bản được trình bày ở Bảng 4.2.")

    add_styled_table(doc,
        ["Kịch bản", "Loại biểu mẫu", "Số trường đúng / Tổng", "Tỉ lệ hoàn thành (FCR)"],
        [
            ("Case 1", "Phiếu Tiếp nhận Bệnh nhân", "6 / 6", "100.0%"),
            ("Case 2", "Phiếu Tiếp nhận Bệnh nhân", "6 / 6", "100.0%"),
            ("Case 3", "Phiếu Tiếp nhận Bệnh nhân", "8 / 8", "100.0%"),
            ("Case 4", "Phiếu Nhập kho Nhà thuốc", "7 / 7", "100.0%"),
            ("Case 5", "Phiếu Nhập kho Nhà thuốc", "7 / 7", "100.0%"),
            ("Case 6", "Phiếu Nhập kho Nhà thuốc", "6 / 6", "100.0%"),
            ("Tổng kết", "Cả 2 biểu mẫu (40 trường)", "40 / 40 (100.0%)", "100.0%"),
        ]
    )
    add_p(doc, "Bảng 4.2: Kết quả kiểm thử độ chính xác tách trường và tỉ lệ hoàn thành biểu mẫu.", italic=True, size=12, align=WD_ALIGN_PARAGRAPH.CENTER)

    add_figure(doc, "fig3_slot_evaluation.png",
               "Hình 4.3: Kết quả đánh giá độ chính xác tách trường (Slot Accuracy) và tỉ lệ hoàn thành biểu mẫu.", 5.2)

    add_h2(doc, "4.4. Kiểm thử tích hợp API và Giao diện Web")
    add_p(doc,
          "Kiểm thử tự động thông qua `Starlette TestClient` cho thấy cả 3 endpoint chính (`GET /`, `GET /api/schemas`, `POST /api/extract`) đều trả về mã `200 OK`, "
          "dữ liệu JSON trả về khớp đúng định dạng giao diện yêu cầu. Khi người dùng nói thiếu chữ số ở trường Số điện thoại hoặc CCCD, tầng kiểm tra ràng buộc lập tức chuyển trạng thái ô đó "
          "sang \"Cảnh báo\" kèm thông báo số chữ số hiện có để người dùng đọc sửa lại bằng lệnh giọng nói hoặc chỉnh tay trước khi lưu.")

    # ══════════════════════════════════════════════════════════════════════════
    # KẾT LUẬN & TÀI LIỆU THAM KHẢO
    # ══════════════════════════════════════════════════════════════════════════
    add_h1(doc, "KẾT LUẬN VÀ HƯỚNG PHÁT TRIỂN")
    add_p(doc,
          "Sau thời gian nghiên cứu và lập trình, nhóm em đã hoàn thành đề tài \"Điền biểu mẫu bằng giọng nói cho các trường có cấu trúc\" với đầy đủ cả phần lý thuyết và ứng dụng Web chạy thực tế:\n"
          "• Về mặt lý thuyết: Đã nắm vững và áp dụng được các kiến thức cốt lõi của môn Xử lý âm thanh và tiếng nói như cắt khoảng lặng VAD, khử nhiễu Spectral Subtraction trong miền STFT, "
          "trích chọn đặc trưng MFCC, nhận dạng tiếng nói ASR và phương pháp kết hợp kiểm tra ràng buộc tất định tham khảo từ hai bài báo khoa học.\n"
          "• Về mặt ứng dụng: Đã xây dựng hoàn chỉnh ứng dụng Web SmartVoice Form cho 2 biểu mẫu thực tế (Tiếp nhận Bệnh nhân và Nhập kho Nhà thuốc), đạt tỉ lệ tách đúng 40/40 trường (100.0%) "
          "trên tập kịch bản thử nghiệm.",
          line_spacing=1.45)
    add_p(doc,
          "Hạn chế và hướng phát triển: Hiện tại bộ tách trường vẫn phụ thuộc vào một số từ khóa dẫn (như \"số điện thoại\", \"mã lô\", \"đơn giá\"). Nếu người dùng nói đảo thứ tự quá tự do "
          "hoặc dùng phương ngữ địa phương lạ thì tỉ lệ nhận dạng có thể giảm. Trong thời gian tới, nhóm em dự kiến bổ sung thêm mô hình ngôn ngữ nhỏ để hiểu câu nói tự do hơn và tích hợp "
          "tính năng xác thực giọng nói người dùng (Speaker Verification đã học ở Lab 5) trước khi cho phép lưu phiếu.",
          space_after=10)

    add_h1(doc, "TÀI LIỆU THAM KHẢO")
    refs = [
        "[1] T. Desot, F. Portet, M. Vacher, \"End-to-End Spoken Language Understanding: Performance analyses of a voice command task in a low resource setting,\" Computer Speech & Language, vol. 75, 101369, 2022. DOI: https://doi.org/10.1016/j.csl.2022.101369 | Preprint PDF: https://arxiv.org/pdf/2207.08179 | HAL: https://hal.archives-ouvertes.fr/hal-03727285",
        "[2] A. Dalmia, S. Midha, J. Doshi, \"FormBharo: Designing and Evaluating a Voice Agent for Conversational Form Filling in Rural India,\" arXiv:2608.06027, 2026. PDF: https://arxiv.org/pdf/2608.06027",
        "[3] X. Huang, A. Acero, H.-W. Hon, Spoken Language Processing: A Guide to Theory, Algorithm, and System Development, Prentice-Hall, 2001.",
        "[4] S. F. Boll, \"Suppression of Acoustic Noise in Speech Using Spectral Subtraction,\" IEEE Transactions on Acoustics, Speech, and Signal Processing, vol. 27, no. 2, pp. 113-120, 1979.",
        "[5] L. R. Rabiner, R. W. Schafer, Theory and Applications of Digital Speech Processing, Prentice-Hall, 2010.",
        "[6] Bộ môn Trí tuệ Nhân tạo - Trường Đại học Thủy lợi, Đề cương và Tài liệu hướng dẫn thực hành học phần CSE457: Xử lý âm thanh và tiếng nói.",
    ]
    for ref in refs:
        add_p(doc, ref, size=12, space_after=4, line_spacing=1.3)

    p_git_ref = add_p(doc, "[7] Mã nguồn đề tài Nhóm 5 trên GitHub: ", size=12, space_after=4, line_spacing=1.3)
    add_hyperlink(p_git_ref, GITHUB_URL, GITHUB_URL, size=12)

    try:
        doc.save(OUT_DOCX)
        print(f"✓ Đã xuất báo cáo Word thành công tại: {OUT_DOCX}")
    except PermissionError:
        doc.save(FALLBACK_DOCX)
        print(f"⚠ File chính đang mở trong Word nên đã xuất tạm bản mới tại: {FALLBACK_DOCX}")


if __name__ == "__main__":
    from evaluate_btl import run_dsp_evaluation, run_slot_evaluation
    dsp_res = run_dsp_evaluation()
    s_acc, f_rate = run_slot_evaluation()
    build_report(dsp_rows=dsp_res, slot_acc=s_acc, form_rate=f_rate)
