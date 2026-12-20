"""
Membuat dokumen Word (.docx) Laporan UAS Komputasi Lunak lengkap dengan:
- Halaman sampul akademik UMP
- Ringkasan proyek & Daftar Isi
- Seluruh bagian A - H, Daftar Pustaka, dan I. Lampiran
- Diagram alur sistem (digambar otomatis ke outputs/diagram_alur_sistem.png)
- Seluruh grafik EDA, kurva training, confusion matrix, dan contoh error
- Seluruh tabel berformat rapi dengan data aktual dari JSON hasil evaluasi

Output: D:\\UAS\\UAS\\LAPORAN_UAS_CNN_SAMPAH.docx
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Inches, Pt, RGBColor

from config import (
    BASE_DIR,
    CLASS_INFO,
    CLASS_NAMES,
    DATA_DIR,
    HISTORY_JSON,
    METRICS_JSON,
    OUTPUTS_DIR,
)

OUT_DOCX = BASE_DIR.parent / "UAS" / "LAPORAN_UAS_CNN_SAMPAH.docx"
FLOWCHART_PNG = OUTPUTS_DIR / "diagram_alur_sistem.png"

PRIMARY_HEX = "1E3A8A"   # Navy blue
ACCENT_HEX = "2563EB"    # Royal blue
LIGHT_BG_HEX = "EFF6FF"  # Soft blue tint
ALT_ROW_HEX = "F8FAFC"   # Light gray tint
BORDER_HEX = "CBD5E1"    # Slate border


def create_flowchart(out_path: Path):
    """Membuat diagram alur sistem menggunakan matplotlib."""
    fig, ax = plt.subplots(figsize=(9.2, 10.2))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 13.5)
    ax.axis("off")

    steps = [
        (5.0, 12.6, 7.6, 0.9, "1. Input Dataset archive (1)\nGarbage Classification — 15.515 Citra (12 Kelas)", "#DBEAFE", "#1D4ED8"),
        (5.0, 11.1, 7.6, 0.9, "2. Verifikasi Integritas & EDA (prepare_data.py)\nValidasi file (0 rusak), distribusi kelas & sampel citra", "#E0F2FE", "#0284C7"),
        (5.0, 9.6, 7.6, 0.9, "3. Stratified Split (random_state = 42)\nTraining 70% (10.860) | Validation 15% (2.327) | Test 15% (2.328)", "#E0F2FE", "#0284C7"),
        (5.0, 8.1, 7.6, 0.9, "4. Prapemrosesan Citra Digital\nKonversi RGB → Resize 224×224 → Normalisasi ImageNet", "#DCFCE7", "#15803D"),
        (5.0, 6.6, 7.6, 0.9, "5. Ekstraksi Fitur CNN (MobileNetV2 Pretrained)\nMenghasilkan vektor fitur 1.280 dimensi (frozen backbone)", "#DCFCE7", "#15803D"),
        (5.0, 5.1, 7.6, 0.95, "6. Pelatihan JST MLP — Forward Propagation (train.py)\n1280 → 512 → 128 → 12 (BatchNorm, ReLU, Dropout) + Softmax", "#FEF3C7", "#D97706"),
        (5.0, 3.55, 7.6, 0.95, "7. Backpropagation & Pembaruan Bobot\nWeighted Cross-Entropy → loss.backward() → Adam + Early Stopping", "#FEF3C7", "#D97706"),
        (5.0, 2.05, 7.6, 0.85, "8. Penyimpanan Model Terbaik (best_cnn_model.pth)\nEpoch terbaik berdasarkan Validation Loss terendah", "#EDE9FE", "#6D28D9"),
    ]

    for cx, cy, w, h, text, fc, ec in steps:
        box = FancyBboxPatch(
            (cx - w / 2, cy - h / 2), w, h,
            boxstyle="round,pad=0.06,rounding_size=0.15",
            facecolor=fc, edgecolor=ec, linewidth=1.8,
        )
        ax.add_patch(box)
        ax.text(cx, cy, text, ha="center", va="center", fontsize=9.2, fontweight="bold", color="#0F172A")

    # Arrows between vertical steps
    for i in range(len(steps) - 1):
        y_top = steps[i][1] - steps[i][3] / 2 - 0.06
        y_bot = steps[i + 1][1] + steps[i + 1][3] / 2 + 0.06
        ax.annotate(
            "", xy=(5.0, y_bot), xytext=(5.0, y_top),
            arrowprops=dict(arrowstyle="-|>", color="#334155", lw=1.8, mutation_scale=14),
        )

    # Bottom two branch boxes
    branches = [
        (2.7, 0.65, 4.1, 0.95, "9a. Evaluasi Test Set\n(evaluate.py)\nAkurasi, Macro F1 & Confusion Matrix", "#FCE7F3", "#BE185D"),
        (7.3, 0.65, 4.1, 0.95, "9b. Prototipe Web Interaktif\n(Streamlit — app.py)\nPrediksi & Saran Pemilahan", "#CCFBF1", "#0F766E"),
    ]
    for cx, cy, w, h, text, fc, ec in branches:
        box = FancyBboxPatch(
            (cx - w / 2, cy - h / 2), w, h,
            boxstyle="round,pad=0.06,rounding_size=0.15",
            facecolor=fc, edgecolor=ec, linewidth=1.8,
        )
        ax.add_patch(box)
        ax.text(cx, cy, text, ha="center", va="center", fontsize=8.8, fontweight="bold", color="#0F172A")

    # Split arrows from step 8 to 9a and 9b
    ax.annotate(
        "", xy=(2.7, 1.18), xytext=(4.2, 1.57),
        arrowprops=dict(arrowstyle="-|>", color="#334155", lw=1.8, mutation_scale=14),
    )
    ax.annotate(
        "", xy=(7.3, 1.18), xytext=(5.8, 1.57),
        arrowprops=dict(arrowstyle="-|>", color="#334155", lw=1.8, mutation_scale=14),
    )

    ax.set_title(
        "Diagram Alur Sistem Klasifikasi Jenis Sampah\n(CNN MobileNetV2 + JST Backpropagation)",
        fontsize=12.5, fontweight="bold", color="#1E3A8A", pad=8,
    )
    plt.tight_layout()
    plt.savefig(out_path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def set_cell_shading(cell, fill_hex: str):
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def set_table_borders(table, color_hex: str = BORDER_HEX):
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'  <w:top w:val="single" w:sz="6" w:space="0" w:color="{color_hex}"/>'
        f'  <w:bottom w:val="single" w:sz="6" w:space="0" w:color="{color_hex}"/>'
        f'  <w:insideH w:val="single" w:sz="4" w:space="0" w:color="{color_hex}"/>'
        f'  <w:left w:val="none"/>'
        f'  <w:right w:val="none"/>'
        f'  <w:insideV w:val="single" w:sz="4" w:space="0" w:color="{color_hex}"/>'
        f'</w:tblBorders>'
    )
    tblPr.append(borders)


def add_styled_table(doc, headers, rows, col_widths_cm=None, alignments=None):
    table = doc.add_table(rows=1, cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    set_table_borders(table)

    hdr_cells = table.rows[0].cells
    for i, text in enumerate(headers):
        hdr_cells[i].vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        set_cell_shading(hdr_cells[i], PRIMARY_HEX)
        p = hdr_cells[i].paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(3)
        p.paragraph_format.space_after = Pt(3)
        r = p.add_run(str(text))
        r.bold = True
        r.font.name = "Calibri"
        r.font.size = Pt(9.5)
        r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
        if col_widths_cm:
            hdr_cells[i].width = Cm(col_widths_cm[i])

    for r_idx, row_data in enumerate(rows):
        row_cells = table.add_row().cells
        bg = ALT_ROW_HEX if r_idx % 2 == 1 else "FFFFFF"
        is_total = isinstance(row_data[0], str) and row_data[0].startswith("TOTAL") or (
            len(row_data) > 1 and isinstance(row_data[1], str) and row_data[1] in ("Total", "Macro Avg", "Weighted Avg")
        )
        if is_total or (isinstance(row_data[0], str) and row_data[0] in ("Macro Avg", "Weighted Avg")):
            bg = LIGHT_BG_HEX
        for c_idx, val in enumerate(row_data):
            row_cells[c_idx].vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            set_cell_shading(row_cells[c_idx], bg)
            p = row_cells[c_idx].paragraphs[0]
            if alignments:
                p.alignment = alignments[c_idx]
            else:
                p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.space_before = Pt(2)
            p.paragraph_format.space_after = Pt(2)
            run = p.add_run(str(val))
            run.font.name = "Calibri"
            run.font.size = Pt(9)
            if is_total or (isinstance(row_data[0], str) and row_data[0] in ("Macro Avg", "Weighted Avg")):
                run.bold = True
            if col_widths_cm:
                row_cells[c_idx].width = Cm(col_widths_cm[c_idx])

    spacer = doc.add_paragraph()
    spacer.paragraph_format.space_after = Pt(4)
    return table


def add_heading_bar(doc, text: str, level: int = 1):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(12 if level == 1 else 8)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.keep_with_next = True
    run = p.add_run(text)
    run.bold = True
    run.font.name = "Calibri"
    if level == 1:
        run.font.size = Pt(13.5)
        run.font.color.rgb = RGBColor(0x1E, 0x3A, 0x8A)
        pPr = p._p.get_or_add_pPr()
        pBdr = parse_xml(
            f'<w:pBdr {nsdecls("w")}>'
            f'  <w:bottom w:val="single" w:sz="12" w:space="2" w:color="{ACCENT_HEX}"/>'
            f'</w:pBdr>'
        )
        pPr.append(pBdr)
    else:
        run.font.size = Pt(11)
        run.font.color.rgb = RGBColor(0x1D, 0x4E, 0xD8)
    return p


def add_body(doc, text: str, space_after: float = 5, bold_prefix: str = None, justify: bool = True):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY if justify else WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = 1.15
    if bold_prefix:
        rb = p.add_run(bold_prefix)
        rb.bold = True
        rb.font.name = "Calibri"
        rb.font.size = Pt(10.5)
    r = p.add_run(text)
    r.font.name = "Calibri"
    r.font.size = Pt(10.5)
    return p


def add_bullet(doc, text: str, bold_prefix: str = None):
    p = doc.add_paragraph(style="List Bullet")
    p.paragraph_format.space_after = Pt(2.5)
    p.paragraph_format.line_spacing = 1.12
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    if bold_prefix:
        rb = p.add_run(bold_prefix)
        rb.bold = True
        rb.font.name = "Calibri"
        rb.font.size = Pt(10.5)
    r = p.add_run(text)
    r.font.name = "Calibri"
    r.font.size = Pt(10.5)
    return p


def add_formula(doc, text: str):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(3)
    p.paragraph_format.space_after = Pt(5)
    r = p.add_run(text)
    r.italic = True
    r.font.name = "Cambria Math"
    r.font.size = Pt(10.5)
    r.font.color.rgb = RGBColor(0x0F, 0x17, 0x2A)
    return p


def add_figure(doc, img_path: Path, caption: str, width_inches: float = 6.1):
    if not img_path.exists():
        add_body(doc, f"[Gambar belum tersedia: {img_path.name}]", justify=False)
        return
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_before = Pt(4)
    p_img.paragraph_format.space_after = Pt(2)
    p_img.paragraph_format.keep_with_next = True
    p_img.add_run().add_picture(str(img_path), width=Inches(width_inches))

    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cap.paragraph_format.space_after = Pt(8)
    rc = p_cap.add_run(caption)
    rc.italic = True
    rc.font.name = "Calibri"
    rc.font.size = Pt(9.2)
    rc.font.color.rgb = RGBColor(0x47, 0x55, 0x69)


def add_code_block(doc, code_text: str):
    tbl = doc.add_table(rows=1, cols=1)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    cell = tbl.rows[0].cells[0]
    cell.width = Cm(16.0)
    set_cell_shading(cell, "F1F5F9")
    tcPr = cell._tc.get_or_add_tcPr()
    tcBorders = parse_xml(
        f'<w:tcBorders {nsdecls("w")}>'
        f'  <w:left w:val="single" w:sz="18" w:space="0" w:color="{ACCENT_HEX}"/>'
        f'  <w:top w:val="single" w:sz="4" w:space="0" w:color="{BORDER_HEX}"/>'
        f'  <w:bottom w:val="single" w:sz="4" w:space="0" w:color="{BORDER_HEX}"/>'
        f'  <w:right w:val="single" w:sz="4" w:space="0" w:color="{BORDER_HEX}"/>'
        f'</w:tcBorders>'
    )
    tcPr.append(tcBorders)
    p = cell.paragraphs[0]
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(4)
    r = p.add_run(code_text)
    r.font.name = "Consolas"
    r.font.size = Pt(8.8)
    r.font.color.rgb = RGBColor(0x0F, 0x17, 0x2A)
    doc.add_paragraph().paragraph_format.space_after = Pt(4)


def add_page_number_footer(section):
    footer = section.footer
    p = footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r1 = p.add_run("Laporan UAS Komputasi Lunak — Universitas Muhammadiyah Purwokerto  |  Halaman ")
    r1.font.name = "Calibri"
    r1.font.size = Pt(8.5)
    r1.font.color.rgb = RGBColor(0x64, 0x74, 0x8B)
    fldChar1 = OxmlElement("w:fldChar")
    fldChar1.set(qn("w:fldCharType"), "begin")
    instrText = OxmlElement("w:instrText")
    instrText.text = "PAGE"
    fldChar2 = OxmlElement("w:fldChar")
    fldChar2.set(qn("w:fldCharType"), "end")
    r_pg = p.add_run()
    r_pg._r.append(fldChar1)
    r_pg._r.append(instrText)
    r_pg._r.append(fldChar2)
    r_pg.font.name = "Calibri"
    r_pg.font.size = Pt(8.5)
    r_pg.font.color.rgb = RGBColor(0x64, 0x74, 0x8B)


def main():
    create_flowchart(FLOWCHART_PNG)

    with open(DATA_DIR / "eda_summary.json", "r", encoding="utf-8") as f:
        eda = json.load(f)
    with open(METRICS_JSON, "r", encoding="utf-8") as f:
        metrics = json.load(f)
    with open(HISTORY_JSON, "r", encoding="utf-8") as f:
        hist = json.load(f)

    doc = Document()
    section = doc.sections[0]
    section.page_width = Cm(21.0)
    section.page_height = Cm(29.7)
    section.top_margin = Cm(2.2)
    section.bottom_margin = Cm(2.0)
    section.left_margin = Cm(2.5)
    section.right_margin = Cm(2.5)
    section.different_first_page_header_footer = True
    add_page_number_footer(section)

    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(10.5)

    # ==================== HALAMAN SAMPUL ====================
    for _ in range(2):
        doc.add_paragraph()

    p_top = doc.add_paragraph()
    p_top.alignment = WD_ALIGN_PARAGRAPH.CENTER
    rt = p_top.add_run("DRAFT LAPORAN PROYEK UJIAN AKHIR SEMESTER (UAS)\nMATA KULIAH KOMPUTASI LUNAK")
    rt.bold = True
    rt.font.size = Pt(14)
    rt.font.color.rgb = RGBColor(0x1E, 0x3A, 0x8A)

    doc.add_paragraph()
    p_title = doc.add_paragraph()
    p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    rt2 = p_title.add_run(
        "IMPLEMENTASI CONVOLUTIONAL NEURAL NETWORK (CNN)\n"
        "UNTUK KLASIFIKASI JENIS SAMPAH BERDASARKAN CITRA DIGITAL\n"
        "SEBAGAI PENDUKUNG PEMILAH SAMPAH"
    )
    rt2.bold = True
    rt2.font.size = Pt(16.5)
    rt2.font.color.rgb = RGBColor(0x0F, 0x17, 0x2A)

    p_sub = doc.add_paragraph()
    p_sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_sub.paragraph_format.space_before = Pt(8)
    rs = p_sub.add_run("Metode: CNN (MobileNetV2) + Jaringan Syaraf Tiruan (JST) Backpropagation\nDataset: Garbage Classification archive (1) — 12 Kelas (15.515 Citra)")
    rs.italic = True
    rs.font.size = Pt(11)
    rs.font.color.rgb = RGBColor(0x33, 0x41, 0x55)

    for _ in range(3):
        doc.add_paragraph()

    p_dosen = doc.add_paragraph()
    p_dosen.alignment = WD_ALIGN_PARAGRAPH.CENTER
    rd1 = p_dosen.add_run("Dosen Pengampu:\n")
    rd1.font.size = Pt(11)
    rd2 = p_dosen.add_run("Dr. Hindayati Mustafidah, S.Si., M.Kom.")
    rd2.bold = True
    rd2.font.size = Pt(11.5)

    doc.add_paragraph()
    p_grp = doc.add_paragraph()
    p_grp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    rg = p_grp.add_run("Disusun Oleh Kelompok [X]:\n")
    rg.bold = True
    rg.font.size = Pt(11.5)

    cover_members = [
        ["1", "[Nama Anggota 1]", "[NIM Anggota 1]"],
        ["2", "[Nama Anggota 2]", "[NIM Anggota 2]"],
        ["3", "[Nama Anggota 3]", "[NIM Anggota 3]"],
        ["4", "[Nama Anggota 4]", "[NIM Anggota 4]"],
        ["5", "[Nama Anggota 5 (opsional)]", "[NIM Anggota 5]"],
    ]
    add_styled_table(
        doc,
        ["No", "Nama Lengkap", "NIM"],
        cover_members,
        col_widths_cm=[1.5, 8.0, 4.5],
        alignments=[WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.CENTER],
    )

    for _ in range(4):
        doc.add_paragraph()

    p_uni = doc.add_paragraph()
    p_uni.alignment = WD_ALIGN_PARAGRAPH.CENTER
    ru = p_uni.add_run(
        "PROGRAM STUDI TEKNIK INFORMATIKA\n"
        "FAKULTAS TEKNIK DAN SAINS\n"
        "UNIVERSITAS MUHAMMADIYAH PURWOKERTO\n"
        "TAHUN AKADEMIK GASAL 2026/2027"
    )
    ru.bold = True
    ru.font.size = Pt(12.5)
    ru.font.color.rgb = RGBColor(0x1E, 0x3A, 0x8A)

    doc.add_page_break()

    # ==================== RINGKASAN PROYEK & DAFTAR ISI ====================
    add_heading_bar(doc, "RINGKASAN PROYEK", level=1)
    add_body(
        doc,
        "Pemilahan sampah yang tidak tepat menurunkan tingkat daur ulang dan meningkatkan risiko pencemaran "
        "lingkungan, khususnya apabila limbah berbahaya (seperti baterai/B3) atau sampah organik tercampur "
        "dengan material anorganik bernilai ekonomis. Proyek ini membangun sistem klasifikasi jenis sampah "
        "berbasis citra digital menggunakan Convolutional Neural Network (CNN) berarsitektur MobileNetV2 sebagai "
        "ekstraktor fitur dan Jaringan Syaraf Tiruan (JST) Multi-Layer Perceptron dengan algoritma Forward dan "
        "Backpropagation sebagai pengklasifikasi."
    )
    add_body(
        doc,
        f"Dataset yang digunakan adalah Garbage Classification archive (1) sebanyak {eda['total_images']:,} "
        f"citra valid (0 rusak) yang terbagi ke dalam {eda['num_classes']} kelas sampah. Dengan pembagian stratified "
        f"70% pelatihan ({eda['split_counts']['train']:,} citra), 15% validasi ({eda['split_counts']['val']:,} citra), "
        f"dan 15% pengujian ({eda['split_counts']['test']:,} citra), model mencapai akurasi data uji sebesar "
        f"{metrics['accuracy']*100:.2f}%, Macro F1-Score {metrics['macro_f1']:.4f}, Weighted F1-Score "
        f"{metrics['weighted_f1']:.4f}, serta rata-rata waktu inferensi {metrics['avg_inference_time_ms']:.2f} ms/citra "
        "pada perangkat CPU. Seluruh kriteria keberhasilan proyek telah terpenuhi dan dilengkapi prototipe web "
        "interaktif berbasis Streamlit."
    )

    add_heading_bar(doc, "DAFTAR ISI", level=1)
    toc_items = [
        "Halaman Sampul",
        "Ringkasan Proyek",
        "Daftar Isi",
        "A. Judul dan Identitas Anggota Kelompok",
        "B. Permasalahan yang Diselesaikan",
        "C. Dasar Teori Metode yang Digunakan",
        "D. Data yang Digunakan dan Sumbernya",
        "E. Rancangan dan Implementasi Metode",
        "F. Prosedur, Hasil Pengujian, dan Analisis Hasil",
        "G. Kesimpulan",
        "H. Kontribusi Setiap Anggota",
        "Daftar Pustaka",
        "I. Lampiran",
    ]
    for item in toc_items:
        p = doc.add_paragraph()
        p.paragraph_format.space_after = Pt(2)
        p.paragraph_format.left_indent = Cm(0.5)
        r = p.add_run(item)
        r.font.size = Pt(10.5)
        if item[:2] in ("A.", "B.", "C.", "D.", "E.", "F.", "G.", "H.", "I.") or item in ("Halaman Sampul", "Ringkasan Proyek", "Daftar Isi", "Daftar Pustaka"):
            r.bold = True

    doc.add_page_break()

    # ==================== A. JUDUL & IDENTITAS ====================
    add_heading_bar(doc, "A. Judul dan Identitas Anggota Kelompok", level=1)
    add_body(
        doc,
        "Implementasi Convolutional Neural Network (CNN) untuk Klasifikasi Jenis Sampah Berdasarkan Citra Digital "
        "sebagai Pendukung Pemilah Sampah Menggunakan Metode JST Backpropagation.",
        bold_prefix="Judul Proyek: ",
    )
    add_styled_table(
        doc,
        ["No.", "Nama Lengkap", "NIM", "Kelas", "Peran Utama"],
        [
            ["1", "[Nama Anggota 1]", "[NIM 1]", "[V-X]", "Ketua & Integrasi Sistem"],
            ["2", "[Nama Anggota 2]", "[NIM 2]", "[V-X]", "Pengolahan Data & EDA"],
            ["3", "[Nama Anggota 3]", "[NIM 3]", "[V-X]", "Pemodelan CNN & JST Backpropagation"],
            ["4", "[Nama Anggota 4]", "[NIM 4]", "[V-X]", "Evaluasi, Analisis & Prototipe Web"],
            ["5", "[Nama Anggota 5 (opsional)]", "[NIM 5]", "[V-X]", "Penyusunan Laporan & Slide Presentasi"],
        ],
        col_widths_cm=[1.2, 4.8, 3.0, 1.8, 5.2],
        alignments=[WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.LEFT],
    )

    # ==================== B. PERMASALAHAN ====================
    add_heading_bar(doc, "B. Permasalahan yang Diselesaikan", level=1)
    add_heading_bar(doc, "1. Latar Belakang Masalah", level=2)
    add_body(
        doc,
        "Pertumbuhan volume sampah perkotaan tidak diimbangi dengan tingkat pemilahan yang baik di tingkat sumber. "
        "Masyarakat sering kali mengalami kesulitan membedakan kategori sampah seperti plastik, kaca bening, kaca berwarna, "
        "logam, kertas, kardus, tekstil, organik, limbah berbahaya (baterai/B3), serta residu. Akibatnya, sampah "
        "tercampur, nilai daur ulang menurun, dan potensi pencemaran lingkungan meningkat. Pemanfaatan teknik "
        "Komputasi Lunak berbasis Convolutional Neural Network (CNN) dan Jaringan Syaraf Tiruan (JST) Backpropagation "
        "memungkinkan klasifikasi jenis sampah secara otomatis melalui citra digital sehingga dapat membantu proses "
        "pemilahan secara cepat dan konsisten."
    )

    add_heading_bar(doc, "2. Rumusan Masalah", level=2)
    add_bullet(doc, "Bagaimana merancang dan mengimplementasikan arsitektur CNN (MobileNetV2) dengan JST Backpropagation untuk mengklasifikasikan citra sampah ke dalam 12 kelas?")
    add_bullet(doc, "Bagaimana menangani ketidakseimbangan jumlah data antar kelas selama proses pelatihan agar performa tetap merata di seluruh kelas?")
    add_bullet(doc, "Seberapa tinggi tingkat akurasi, Macro F1-Score, dan efisiensi waktu inferensi model pada data uji (unseen data) menggunakan perangkat CPU?")
    add_bullet(doc, "Bagaimana membangun prototipe web interaktif yang menampilkan prediksi jenis sampah beserta rekomendasi pemilahannya?")

    add_heading_bar(doc, "3. Tujuan Proyek", level=2)
    add_bullet(doc, "Mengembangkan sistem klasifikasi citra sampah 12 kelas berbasis CNN MobileNetV2 dan JST Backpropagation.")
    add_bullet(doc, "Menerapkan balanced class weighting dan teknik regularisasi (BatchNorm, Dropout, label smoothing, Early Stopping) untuk mengatasi class imbalance dan overfitting.")
    add_bullet(doc, "Mengukur kinerja model secara objektif menggunakan metrik evaluasi klasifikasi multikelas pada test set.")
    add_bullet(doc, "Menyediakan prototipe aplikasi web Streamlit yang responsif sebagai alat bantu pemilahan sampah.")

    add_heading_bar(doc, "4. Kriteria Keberhasilan", level=2)
    add_styled_table(
        doc,
        ["Kriteria Keberhasilan", "Target", "Alasan Pemilihan"],
        [
            ["Test Accuracy", "≥ 85,0%", "Menjamin ketepatan klasifikasi keseluruhan pada citra baru (unseen data)."],
            ["Macro F1-Score", "≥ 0,80", "Menjamin performa seimbang antar 12 kelas meskipun jumlah data tidak seragam."],
            ["Waktu Inferensi Rata-rata (CPU)", "≤ 500 ms/citra", "Menjamin prototipe berjalan responsif tanpa ketergantungan pada GPU."],
        ],
        col_widths_cm=[5.2, 3.0, 7.8],
        alignments=[WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.LEFT],
    )

    # ==================== C. DASAR TEORI ====================
    add_heading_bar(doc, "C. Dasar Teori Metode yang Digunakan", level=1)

    add_heading_bar(doc, "1. Jaringan Syaraf Tiruan (JST)", level=2)
    add_body(
        doc,
        "Jaringan Syaraf Tiruan (Artificial Neural Network) merupakan model komputasi lunak yang meniru struktur "
        "jaringan saraf biologis manusia (Goodfellow dkk., 2016). JST terdiri atas lapisan masukan (input layer), "
        "lapisan tersembunyi (hidden layer), dan lapisan keluaran (output layer) yang dihubungkan oleh bobot (w) dan "
        "bias (b). Pada lapisan tersembunyi digunakan fungsi aktivasi non-linear ReLU (Rectified Linear Unit):"
    )
    add_formula(doc, "ReLU(z) = max(0, z)")

    add_heading_bar(doc, "2. Convolutional Neural Network (CNN)", level=2)
    add_body(
        doc,
        "CNN adalah arsitektur deep learning yang dirancang khusus untuk data berstruktur spasial seperti citra "
        "digital (LeCun dkk., 2015). CNN mengekstrak fitur visual secara bertingkat—mulai dari tepi, warna, dan tekstur "
        "hingga bentuk objek kompleks—melalui operasi konvolusi, aktivasi non-linear, dan pooling."
    )

    add_heading_bar(doc, "3. Transfer Learning & Arsitektur MobileNetV2", level=2)
    add_body(
        doc,
        "Transfer learning memanfaatkan bobot konvolusi hasil pelatihan pada dataset berskala besar (ImageNet) untuk "
        "mempercepat konvergensi dan meningkatkan akurasi pada tugas baru. MobileNetV2 (Sandler dkk., 2018) dipilih "
        "karena sangat ringan untuk CPU melalui teknik Depthwise Separable Convolution serta blok Inverted Residual "
        "with Linear Bottleneck. Pada sistem ini, backbone MobileNetV2 menghasilkan vektor fitur berdimensi 1.280."
    )

    add_heading_bar(doc, "4. Forward Propagation & Softmax", level=2)
    add_body(
        doc,
        "Forward propagation meneruskan sinyal dari input hingga menghasilkan vektor logits z untuk 12 kelas sampah. "
        "Fungsi aktivasi Softmax mengubah logits menjadi distribusi probabilitas bernilai 0 hingga 1 dengan jumlah total 1:"
    )
    add_formula(doc, "P(y = i | x) = exp(zᵢ) / Σⱼ exp(zⱼ)   untuk i, j = 1, ..., C (C = 12)")

    add_heading_bar(doc, "5. Weighted Cross-Entropy Loss", level=2)
    add_body(
        doc,
        "Fungsi loss mengukur kesalahan antara prediksi model dan label aktual. Untuk mengatasi ketimpangan jumlah "
        "data antar kelas, diterapkan pembobotan kelas seimbang (wᵢ) serta label smoothing (0,05):"
    )
    add_formula(doc, "L = − Σᵢ wᵢ · yᵢ · log(ŷᵢ)")

    add_heading_bar(doc, "6. Backpropagation & Optimizer Adam", level=2)
    add_body(
        doc,
        "Algoritma Backpropagation (Rumelhart dkk., 1986) menghitung gradien error terhadap seluruh bobot JST secara "
        "mundur menggunakan aturan rantai (chain rule) kalkulus:"
    )
    add_formula(doc, "∂L / ∂w⁽ˡ⁾ = (∂L / ∂a⁽ˡ⁾) · (∂a⁽ˡ⁾ / ∂z⁽ˡ⁾) · (∂z⁽ˡ⁾ / ∂w⁽ˡ⁾)")
    add_body(
        doc,
        "Gradien yang diperoleh melalui proses loss.backward() kemudian digunakan oleh optimizer Adam (Kingma & Ba, 2015) "
        "untuk memperbarui bobot JST secara adaptif (optimizer.step()), disertai penyesuaian laju belajar otomatis "
        "menggunakan ReduceLROnPlateau."
    )

    # ==================== D. DATA ====================
    add_heading_bar(doc, "D. Data yang Digunakan dan Sumbernya", level=1)
    add_body(
        doc,
        f"Dataset yang digunakan adalah Garbage Classification archive (1) yang bersumber dari repositori publik Kaggle "
        f"(direktori lokal: {eda['dataset_dir']}). Hasil verifikasi integritas menunjukkan seluruh {eda['total_images']:,} "
        f"citra dalam kondisi valid (0 citra rusak) dan terbagi menjadi {eda['num_classes']} kelas sampah. Pembagian "
        "data dilakukan secara stratified split (random_state = 42) dengan rasio 70% training, 15% validation, dan 15% test."
    )

    import pandas as pd
    df_splits = pd.read_csv(DATA_DIR / "splits.csv")
    ct = pd.crosstab(df_splits["label"], df_splits["split"]).reindex(CLASS_NAMES)[["train", "val", "test"]]
    data_rows = []
    for i, c in enumerate(CLASS_NAMES, start=1):
        tr, va, te = int(ct.loc[c, "train"]), int(ct.loc[c, "val"]), int(ct.loc[c, "test"])
        tot = tr + va + te
        pct = 100.0 * tot / eda["total_images"]
        data_rows.append([str(i), c, CLASS_INFO[c]["nama_id"], CLASS_INFO[c]["kategori"], f"{tr:,}", f"{va:,}", f"{te:,}", f"{tot:,}", f"{pct:.1f}%"])
    data_rows.append(["", "TOTAL", "", "", f"{eda['split_counts']['train']:,}", f"{eda['split_counts']['val']:,}", f"{eda['split_counts']['test']:,}", f"{eda['total_images']:,}", "100,0%"])

    add_styled_table(
        doc,
        ["No", "Kelas (EN)", "Nama ID", "Kategori", "Train", "Val", "Test", "Total", "%"],
        data_rows,
        col_widths_cm=[0.8, 2.3, 2.5, 3.6, 1.4, 1.2, 1.2, 1.5, 1.5],
        alignments=[
            WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.LEFT,
            WD_ALIGN_PARAGRAPH.RIGHT, WD_ALIGN_PARAGRAPH.RIGHT, WD_ALIGN_PARAGRAPH.RIGHT, WD_ALIGN_PARAGRAPH.RIGHT, WD_ALIGN_PARAGRAPH.RIGHT,
        ],
    )

    add_body(
        doc,
        "Resolusi asli citra bervariasi (5 resolusi terbanyak: 400×533 sebanyak 2.590 citra, 512×384 sebanyak 2.358 citra, "
        "225×225 sebanyak 2.004 citra, 400×534 sebanyak 1.077 citra, dan 275×183 sebanyak 691 citra). Seluruh citra "
        "diseragamkan menjadi 224×224 piksel RGB saat prapemrosesan."
    )

    add_figure(doc, OUTPUTS_DIR / "eda_distribusi_kelas.png", "Gambar 1. Distribusi total citra dan pembagian stratified split (12 kelas, N = 15.515).", width_inches=6.2)
    add_figure(doc, OUTPUTS_DIR / "eda_sampel_gambar.png", "Gambar 2. Contoh citra dari masing-masing 12 kelas dataset archive (1).", width_inches=5.2)

    # ==================== E. RANCANGAN & IMPLEMENTASI ====================
    add_heading_bar(doc, "E. Rancangan dan Implementasi Metode", level=1)

    add_heading_bar(doc, "1. Input, Prapemrosesan, dan Output", level=2)
    add_bullet(doc, "Citra sampah RGB berformat JPG, JPEG, PNG, BMP, atau WEBP.", bold_prefix="Input: ")
    add_bullet(doc, "Konversi RGB, resize ke 224×224 piksel, konversi tensor, dan normalisasi standar ImageNet (mean = [0.485, 0.456, 0.406], std = [0.229, 0.224, 0.225]).", bold_prefix="Prapemrosesan: ")
    add_bullet(doc, "Prediksi kelas sampah (12 kelas), persentase keyakinan (confidence score), distribusi probabilitas seluruh kelas, serta rekomendasi tempat sampah dan saran pengolahan.", bold_prefix="Output: ")

    add_heading_bar(doc, "2. Arsitektur Model & Hyperparameter", level=2)
    add_styled_table(
        doc,
        ["Komponen / Parameter", "Konfigurasi"],
        [
            ["CNN Feature Extractor", "MobileNetV2 pretrained ImageNet (frozen backbone) → 1.280 fitur"],
            ["JST Classifier Head (MLP)", "Linear(1280→512) + BatchNorm + ReLU + Dropout(0.4) → Linear(512→128) + BatchNorm + ReLU + Dropout(0.3) → Linear(128→12)"],
            ["Fungsi Loss", "CrossEntropyLoss (balanced class weights, label_smoothing = 0.05)"],
            ["Optimizer & Scheduler", "Adam (lr = 1e-3, weight_decay = 1e-4) + ReduceLROnPlateau (factor = 0.5, patience = 5)"],
            ["Batch Size / Max Epoch", "64 / 80 epoch dengan Early Stopping (patience = 15)"],
            ["Perangkat Komputasi", "CPU (Intel Core i3-1115G4, RAM 7,7 GB)"],
        ],
        col_widths_cm=[5.2, 10.8],
        alignments=[WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.LEFT],
    )

    add_heading_bar(doc, "3. Diagram Alur Sistem", level=2)
    add_figure(doc, FLOWCHART_PNG, "Gambar 3. Diagram alur perancangan dan implementasi sistem CNN + JST Backpropagation.", width_inches=4.9)

    add_heading_bar(doc, "4. Struktur Modul Program Python", level=2)
    add_styled_table(
        doc,
        ["Nama File", "Fungsi Utama"],
        [
            ["config.py", "Konfigurasi path dataset, 12 kelas, panduan pemilahan Bahasa Indonesia, hyperparameter, dan kriteria keberhasilan."],
            ["model.py", "Definisi arsitektur JSTClassifierHead & WasteClassifierCNN serta fungsi pemuatan checkpoint .pth."],
            ["prepare_data.py", "Verifikasi integritas 15.515 citra, stratified split 70/15/15, dan visualisasi EDA."],
            ["train.py", "Ekstraksi fitur CNN (dengan caching), pelatihan JST Forward & Backpropagation, Early Stopping, dan kurva training."],
            ["evaluate.py", "Evaluasi test set (2.328 citra unseen), confusion matrix 12×12, dan grid kesalahan klasifikasi."],
            ["app.py", "Prototipe web interaktif berbasis Streamlit (tab Demo Klasifikasi, Hasil Evaluasi, dan Arsitektur)."],
        ],
        col_widths_cm=[3.8, 12.2],
        alignments=[WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.LEFT],
    )

    # ==================== F. PENGUJIAN & ANALISIS ====================
    add_heading_bar(doc, "F. Prosedur, Hasil Pengujian, dan Analisis Hasil", level=1)

    add_heading_bar(doc, "1. Prosedur dan Skenario Pengujian", level=2)
    add_bullet(doc, "Validasi integritas seluruh 15.515 file citra pada folder archive (1).")
    add_bullet(doc, "Pelatihan JST Backpropagation menggunakan data training (10.860 citra) dengan pemantauan validation loss dan Macro F1 pada data validasi (2.327 citra).")
    add_bullet(doc, "Pengujian akhir (unseen data) pada 2.328 citra test set untuk menghitung Accuracy, Precision, Recall, Macro F1-Score, Weighted F1-Score, dan Confusion Matrix 12×12.")
    add_bullet(doc, "Pengukuran kecepatan inferensi rata-rata per citra di CPU serta uji coba fungsional prototipe web Streamlit.")

    add_heading_bar(doc, "2. Hasil Pelatihan", level=2)
    add_body(
        doc,
        f"Ekstraksi fitur seluruh 15.515 citra menggunakan MobileNetV2 selesai dalam 455,6 detik (tersimpan dalam cache). "
        f"Pelatihan JST Backpropagation berlangsung selama {hist['training_time_sec']:.2f} detik dan mencapai kondisi "
        f"optimal pada epoch ke-{hist['best_epoch']} (Early Stopping dipicu pada epoch ke-68) dengan "
        f"Validation Loss {hist['best_val_loss']:.4f}, Validation Accuracy {hist['best_val_acc']*100:.2f}%, "
        f"dan Validation Macro F1 {hist['best_val_macro_f1']:.4f}."
    )
    add_figure(doc, OUTPUTS_DIR / "training_curves.png", "Gambar 4. Kurva Cross-Entropy Loss, Akurasi, dan Macro F1-Score selama pelatihan.", width_inches=6.2)

    add_heading_bar(doc, "3. Hasil Pengujian Test Set & Verifikasi Kriteria Keberhasilan", level=2)
    crit = metrics["success_criteria_check"]
    correct_cnt = metrics["num_test_images"] - metrics["num_misclassified"]
    add_styled_table(
        doc,
        ["Kriteria Evaluasi", "Target", "Hasil Aktual (Test Set)", "Status"],
        [
            ["Test Accuracy", crit["test_accuracy"]["target"], f"{crit['test_accuracy']['actual']} ({correct_cnt:,}/{metrics['num_test_images']:,} benar)", "LULUS" if crit["test_accuracy"]["passed"] else "BELUM"],
            ["Macro F1-Score", crit["macro_f1"]["target"], crit["macro_f1"]["actual"], "LULUS" if crit["macro_f1"]["passed"] else "BELUM"],
            ["Weighted F1-Score", "—", f"{metrics['weighted_f1']:.4f}", "—"],
            ["Rata-rata Inferensi (CPU)", crit["avg_inference_time_ms"]["target"], crit["avg_inference_time_ms"]["actual"], "LULUS" if crit["avg_inference_time_ms"]["passed"] else "BELUM"],
        ],
        col_widths_cm=[4.8, 2.8, 5.8, 2.6],
        alignments=[WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.CENTER],
    )

    per_cls_rows = []
    for c in CLASS_NAMES:
        st = metrics["per_class"][c]
        per_cls_rows.append([
            f"{c} ({CLASS_INFO[c]['nama_id']})",
            f"{st['precision']:.4f}",
            f"{st['recall']:.4f}",
            f"{st['f1-score']:.4f}",
            str(int(st["support"])),
        ])
    per_cls_rows.append(["Macro Avg", f"{metrics['macro_precision']:.4f}", f"{metrics['macro_recall']:.4f}", f"{metrics['macro_f1']:.4f}", str(metrics["num_test_images"])])
    per_cls_rows.append(["Weighted Avg", f"{metrics['per_class']['weighted avg']['precision']:.4f}", f"{metrics['per_class']['weighted avg']['recall']:.4f}", f"{metrics['weighted_f1']:.4f}", str(metrics["num_test_images"])])

    add_styled_table(
        doc,
        ["Kelas Sampah", "Precision", "Recall", "F1-Score", "Support"],
        per_cls_rows,
        col_widths_cm=[6.2, 2.5, 2.5, 2.5, 2.3],
        alignments=[WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.CENTER],
    )

    add_figure(doc, OUTPUTS_DIR / "confusion_matrix.png", "Gambar 5. Confusion matrix hasil pengujian pada 2.328 citra Test Set (12 kelas).", width_inches=6.3)
    add_figure(doc, OUTPUTS_DIR / "misclassified_samples.png", "Gambar 6. Contoh kesalahan klasifikasi pada Test Set (menampilkan 12 dari 81 kesalahan).", width_inches=5.8)

    add_heading_bar(doc, "4. Analisis Hasil", level=2)
    add_bullet(
        doc,
        "Nilai Test Accuracy (96,52%) sangat dekat dengan Validation Accuracy (96,73%), menandakan model tidak mengalami overfitting yang signifikan. Selisih kecil antara Macro F1 (0,9546) dan Weighted F1 (0,9653) menunjukkan strategi balanced class weighting berhasil menjaga akurasi kelas minoritas (brown-glass F1 = 0,9783; green-glass F1 = 0,9524; trash F1 = 0,9662).",
        bold_prefix="Generalisasi & Keseimbangan Kelas: ",
    )
    add_bullet(
        doc,
        "Dari 81 kesalahan prediksi (3,48%), kebingungan terbanyak terjadi pada kelas yang memiliki kemiripan visual wajar: clothes → shoes (13 citra, sama-sama kategori fesyen/tekstil), plastic ↔ white-glass (11 citra gabungan, karena keduanya sering berupa wadah transparan), serta plastic → paper (5 citra) dan metal → plastic (4 citra).",
        bold_prefix="Analisis Pola Kesalahan: ",
    )
    add_bullet(
        doc,
        "Waktu inferensi rata-rata 23,35 ms per citra (~42 citra/detik) pada CPU standar membuktikan model sangat ringan dan layak diimplementasikan pada prototipe web maupun perangkat pemilah sampah tanpa GPU khusus.",
        bold_prefix="Efisiensi Komputasi: ",
    )

    # ==================== G. KESIMPULAN ====================
    add_heading_bar(doc, "G. Kesimpulan", level=1)
    add_bullet(doc, "Sistem klasifikasi jenis sampah 12 kelas berbasis CNN (MobileNetV2) dan JST Backpropagation (MLP) berhasil dibangun dan diuji menggunakan dataset archive (1) sebanyak 15.515 citra valid.")
    add_bullet(doc, "Seluruh kriteria keberhasilan terpenuhi dengan hasil Test Accuracy 96,52% (target ≥ 85%), Macro F1-Score 0,9546 (target ≥ 0,80), dan waktu inferensi 23,35 ms/citra di CPU (target ≤ 500 ms).")
    add_bullet(doc, "Penerapan balanced class weighting, BatchNorm, Dropout, label smoothing, dan Early Stopping efektif menjaga keseimbangan performa antar kelas.")
    add_bullet(doc, "Prototipe web interaktif berbasis Streamlit telah berfungsi untuk mengklasifikasikan citra sampah sekaligus memberikan rekomendasi pemilahan (organik, anorganik daur ulang, tekstil, B3, dan residu).")
    add_bullet(doc, "Pengembangan selanjutnya dapat mencakup fine-tuning lapisan atas MobileNetV2, penambahan data lapangan dengan latar belakang kompleks, serta peningkatan pembeda antara plastik dan kaca bening.")

    # ==================== H. KONTRIBUSI ====================
    add_heading_bar(doc, "H. Kontribusi Setiap Anggota", level=1)
    add_styled_table(
        doc,
        ["No.", "Nama Anggota", "Kontribusi Spesifik", "Persentase"],
        [
            ["1", "[Nama Anggota 1]", "Koordinasi proyek, perancangan arsitektur sistem, integrasi akhir & pengujian demo", "20%–25%"],
            ["2", "[Nama Anggota 2]", "Pengumpulan dataset archive (1), verifikasi data, stratified split, dan EDA (prepare_data.py)", "20%–25%"],
            ["3", "[Nama Anggota 3]", "Implementasi model CNN MobileNetV2 & JST Backpropagation, pelatihan (model.py, train.py)", "20%–25%"],
            ["4", "[Nama Anggota 4]", "Evaluasi test set, confusion matrix, analisis error, & prototipe Streamlit (evaluate.py, app.py)", "20%–25%"],
            ["5", "[Nama Anggota 5 (opsional)]", "Penyusunan laporan akhir, daftar pustaka, slide presentasi & dokumentasi", "20%"],
        ],
        col_widths_cm=[1.2, 4.0, 8.6, 2.2],
        alignments=[WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.CENTER],
    )

    # ==================== DAFTAR PUSTAKA ====================
    add_heading_bar(doc, "Daftar Pustaka", level=1)
    refs = [
        "Goodfellow, I., Bengio, Y., & Courville, A. (2016). Deep Learning. MIT Press.",
        "Kingma, D. P., & Ba, J. (2015). Adam: A Method for Stochastic Optimization. Proceedings of the 3rd International Conference on Learning Representations (ICLR).",
        "LeCun, Y., Bengio, Y., & Hinton, G. (2015). Deep Learning. Nature, 521(7553), 436–444.",
        "Mostafa, M. (2020). Garbage Classification (12 Classes) [Dataset]. Kaggle.",
        "Paszke, A., dkk. (2019). PyTorch: An Imperative Style, High-Performance Deep Learning Library. Advances in Neural Information Processing Systems (NeurIPS), 32.",
        "Rumelhart, D. E., Hinton, G. E., & Williams, R. J. (1986). Learning representations by back-propagating errors. Nature, 323(6088), 533–536.",
        "Sandler, M., Howard, A., Zhu, M., Zhmoginov, A., & Chen, L.-C. (2018). MobileNetV2: Inverted Residuals and Linear Bottlenecks. Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR), 4510–4520.",
    ]
    for ref in refs:
        p = doc.add_paragraph()
        p.paragraph_format.left_indent = Cm(0.8)
        p.paragraph_format.first_line_indent = Cm(-0.8)
        p.paragraph_format.space_after = Pt(4)
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        r = p.add_run(ref)
        r.font.name = "Calibri"
        r.font.size = Pt(10)

    # ==================== I. LAMPIRAN ====================
    add_heading_bar(doc, "I. Lampiran", level=1)
    add_heading_bar(doc, "1. Screenshot Prototipe Web", level=2)
    add_body(
        doc,
        "[Tempelkan tangkapan layar (screenshot) aplikasi Streamlit http://localhost:8501 di bagian ini: "
        "(a) Tab Demo Klasifikasi beserta hasil prediksi dan rekomendasi pemilahan sampah, dan "
        "(b) Tab Hasil Evaluasi & Metrik.]",
        justify=False,
    )

    add_heading_bar(doc, "2. Daftar File Source Code Python", level=2)
    add_body(
        doc,
        "Seluruh kode sumber tersimpan pada direktori D:\\UAS\\sistem_klasifikasi_sampah\\ yang meliputi: "
        "config.py, model.py, prepare_data.py, train.py, evaluate.py, app.py, serta requirements.txt."
    )

    add_heading_bar(doc, "3. Petunjuk Menjalankan Program (Windows PowerShell)", level=2)
    run_cmd_text = (
        "# 1. Masuk ke folder proyek\n"
        "cd D:\\UAS\\sistem_klasifikasi_sampah\n\n"
        "# 2. Aktifkan virtual environment\n"
        ".\\.venv\\Scripts\\Activate.ps1\n\n"
        "# 3. Jalankan pipeline (opsional jika model & hasil sudah tersedia)\n"
        "python prepare_data.py   # Verifikasi data, EDA & stratified split\n"
        "python train.py          # Ekstraksi fitur CNN & training JST Backpropagation\n"
        "python evaluate.py       # Evaluasi lengkap pada test set\n\n"
        "# 4. Jalankan prototipe web interaktif (buka http://localhost:8501)\n"
        "streamlit run app.py"
    )
    add_code_block(doc, run_cmd_text)

    OUT_DOCX.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(OUT_DOCX))
    print(f"[INFO] Diagram alur disimpan ke : {FLOWCHART_PNG}")
    print(f"[INFO] Dokumen Word disimpan ke : {OUT_DOCX}")


if __name__ == "__main__":
    main()
