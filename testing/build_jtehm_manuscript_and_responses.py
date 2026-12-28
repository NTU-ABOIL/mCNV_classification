#!/usr/bin/env python3
"""
Build the Complete Revised IEEE JTEHM Manuscript (.docx), Point-by-Point
Response to Reviewers (.docx + .md), and Detailed Edit Log (.docx + .md).

Template Base : Uploaded IEEE JTEHM Word template
                (/home/cbchueh/.gemini/antigravity/brain/a83b35c8-1a2e-4f63-8875-5687f44666d0/.user_uploaded/media_1798430625089_5deeb382.docx)
Original Style: Preserves the academic writing voice, equation structure, and
                narrative flow of mCNV_JBHI_Final_04.pdf while upgrading all
                methods, controlled paired results, baselines (excluding
                ConvNeXt-Tiny, reserved for future multi-center work),
                calibration/statistical rigor, and minimal-word figures.
"""

import os
import shutil
import zipfile
import xml.etree.ElementTree as ET

import docx
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.enum.section import WD_SECTION
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import qn, nsdecls

# ---------------------------------------------------------------------------
# PATHS
# ---------------------------------------------------------------------------
ROOT = os.environ.get(
    "MCNV_PROJECT_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
TEMPLATE_DOCX = os.environ.get(
    "MCNV_TEMPLATE_DOCX",
    "/home/cbchueh/.gemini/antigravity/brain/a83b35c8-1a2e-4f63-8875-5687f44666d0/.user_uploaded/media_1798430625089_5deeb382.docx",
)
PACK_ROOT = os.path.join(ROOT, "outputs", "manuscript_revision_pack")
STYLE_ROOT = os.path.join(PACK_ROOT, "figures_minimal_origstyle")
ORIG_DIAG_DIR = os.path.join(STYLE_ROOT, "orig_diagrams")
COMP_FIG_DIR = os.path.join(STYLE_ROOT, "composites")

OUT_MANUSCRIPT_DOCX = os.path.join(PACK_ROOT, "mCNV_JTEHM_Revised_Manuscript.docx")
OUT_RESPONSE_DOCX = os.path.join(PACK_ROOT, "Point_by_Point_Response_to_Reviewers.docx")
OUT_RESPONSE_MD = os.path.join(PACK_ROOT, "Point_by_Point_Response_to_Reviewers.md")
OUT_EDITLOG_DOCX = os.path.join(PACK_ROOT, "Manuscript_Detailed_Edit_Log.docx")
OUT_EDITLOG_MD = os.path.join(PACK_ROOT, "Manuscript_Detailed_Edit_Log.md")


# ---------------------------------------------------------------------------
# DOCX XML HELPERS
# ---------------------------------------------------------------------------
def set_section_columns(section, ncols: int, space_twips: int = 420):
    sectPr = section._sectPr
    for c in sectPr.xpath("./w:cols"):
        sectPr.remove(c)
    cols = OxmlElement("w:cols")
    if ncols > 1:
        cols.set(qn("w:num"), str(ncols))
        cols.set(qn("w:space"), str(space_twips))
    else:
        cols.set(qn("w:num"), "1")
        cols.set(qn("w:space"), "720")
    sectPr.append(cols)


def set_section_margins(section):
    section.page_width = Inches(8.5)
    section.page_height = Inches(11.0)
    section.left_margin = Inches(0.62)
    section.right_margin = Inches(0.62)
    section.top_margin = Inches(0.68)
    section.bottom_margin = Inches(0.68)


def add_formatted_runs(p, segments, default_size=None, font_name="Times New Roman"):
    """
    segments: list of str or dict {"t": str, "b": bool, "i": bool, "sub": bool, "sup": bool, "sz": float}
    """
    for seg in segments:
        if isinstance(seg, str):
            r = p.add_run(seg)
            r.font.name = font_name
            if default_size:
                r.font.size = Pt(default_size)
        else:
            r = p.add_run(seg["t"])
            r.font.name = font_name
            if seg.get("b"):
                r.bold = True
            if seg.get("i"):
                r.italic = True
            if seg.get("sub"):
                r.font.subscript = True
            if seg.get("sup"):
                r.font.superscript = True
            sz = seg.get("sz", default_size)
            if sz:
                r.font.size = Pt(sz)
    return p


def add_body_p(doc, segments, style="Text", first_indent=0.15, space_after=3):
    p = doc.add_paragraph(style=style)
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.first_line_indent = Inches(first_indent)
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = 1.05
    add_formatted_runs(p, segments, default_size=9.5)
    return p


def add_equation_p(doc, eq_segments, eq_num_str, line1_segments=None):
    """Native IEEE column-safe display equation using right tab stop at column width (3.42 in)."""
    if line1_segments is not None:
        p_top = doc.add_paragraph(style="Equation")
        p_top.alignment = WD_ALIGN_PARAGRAPH.LEFT
        p_top.paragraph_format.left_indent = Inches(0.14)
        p_top.paragraph_format.first_line_indent = Inches(0)
        p_top.paragraph_format.space_before = Pt(3)
        p_top.paragraph_format.space_after = Pt(1)
        p_top.paragraph_format.keep_with_next = True
        add_formatted_runs(p_top, line1_segments, default_size=9.0)

    p = doc.add_paragraph(style="Equation")
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.left_indent = Inches(0.26 if line1_segments is not None else 0.14)
    p.paragraph_format.first_line_indent = Inches(0)
    p.paragraph_format.space_before = Pt(1 if line1_segments is not None else 3)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.tab_stops.clear_all()
    p.paragraph_format.tab_stops.add_tab_stop(Inches(3.40), docx.enum.text.WD_TAB_ALIGNMENT.RIGHT)
    add_formatted_runs(p, list(eq_segments) + [f"\t({eq_num_str})"], default_size=9.0)


def add_inline_figure(doc, img_path, width_in, caption_segments):
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.first_line_indent = Inches(0)
    p_img.paragraph_format.space_before = Pt(6)
    p_img.paragraph_format.space_after = Pt(2)
    p_img.paragraph_format.keep_with_next = True
    run = p_img.add_run()
    run.add_picture(img_path, width=Inches(width_in))

    p_cap = doc.add_paragraph(style="Figure Caption")
    p_cap.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p_cap.paragraph_format.first_line_indent = Inches(0)
    p_cap.paragraph_format.space_before = Pt(1)
    p_cap.paragraph_format.space_after = Pt(7)
    add_formatted_runs(p_cap, caption_segments, default_size=8.0)


def add_fullwidth_block_start(doc):
    sec = doc.add_section(WD_SECTION.CONTINUOUS)
    set_section_margins(sec)
    set_section_columns(sec, 1)
    return sec


def add_twocol_block_resume(doc):
    sec = doc.add_section(WD_SECTION.CONTINUOUS)
    set_section_margins(sec)
    set_section_columns(sec, 2, space_twips=420)
    return sec


def add_ieee_table(doc, roman_num, title_text, headers, rows, col_widths, footnote_text=None, bold_rows=()):
    """Add an IEEE booktabs-style Roman-numeral table (double top rule, thin header rule, bottom rule)."""
    p_num = doc.add_paragraph(style="Table Title")
    p_num.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_num.paragraph_format.first_line_indent = Inches(0)
    p_num.paragraph_format.space_before = Pt(6)
    p_num.paragraph_format.space_after = Pt(1)
    p_num.paragraph_format.keep_with_next = True
    add_formatted_runs(p_num, [{"t": f"TABLE {roman_num}", "b": True}], default_size=8.5)

    p_tit = doc.add_paragraph(style="Table Title")
    p_tit.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_tit.paragraph_format.first_line_indent = Inches(0)
    p_tit.paragraph_format.space_before = Pt(0)
    p_tit.paragraph_format.space_after = Pt(3)
    p_tit.paragraph_format.keep_with_next = True
    add_formatted_runs(p_tit, [title_text.upper()], default_size=8.0)

    tbl = doc.add_table(rows=len(rows) + 1, cols=len(headers))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False

    tblPr = tbl._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        '<w:top w:val="double" w:sz="6" w:space="0" w:color="000000"/>'
        '<w:left w:val="none"/>'
        '<w:bottom w:val="single" w:sz="8" w:space="0" w:color="000000"/>'
        '<w:right w:val="none"/>'
        '<w:insideH w:val="none"/>'
        '<w:insideV w:val="none"/>'
        "</w:tblBorders>"
    )
    tblPr.append(borders)

    # Header row
    hdr_cells = tbl.rows[0].cells
    trPr = tbl.rows[0]._tr.get_or_add_trPr()
    trPr.append(parse_xml(f'<w:tblHeader {nsdecls("w")}/>'))
    for j, (h_txt, w_in) in enumerate(zip(headers, col_widths)):
        cell = hdr_cells[j]
        cell.width = Inches(w_in)
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        tcPr = cell._tc.get_or_add_tcPr()
        tcPr.append(parse_xml(
            f'<w:tcBorders {nsdecls("w")}>'
            '<w:bottom w:val="single" w:sz="6" w:space="0" w:color="000000"/>'
            "</w:tcBorders>"
        ))
        tcPr.append(parse_xml(
            f'<w:tcMar {nsdecls("w")}>'
            '<w:top w:w="45" w:type="dxa"/><w:bottom w:w="45" w:type="dxa"/>'
            '<w:left w:w="45" w:type="dxa"/><w:right w:w="45" w:type="dxa"/>'
            "</w:tcMar>"
        ))
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.first_line_indent = Inches(0)
        p.paragraph_format.space_before = Pt(1)
        p.paragraph_format.space_after = Pt(1)
        add_formatted_runs(p, [{"t": h_txt, "b": True}], default_size=7.6)

    # Data rows
    for i, rdata in enumerate(rows):
        rcells = tbl.rows[i + 1].cells
        r_trPr = tbl.rows[i + 1]._tr.get_or_add_trPr()
        r_trPr.append(parse_xml(f'<w:cantSplit {nsdecls("w")}/>'))
        is_b = i in bold_rows
        for j, (val, w_in) in enumerate(zip(rdata, col_widths)):
            cell = rcells[j]
            cell.width = Inches(w_in)
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            tcPr = cell._tc.get_or_add_tcPr()
            tcPr.append(parse_xml(
                f'<w:tcMar {nsdecls("w")}>'
                '<w:top w:w="32" w:type="dxa"/><w:bottom w:w="32" w:type="dxa"/>'
                '<w:left w:w="45" w:type="dxa"/><w:right w:w="45" w:type="dxa"/>'
                "</w:tcMar>"
            ))
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.first_line_indent = Inches(0)
            p.paragraph_format.space_before = Pt(0.5)
            p.paragraph_format.space_after = Pt(0.5)
            if isinstance(val, list):
                add_formatted_runs(p, val, default_size=7.5)
            else:
                add_formatted_runs(p, [{"t": str(val), "b": is_b}], default_size=7.5)

    if footnote_text:
        p_fn = doc.add_paragraph()
        p_fn.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p_fn.paragraph_format.first_line_indent = Inches(0)
        p_fn.paragraph_format.space_before = Pt(2)
        p_fn.paragraph_format.space_after = Pt(6)
        add_formatted_runs(p_fn, [footnote_text], default_size=7.3)
    else:
        p_sp = doc.add_paragraph()
        p_sp.paragraph_format.space_before = Pt(0)
        p_sp.paragraph_format.space_after = Pt(4)


def OCTh():
    return ["OCT", {"t": "h", "sub": True}]


def OCTv():
    return ["OCT", {"t": "v", "sub": True}]


# ---------------------------------------------------------------------------
# PATCH FIRST-PAGE UNNUMBERED FOOTNOTE & HEADER IN DOCX ZIP
# ---------------------------------------------------------------------------
def patch_footnotes_and_header(docx_path):
    tmp_path = docx_path + ".tmp"
    ns_w = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
    ET.register_namespace("w", ns_w)

    footnote_paragraphs = [
        "This work was supported in part by the National Science and Technology Council (NSTC), Taiwan, Republic of China (ROC), under Grants NSTC 112-2221-E-002-034-MY3 and 114-2223-E-002-005-MY4; in part by National Taiwan University Hospital under Grant 114-UN0061; and in part by National Taiwan University under the Royal Palm Elite Doctoral Scholarship (Chuan-Bor Chueh). (Corresponding authors: Hsiang-Chieh Lee; Tzyy-Chang Ho; Cheng-Kuang Lee.)",
        "Wei-Chung Cheng, Chuan-Bor Chueh, and Zi-Cen Liu are with the Graduate Institute of Photonics and Optoelectronics, National Taiwan University, Taipei 10617, Taiwan (e-mail: r13941062@ntu.edu.tw; f06941077@ntu.edu.tw; r11941069@ntu.edu.tw).",
        "Mei-Chi Tsui and Tzyy-Chang Ho are with the Department of Ophthalmology, National Taiwan University Hospital, Taipei 10002, Taiwan, and the College of Medicine, National Taiwan University, Taipei 10051, Taiwan (e-mail: meichitsui@gmail.com; hotchang@ntu.edu.tw).",
        "Cheng-Kuang Lee is with the NVIDIA AI Technology Center, Taipei 11492, Taiwan (e-mail: ckl@nvidia.com).",
        "Hsiang-Chieh Lee is with the Graduate Institute of Photonics and Optoelectronics, the Department of Electrical Engineering, and the Molecular Imaging Center, National Taiwan University, Taipei 10617, Taiwan (e-mail: hclee2@ntu.edu.tw).",
    ]

    with zipfile.ZipFile(docx_path, "r") as zin, zipfile.ZipFile(tmp_path, "w", zipfile.ZIP_DEFLATED) as zout:
        for item in zin.infolist():
            data = zin.read(item.filename)
            if item.filename == "word/footnotes.xml":
                root = ET.fromstring(data)
                for fn in list(root.findall(f"{{{ns_w}}}footnote")):
                    fid = fn.attrib.get(f"{{{ns_w}}}id")
                    if fid not in ("-1", "0", "2"):
                        root.remove(fn)
                    elif fid == "2":
                        for child in list(fn):
                            fn.remove(child)
                        for p_txt in footnote_paragraphs:
                            p_el = ET.SubElement(fn, f"{{{ns_w}}}p")
                            pPr = ET.SubElement(p_el, f"{{{ns_w}}}pPr")
                            pStyle = ET.SubElement(pPr, f"{{{ns_w}}}pStyle")
                            pStyle.set(f"{{{ns_w}}}val", "FootnoteText")
                            jc = ET.SubElement(pPr, f"{{{ns_w}}}jc")
                            jc.set(f"{{{ns_w}}}val", "both")
                            ind = ET.SubElement(pPr, f"{{{ns_w}}}ind")
                            ind.set(f"{{{ns_w}}}firstLine", "180")
                            r_el = ET.SubElement(p_el, f"{{{ns_w}}}r")
                            rPr = ET.SubElement(r_el, f"{{{ns_w}}}rPr")
                            rFonts = ET.SubElement(rPr, f"{{{ns_w}}}rFonts")
                            rFonts.set(f"{{{ns_w}}}ascii", "Times New Roman")
                            rFonts.set(f"{{{ns_w}}}hAnsi", "Times New Roman")
                            sz = ET.SubElement(rPr, f"{{{ns_w}}}sz")
                            sz.set(f"{{{ns_w}}}val", "16")  # 8 pt
                            t_el = ET.SubElement(r_el, f"{{{ns_w}}}t")
                            t_el.text = p_txt
                data = ET.tostring(root, encoding="utf-8", xml_declaration=True)
            elif item.filename == "word/styles.xml":
                # Strip automatic numPr on Heading1 / Heading2 so explicit IEEE Roman/Letter prefixes never double-number
                s_root = ET.fromstring(data)
                for st_el in s_root.findall(f"{{{ns_w}}}style"):
                    sid = st_el.attrib.get(f"{{{ns_w}}}styleId", "")
                    if sid in ("Heading1", "Heading2"):
                        ppr = st_el.find(f"{{{ns_w}}}pPr")
                        if ppr is not None:
                            for np_el in list(ppr.findall(f"{{{ns_w}}}numPr")):
                                ppr.remove(np_el)
                data = ET.tostring(s_root, encoding="utf-8", xml_declaration=True)
            elif item.filename == "word/header1.xml":
                txt_xml = data.decode("utf-8")
                txt_xml = txt_xml.replace(
                    "&gt; REPLACE THIS LINE WITH YOUR PAPER IDENTIFICATION NUMBER (DOUBLE-CLICK HERE TO EDIT) &lt;",
                    "IEEE JOURNAL OF TRANSLATIONAL ENGINEERING IN HEALTH AND MEDICINE"
                )
                data = txt_xml.encode("utf-8")
            zout.writestr(item, data)

    shutil.move(tmp_path, docx_path)


# ===========================================================================
# PART 1: BUILD THE REVISED IEEE JTEHM MANUSCRIPT DOCX
# ===========================================================================
def build_manuscript():
    shutil.copy2(TEMPLATE_DOCX, OUT_MANUSCRIPT_DOCX)
    doc = Document(OUT_MANUSCRIPT_DOCX)

    # Clear all existing body elements except final sectPr
    body = doc._body._body
    for child in list(body):
        if not child.tag.endswith("sectPr"):
            body.remove(child)

    # Configure first section as 1-column top matter (Title, Authors, Abstract, Index Terms, Clinical & Impact)
    sec0 = doc.sections[0]
    set_section_margins(sec0)
    set_section_columns(sec0, 1)

    # 1. Title (full, unclipped, native JTEHM Title style)
    p_title = doc.add_paragraph(style="Title")
    p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_title.paragraph_format.first_line_indent = Inches(0)
    p_title.paragraph_format.space_before = Pt(4)
    p_title.paragraph_format.space_after = Pt(10)
    add_formatted_runs(
        p_title,
        ["A Stacking Ensemble Framework for Activity Classification of Myopic Choroidal Neovascularization with OCT and OCT Angiography Imaging"],
        default_size=21.0,
    )

    # 2. Authors (fixing "EEE" -> "IEEE", native JTEHM Authors style + invisible unnumbered footnote ref id=2)
    p_auth = doc.add_paragraph(style="Authors")
    p_auth.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_auth.paragraph_format.first_line_indent = Inches(0)
    p_auth.paragraph_format.space_before = Pt(0)
    p_auth.paragraph_format.space_after = Pt(12)
    add_formatted_runs(
        p_auth,
        [
            "Wei-Chung Cheng, ", {"t": "Graduate Student Member, IEEE", "i": True}, ", ",
            "Chuan-Bor Chueh, ", {"t": "Graduate Student Member, IEEE", "i": True}, ", ",
            "Mei-Chi Tsui, Zi-Cen Liu, Cheng-Kuang Lee, Tzyy-Chang Ho, and Hsiang-Chieh Lee, ",
            {"t": "Member, IEEE", "i": True},
        ],
        default_size=11.0,
    )
    # Attach unnumbered customMarkFollows footnoteReference id="2" (no vanish, space mark) so Page-1 bottom footnote renders visibly
    fn_run = parse_xml(
        f'<w:r {nsdecls("w")}><w:footnoteReference w:customMarkFollows="1" w:id="2"/><w:t xml:space="preserve"> </w:t></w:r>'
    )
    p_auth._p.append(fn_run)

    # 3. Structured JTEHM Abstract (<= 250 words excluding subheads; exact JTEHM subheads)
    abs_obj = (
        "Myopic choroidal neovascularization is a sight-threatening complication of pathologic myopia requiring "
        "prompt anti-vascular endothelial growth factor therapy when active. Although fluorescein angiography is "
        "the traditional reference, dye invasiveness limits longitudinal monitoring, whereas manual interpretation "
        "of non-invasive optical coherence tomography and optical coherence tomography angiography remains "
        "time-consuming and subject to inter-observer variability."
    )
    abs_meth = (
        "We developed an interpretable, probability-calibrated multimodal stacking framework integrating horizontal "
        "optical coherence tomography, vertical optical coherence tomography, and outer-retinal optical coherence "
        "tomography angiography. Modality-specific Swin-Tiny transformers were trained across three random seeds "
        "using patient-grouped five-fold cross-validation with symmetric focal loss and post-hoc temperature scaling, "
        "then fused via standardized L2-regularized logistic regression without class-prior distortion."
    )
    abs_res = (
        "Across a controlled paired cohort of 77 training-validation patients (873 examinations) and 11 independent "
        "test patients (119 examinations), five-fold out-of-fold validation achieved an area under the receiver "
        "operating characteristic curve of 0.9583, area under the precision-recall curve of 0.8281, sensitivity of "
        "93.81% (106/113), specificity of 86.97% (661/760), and expected calibration error of 0.0209. On the paired "
        "held-out test set using locked cross-validation thresholds, the framework achieved an area under the "
        "receiver operating characteristic curve of 0.8897, area under the precision-recall curve of 0.7501, "
        "79.42% balanced accuracy (76.19% sensitivity, 82.65% specificity) at the Youden point, and 85.71% "
        "sensitivity (95.89% negative predictive value) at the clinical rule-out threshold, outperforming "
        "convolutional and end-to-end fusion baselines while matching a 303-million-parameter retinal foundation "
        "model at eleven-fold smaller scale."
    )
    abs_conc = (
        "Calibrated multimodal decision-level stacking with ensemble visual explanations offers transparent, "
        "well-calibrated decision support for non-invasive myopic choroidal neovascularization activity triage."
    )
    wc_abs = sum(len(s.split()) for s in [abs_obj, abs_meth, abs_res, abs_conc])
    assert wc_abs <= 250, f"Abstract word count {wc_abs} exceeds 250 words!"
    print(f"Verified JTEHM Structured Abstract word count (excluding subheads): {wc_abs} words (limit <= 250)")

    p_abs = doc.add_paragraph(style="IndexTerms")
    p_abs.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p_abs.paragraph_format.first_line_indent = Inches(0)
    p_abs.paragraph_format.space_before = Pt(2)
    p_abs.paragraph_format.space_after = Pt(5)
    add_formatted_runs(
        p_abs,
        [
            {"t": "Abstract—", "b": True},
            {"t": "Objective: ", "b": True, "i": True}, {"t": abs_obj + " ", "b": False},
            {"t": "Technology or Method: ", "b": True, "i": True}, {"t": abs_meth + " ", "b": False},
            {"t": "Results: ", "b": True, "i": True}, {"t": abs_res + " ", "b": False},
            {"t": "Conclusions: ", "b": True, "i": True}, {"t": abs_conc, "b": False},
        ],
        default_size=9.0,
    )

    # 4. Index Terms (strict alphabetical order per JTEHM rules)
    p_idx = doc.add_paragraph(style="IndexTerms")
    p_idx.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p_idx.paragraph_format.first_line_indent = Inches(0)
    p_idx.paragraph_format.space_before = Pt(0)
    p_idx.paragraph_format.space_after = Pt(5)
    add_formatted_runs(
        p_idx,
        [
            {"t": "Index Terms—", "b": True, "i": True},
            {"t": "Deep learning, myopic choroidal neovascularization (mCNV), optical coherence tomography (OCT), "
                  "optical coherence tomography angiography (OCTA), probability calibration, stacking ensemble, Swin Transformer.",
             "b": True},
        ],
        default_size=9.0,
    )

    # 5. Mandatory JTEHM Clinical and Impact statement
    p_clin = doc.add_paragraph(style="IndexTerms")
    p_clin.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p_clin.paragraph_format.first_line_indent = Inches(0)
    p_clin.paragraph_format.space_before = Pt(0)
    p_clin.paragraph_format.space_after = Pt(8)
    add_formatted_runs(
        p_clin,
        [
            {"t": "Clinical and Impact: ", "b": True, "i": True},
            {"t": "This calibrated multimodal stacking framework integrates routine orthogonal OCT B-scans and "
                  "en face OCTA without dye injection or cross-modality spatial registration, delivering rapid "
                  "(<0.18 s per exam), well-calibrated active-lesion risk probabilities and dual-threshold triage "
                  "with ensemble saliency maps to reduce missed active mCNV retreatments in longitudinal macular care.",
             "b": False},
        ],
        default_size=9.0,
    )

    # Switch to 2-column IEEE main body
    add_twocol_block_resume(doc)

    # =======================================================================
    # I. INTRODUCTION
    # =======================================================================
    doc.add_paragraph("I. INTRODUCTION", style="Heading 1")

    add_body_p(doc, [
        "Myopic choroidal neovascularization (mCNV) is a vision-threatening complication associated with pathologic myopia "
        "and represents a major cause of irreversible visual impairment among working-age populations, particularly in East Asian "
        "countries [1], [2]. It arises from abnormal choroidal neovascular ingrowth beneath the retinal pigment epithelium (RPE) "
        "or neurosensory retina and can rapidly cause progressive macular scarring and permanent central vision loss if not "
        "detected and treated promptly [2], [3]. According to the World Health Organization (WHO), vision impairment and blindness "
        "affect at least 2.2 billion individuals worldwide, with a substantial fraction attributable to treatable retinal disorders [4]. "
        "Global myopia prevalence was estimated at 22.9% (1.4 billion individuals) in 2000 and is projected to reach 49.8% "
        "(nearly 4.8 billion individuals) by 2050 [5], substantially expanding the population at risk of myopic maculopathy and mCNV [5]–[7]."
    ], first_indent=0.0)

    add_body_p(doc, [
        "Clinical management of mCNV hinges on accurately distinguishing active neovascular proliferation from quiescent or "
        "fibrotic scar stages. Active mCNV lesions—characterized by subretinal or intraretinal fluid, poorly demarcated subretinal "
        "hyperreflective exudation, hemorrhage, or ongoing neovascular leakage—require timely intravitreal anti-vascular endothelial "
        "growth factor (anti-VEGF) injection to prevent irreversible photoreceptor damage [8], [9]. Conversely, inactive lesions "
        "are managed via periodic longitudinal surveillance to detect recurrence or reactivation while avoiding unnecessary "
        "intravitreal injections [8]. Missing subtle active disease delays sight-saving retreatment, making high sensitivity "
        "coupled with reliable probability calibration essential in clinical decision support [8], [9]."
    ])

    add_body_p(doc, [
        "Traditionally, fluorescein angiography (FA) has served as the clinical reference standard for assessing mCNV activity "
        "by directly visualizing late-phase dye leakage [10]. However, FA requires intravenous dye administration and carries "
        "risks ranging from nausea and vomiting to rare anaphylactic reactions [11], [12], limiting its practicality for frequent "
        "longitudinal follow-up. Consequently, optical coherence tomography (OCT) and OCT angiography (OCTA) have become essential "
        "non-invasive alternatives in routine macular clinics [10], [13], [14]. Cross-sectional OCT B-scans capture high-resolution "
        "structural biomarkers such as subretinal hyperreflective material (SHRM), subretinal fluid, and ellipsoid-zone disruption [13], "
        "whereas ", {"t": "en face", "i": True}, " OCTA resolves depth-segmented microvascular flow networks via red-blood-cell "
        "motion contrast without exogenous dye [14]. Because neither structural exudation nor microvascular flow morphology is "
        "individually pathognomonic in highly myopic eyes with staphyloma, lacquer cracks, or chorioretinal atrophy, clinicians "
        "must jointly synthesize orthogonal OCT B-scans and outer-retinal OCTA slabs [8], [10], [14], [15], a demanding task "
        "prone to inter-observer variability [15], [16]."
    ])

    add_body_p(doc, [
        "Deep learning has markedly advanced automated retinal image interpretation. Convolutional neural networks (CNNs) have "
        "achieved strong diagnostic accuracy across OCT and OCTA tasks, including multi-ResNet50 ensembles for macular pathology "
        "screening [17], transfer-learning VGG architectures for retinal disease classification [18], and OCTA-based microvascular "
        "classification in diabetic retinopathy [19]. More recently, Vision Transformers have been adopted to model long-range "
        "spatial dependencies in retinal OCT [20], [21], including hierarchical Swin Transformer architectures with shifted-window "
        "self-attention [22] and large self-supervised ophthalmic foundation models such as RETFound [50]. Nevertheless, automated "
        "mCNV activity assessment remains challenging [23] for three reasons. First, single-modality classifiers miss lesions whose "
        "exudative cues appear primarily along an orthogonal B-scan axis or within microvascular tangles [10], [23]. Second, naive "
        "end-to-end joint multimodal networks overfit small paired clinical cohorts when constituent modalities converge at "
        "substantially different rates. Third, conventional imbalance-reweighting schemes (such as minority oversampling or "
        "class-balanced loss weighting) distort predicted posterior probabilities, degrading clinical threshold transferability "
        "and generalization performance [24], [51]."
    ])

    add_body_p(doc, [
        "To address these challenges, we propose an interpretable, probability-calibrated Swin Transformer stacking ensemble "
        "framework that integrates horizontal OCT (", *OCTh(), "), vertical OCT (", *OCTv(), "), and outer-retinal ",
        {"t": "en face", "i": True}, " OCTA at the decision level without requiring cross-modality spatial registration. "
        "The main contributions of this study are summarized as follows:"
    ])
    for contrib_item in [
        "1) We formulate a leakage-free, multi-seed (3 seeds × 5 patient-grouped folds) Swin-Tiny stacking pipeline combining symmetric focal optimization, per-fold post-hoc temperature scaling, and standardized L2 logistic meta-learning to preserve posterior probability calibration while fusing orthogonal structural OCT and microvascular OCTA cues.",
        "2) We establish a strictly controlled paired multimodal evaluation across 77 cross-validation patients (873 paired exams) and 11 independent held-out test patients (119 paired exams) using patient-cluster bootstrap inference (5,000 resamples), matched-specificity comparisons, and decision curve analysis across dual clinical operating points.",
        "3) We systematically benchmark calibrated decision-level Swin-Tiny stacking against 13 meta-learner fusion variants, conventional CNNs (VGG16 [25], EfficientNet-B0 [26]), the 303-million-parameter RETFound-OCT foundation model [50], and an end-to-end three-branch cross-attention Swin fusion network.",
        "4) We introduce a 15-checkpoint ensemble dual-class Score-CAM visualization protocol [27] with background-normalized masking to elucidate both anatomical attention and cross-modality error rescue/suppression mechanisms.",
    ]:
        add_body_p(doc, [contrib_item], first_indent=0.12)

    # =======================================================================
    # II. MATERIALS AND METHODS
    # =======================================================================
    doc.add_paragraph("II. MATERIALS AND METHODS", style="Heading 1")

    doc.add_paragraph("A. Study Population, Clinical Reference Standard, and Ethical Approval", style="Heading 2")
    add_body_p(doc, [
        "All clinical and imaging data were retrospectively collected at the Department of Ophthalmology, National Taiwan "
        "University Hospital (NTUH), using a spectral-domain Optovue RTVue XR Avanti system (Optovue Inc., Fremont, CA, USA; "
        "70,000 A-scans/s) under a standardized macular acquisition protocol. Each examination provided two lesion-centered "
        "orthogonal structural B-scans—horizontal (", *OCTh(), ") and vertical (", *OCTv(), ")—together with volumetric ",
        {"t": "en face", "i": True}, " OCTA projections segmented automatically into four anatomical slabs: inner limiting "
        "membrane to inner plexiform layer (ILM–IPL), inner plexiform layer to outer plexiform layer (IPL–OPL), outer plexiform "
        "layer to Bruch's membrane (OPL–BRM), and 0–30 μm beneath Bruch's membrane (BRM–BRM+30 μm)."
    ], first_indent=0.0)

    add_body_p(doc, [
        "Patients with pathologic myopia and confirmed mCNV were identified from the institutional database based on National "
        "Health Insurance documentation for intravitreal anti-VEGF therapy, with longitudinal visits retrieved between 2023 and 2024. "
        "Each patient visit was independently reviewed and labeled as active or inactive mCNV by a senior fellowship-trained "
        "macular specialist integrating multimodal clinical findings in accordance with established diagnostic guidelines [8]–[10]. "
        "Specifically, an examination was labeled ", {"t": "active", "i": True}, " when structural OCT demonstrated intraretinal "
        "or subretinal fluid, dome-shaped SHRM with ill-defined or fuzzy hyperreflective borders, associated ellipsoid-zone/RPE "
        "disruption, or fresh subretinal hemorrhage, corroborated by active branching neovascular tufts/anastomotic loops on OCTA "
        "and clinical retreatment records (including contemporaneous FA leakage when clinically performed). Visits exhibiting "
        "well-demarcated, consolidated fibrotic SHRM without exudative fluid or new hemorrhage—and requiring observation rather "
        "than anti-VEGF injection—were labeled ", {"t": "inactive", "i": True}, ". All records were fully anonymized prior to "
        "analysis under approval of the NTUH Institutional Review Board (IRB No. 202304126RINC, approved July 11, 2023), with "
        "informed consent waived due to the retrospective de-identified study design."
    ])

    doc.add_paragraph("B. Image Preprocessing, Lesion-Centered Cropping, and Controlled Paired Cohort", style="Heading 2")
    add_body_p(doc, [
        "MATLAB R2025a (MathWorks, Natick, MA, USA) was used to extract individual scan panels from standardized clinical "
        "examination reports (Fig. 1), including the orthogonal ", *OCTh(), " and ", *OCTv(), " structural B-scans (Fig. 1(a)) "
        "and the four ", {"t": "en face", "i": True}, " OCTA slabs (Fig. 1(b)). Because mCNV complexes reside primarily in the "
        "avascular outer retina above Bruch's membrane and are most distinctly resolved in the OPL–BRM projection with minimal "
        "superficial projection or choriocapillaris masking artifacts [10], [28], [29], the third OCTA slab (OPL–BRM) was selected "
        "for all analyses (hereafter denoted simply as OCTA)."
    ], first_indent=0.0)

    add_inline_figure(
        doc,
        os.path.join(ORIG_DIAG_DIR, "Fig1_Clinical_Report_Extraction.png"),
        width_in=3.15,
        caption_segments=[
            {"t": "Fig. 1.  ", "b": True},
            "Example OCT and OCTA panels extracted from a standardized Optovue clinical report. (a) Orthogonal cross-sectional "
            "B-scans for ", *OCTh(), " (top) and ", *OCTv(), " (bottom). (b) ", {"t": "En face", "i": True},
            " OCTA projections across four slabs (ILM–IPL, IPL–OPL, OPL–BRM, and BRM–BRM+30 μm). Panels outlined in red are "
            "isolated for preprocessing."
        ],
    )

    add_body_p(doc, [
        "During quality control, scans with severe media-opacity shadow artifacts obscuring outer-retinal layers on OCT or "
        "pronounced blink/motion decorrelation lines compromising vascular continuity on OCTA were excluded. To eliminate "
        "non-diagnostic peripheral background and standardize spatial framing across eyes with posterior staphyloma, a "
        "lesion-centered square region-of-interest (ROI) cropping procedure was applied to ", *OCTh(), " and ", *OCTv(),
        " B-scans prior to resizing. Specifically, the cropped window was centered laterally and axially on the subfoveal/juxtafoveal "
        "hyperreflective mCNV complex while stripping report borders and scale overlays, blinded to downstream model training. "
        "All cropped ", *OCTh(), ", ", *OCTv(), ", and ", {"t": "en face", "i": True}, " OPL–BRM OCTA images were subsequently "
        "resized via bicubic interpolation to 224 × 224 pixels and normalized using ImageNet channel statistics."
    ])

    add_body_p(doc, [
        "Crucially, whereas clinical acquisition yields unpaired structural B-scans when OCTA fails quality control, evaluating "
        "single-modality classifiers and multimodal ensembles on unequal sample sets introduces cohort-selection confounding. "
        "To ensure a strictly controlled comparison across every single-modality base model, pairwise combination, and full "
        "multimodal fusion model, all training, cross-validation, and testing in this study were restricted to complete paired "
        "examinations containing concurrent ", *OCTh(), ", ", *OCTv(), ", and OCTA scans (Table I). Strict patient-level "
        "partitioning [30] assigned 77 unique patients (873 paired exams: 113 active [12.9%], 760 inactive [87.1%]) to the "
        "5-fold patient-grouped development cohort and 11 completely independent patients (119 paired exams: 21 active [17.6%], "
        "98 inactive [82.4%]) to the held-out test cohort, with zero patient overlap. Because mCNV patients undergo longitudinal "
        "follow-up, repeated visits per patient spanned a median of 9.0 exams (interquartile range [IQR] 4.0–15.0; range 1–63; "
        "45/77 patients transitioning between active and inactive states) in development and 10.0 exams (IQR 4.0–15.5; range 1–29; "
        "8/11 mixed-activity patients) in held-out testing (Table I and Fig. 2)."
    ])

    # Full-width block for Table I + Fig. 2
    add_fullwidth_block_start(doc)
    add_ieee_table(
        doc, "I",
        "Controlled Paired Multimodal Cohort and Patient-Level Longitudinal Examination Distribution",
        ["Cohort Split", "Patients", "Paired Exams", "Active (%)", "Inactive (%)",
         "Exams/Pt (Mean ± SD)", "Exams/Pt (Median [IQR])", "Range", "Pts ≥1 Active", "Mixed Longit. Pts"],
        [
            ["Training & Validation (5-Fold Patient-Grouped CV)", "77", "873", "113 (12.9%)", "760 (87.1%)",
             "11.34 ± 10.55", "9.0 [4.0, 15.0]", "1–63", "50/77 (64.9%)", "45/77 (58.4%)"],
            ["Independent Held-Out Test Set", "11", "119", "21 (17.6%)", "98 (82.4%)",
             "10.82 ± 9.14", "10.0 [4.0, 15.5]", "1–29", "10/11 (90.9%)", "8/11 (72.7%)"],
        ],
        [1.85, 0.52, 0.58, 0.68, 0.72, 0.82, 0.82, 0.42, 0.40, 0.40],
        footnote_text="Every examination in both splits contains a complete paired triplet of horizontal OCT (OCTh), vertical OCT (OCTv), and OPL–BRM en face OCTA scans. Zero patient overlap exists between splits or across the five cross-validation folds."
    )
    add_inline_figure(
        doc,
        os.path.join(COMP_FIG_DIR, "Fig13_Patient_Distribution.png"),
        width_in=6.40,
        caption_segments=[
            {"t": "Fig. 2.  ", "b": True},
            "Patient-level longitudinal examination distribution across the controlled paired cohort. (a) Histogram of paired "
            "examinations per patient in the 77-patient development cohort (dashed blue median = 9.0) and 11-patient held-out "
            "test cohort (dashed red median = 10.0). (b) Per-patient active and inactive examination counts in the test cohort "
            "(total exams and active count in parentheses)."
        ],
    )
    add_twocol_block_resume(doc)

    # -----------------------------------------------------------------------
    # II-C. Calibration-Preserving Imbalance & Optimization Strategy
    # -----------------------------------------------------------------------
    doc.add_paragraph("C. Calibration-Preserving Class Imbalance and Optimization Strategy", style="Heading 2")
    add_body_p(doc, [
        "Active mCNV visits account for 12.9% of development examinations, creating marked class imbalance. Preliminary "
        "investigations revealed that combining mini-batch minority oversampling (weighted random sampling [32]) with "
        "inverse-frequency focal class weights ", {"t": "α", "i": True}, {"t": "t", "sub": True}, " [34] double-counted the "
        "minority prior, inflating predicted probabilities and degrading probability calibration. In our finalized training "
        "protocol, we decouple hard-example gradient focusing from class-prior distortion by retaining natural empirical "
        "mini-batch sampling (no weighted sampler) paired with ", {"t": "symmetric", "i": True}, " Focal Binary Cross-Entropy "
        "(Focal BCE) loss [33] and post-hoc temperature scaling [51]."
    ], first_indent=0.0)

    add_body_p(doc, [
        "At the data level, stochastic augmentations were applied exclusively during training [31], comprising random horizontal "
        "flipping, small-angle rotation (±5°), scale-preserving random resized cropping (area scale 0.85–1.00), and mild Gaussian "
        "blurring (", {"t": "σ", "i": True}, " = 0.1–1.0) to regularize high-frequency speckle noise across both OCT and OCTA "
        "modalities. At the objective level, symmetric Focal BCE loss (", {"t": "L", "i": True}, {"t": "Focal", "sub": True},
        ") down-weights easy negatives via the modulating factor (1 − ", {"t": "p", "i": True}, {"t": "t,i", "sub": True}, ")",
        {"t": "γ", "sup": True}, " while maintaining balanced class multipliers (", {"t": "α", "i": True}, " = 0.5 for both "
        "active and inactive classes):"
    ])

    add_equation_p(
        doc,
        [
            "+ ", {"t": "p", "i": True}, {"t": "i", "sub": True}, {"t": "γ", "sup": True},
            " (1 − ", {"t": "y", "i": True}, {"t": "i", "sub": True}, ") log(1 − ",
            {"t": "p", "i": True}, {"t": "i", "sub": True}, " + ε) ],"
        ],
        "1",
        line1_segments=[
            {"t": "L", "i": True}, {"t": "Focal", "sub": True}, " = −(1/", {"t": "N", "i": True}, ") Σ",
            {"t": "i=1..N", "sub": True}, " α [ (1 − ", {"t": "p", "i": True}, {"t": "i", "sub": True}, ")",
            {"t": "γ", "sup": True}, " ", {"t": "y", "i": True}, {"t": "i", "sub": True}, " log(",
            {"t": "p", "i": True}, {"t": "i", "sub": True}, " + ε)"
        ],
    )

    add_body_p(doc, [
        "where ", {"t": "N", "i": True}, " is the mini-batch size (16), ", {"t": "y", "i": True}, {"t": "i", "sub": True},
        " ∈ {0, 1} is the reference activity label, ", {"t": "p", "i": True}, {"t": "i", "sub": True}, " = σ(",
        {"t": "u", "i": True}, {"t": "i", "sub": True}, ") is the sigmoid probability from raw logit ",
        {"t": "u", "i": True}, {"t": "i", "sub": True}, ", ", {"t": "γ", "i": True}, " = 2.0 is the focusing parameter, "
        "α = 0.5, and ε = 10", {"t": "−7", "sup": True}, " ensures numerical stability. All models were optimized using AdamW "
        "(weight decay 0.05, stochastic dropout rate 0.2) with full layer-wise learning-rate decay (LLRD: backbone base "
        "multiplier 0.1× relative to the classification head, stage-wise decay factor 0.85) for up to 100 epochs (Table II). "
        "Modality-specific head learning rates were set via cross-validated tuning to 1.2 × 10", {"t": "−3", "sup": True},
        " for ", *OCTh(), ", 8.0 × 10", {"t": "−4", "sup": True}, " for ", *OCTv(), ", and 5.0 × 10", {"t": "−4", "sup": True},
        " with a 5-epoch linear warmup for OCTA to stabilize early attention updates on sparse microvascular patterns. "
        "Checkpoint selection and early stopping [37] were governed by unscaled validation standard BCE loss (with validation "
        "AUROC [38] resolving ties within 1 × 10", {"t": "−4", "sup": True}, "). After selecting the best checkpoint for fold ",
        {"t": "k", "i": True}, ", a scalar post-hoc temperature ", {"t": "T", "i": True}, {"t": "k", "sub": True},
        {"t": "*", "sup": True}, " > 0 was fitted by minimizing standard BCE on that fold's validation logits, yielding "
        "calibrated logits ", {"t": "z", "i": True}, " = ", {"t": "u", "i": True}, " / ", {"t": "T", "i": True},
        {"t": "k", "sub": True}, {"t": "*", "sup": True}, " [51]."
    ], first_indent=0.0)

    add_fullwidth_block_start(doc)
    add_ieee_table(
        doc, "II",
        "Unified Stage 3 Base-Model Training, Regularization, and Post-Hoc Calibration Hyperparameters",
        ["Modality", "Backbone", "Objective Function", "Batch / Sampler", "Head LR", "LLRD Schedule",
         "Warmup", "WD / Drop", "Augmentation", "Calibration & Ensemble"],
        [
            ["OCTh", "Swin-Tiny (224×224)", "Sym. Focal BCE (γ=2.0, α=0.5)", "16 / Natural (NoWS)", "1.2×10⁻³",
             "Backbone ×0.1, decay 0.85", "0 ep", "0.05 / 0.2", "HFlip, Rot(±5°), Crop(≥0.85), Blur",
             "Per-fold T*; 3 seeds × 5 folds (15 ckpts)"],
            ["OCTv", "Swin-Tiny (224×224)", "Sym. Focal BCE (γ=2.0, α=0.5)", "16 / Natural (NoWS)", "8.0×10⁻⁴",
             "Backbone ×0.1, decay 0.85", "0 ep", "0.05 / 0.2", "HFlip, Rot(±5°), Crop(≥0.85), Blur",
             "Per-fold T*; 3 seeds × 5 folds (15 ckpts)"],
            ["OCTA", "Swin-Tiny (224×224)", "Sym. Focal BCE (γ=2.0, α=0.5)", "16 / Natural (NoWS)", "5.0×10⁻⁴",
             "Backbone ×0.1, decay 0.85", "5 ep", "0.05 / 0.2", "HFlip, Rot(±5°), Crop(≥0.85), Blur",
             "Per-fold T*; 3 seeds × 5 folds (15 ckpts)"],
        ],
        [0.52, 0.82, 1.05, 0.78, 0.56, 0.88, 0.44, 0.54, 0.86, 0.76],
        footnote_text="Seeds {42, 100, 2026} were trained across identical patient-grouped 5-fold splits (45 Swin-Tiny checkpoints total). All comparison backbones (VGG16, EfficientNet-B0, RETFound-OCT, and E2E Swin CrossAttn) were trained on the identical 5-fold paired splits using matched LLRD, symmetric Focal BCE, and per-fold temperature scaling."
    )
    add_twocol_block_resume(doc)

    # -----------------------------------------------------------------------
    # II-D. Multi-Seed Stacking Framework and Baseline Architectures
    # -----------------------------------------------------------------------
    doc.add_paragraph("D. Multi-Seed Stacking Ensemble Framework and Baseline Architectures", style="Heading 2")
    add_body_p(doc, [
        "Base-model training and out-of-fold (OOF) meta-feature generation followed a strict patient-grouped 5-fold "
        "cross-validation protocol [30], [35], [36] (Fig. 3), ensuring all visits from any patient resided within a single fold. "
        "Our two-stage multimodal stacking architecture (Fig. 4) trains independent modality-specific Swin-Tiny [22] base "
        "networks (Fig. 5) equipped with alternating window and shifted-window multi-head self-attention (W-MSA / SW-MSA, "
        "Fig. 6) to capture both localized subretinal exudation and broader macular structural context."
    ], first_indent=0.0)

    add_inline_figure(
        doc,
        os.path.join(ORIG_DIAG_DIR, "Fig2_Patient_5Fold_Partitioning.png"),
        width_in=3.15,
        caption_segments=[
            {"t": "Fig. 3.  ", "b": True},
            "Patient-grouped 5-fold cross-validation and held-out test partitioning strategy. All longitudinal visits from a "
            "given patient are confined to a single fold or exclusively to the independent test set."
        ],
    )

    add_inline_figure(
        doc,
        os.path.join(ORIG_DIAG_DIR, "Fig3_Stacking_Framework_Overview.png"),
        width_in=3.10,
        caption_segments=[
            {"t": "Fig. 4.  ", "b": True},
            "Overview of the two-stage multimodal stacking framework. Independent ", *OCTh(), ", ", *OCTv(), ", and OCTA "
            "Swin-Tiny ensembles produce temperature-calibrated logits fused by a standardized L2 logistic meta-learner."
        ],
    )

    add_fullwidth_block_start(doc)
    add_inline_figure(
        doc,
        os.path.join(ORIG_DIAG_DIR, "Fig4_Swin_Architecture.png"),
        width_in=6.55,
        caption_segments=[
            {"t": "Fig. 5.  ", "b": True},
            "Hierarchical four-stage architecture of the Swin-Tiny backbone [22], illustrating patch partitioning, progressive "
            "patch-merging downsampling, and consecutive W-MSA and SW-MSA Transformer blocks."
        ],
    )
    add_twocol_block_resume(doc)

    add_inline_figure(
        doc,
        os.path.join(ORIG_DIAG_DIR, "Fig5_SW_MSA_Window.png"),
        width_in=3.05,
        caption_segments=[
            {"t": "Fig. 6.  ", "b": True},
            "Shifted-window multi-head self-attention (SW-MSA) cyclic window partitioning across consecutive layers ",
            {"t": "l", "i": True}, " and ", {"t": "l", "i": True}, " + 1."
        ],
    )

    add_body_p(doc, [
        "To stabilize predictions against stochastic initialization variance on a limited patient cohort, each modality ",
        {"t": "j", "i": True}, " ∈ {1, 2, 3} (", *OCTh(), ", ", *OCTv(), ", OCTA) was trained across three independent random "
        "seeds ", {"t": "s", "i": True}, " ∈ {42, 100, 2026} (15 checkpoints per modality, 45 total). For examination ",
        {"t": "i", "i": True}, " residing in validation fold ", {"t": "k", "i": True}, "(", {"t": "i", "i": True}, "), its "
        "leakage-free OOF calibrated logit ", {"t": "z", "i": True}, {"t": "i", "sub": True}, {"t": "(j)", "sup": True},
        " was obtained by averaging the temperature-scaled validation logits across the three seeds of fold ",
        {"t": "k", "i": True}, "(", {"t": "i", "i": True}, "). During held-out testing, ", {"t": "z", "i": True},
        {"t": "i", "sub": True}, {"t": "(j)", "sup": True}, " was computed by averaging temperature-scaled logits across all "
        "15 trained checkpoints of modality ", {"t": "j", "i": True}, " (replacing single-fold test inference to eliminate "
        "fold-selection variance). Prior to meta-level fusion, modality logits were Z-score standardized [39]:"
    ])

    add_equation_p(
        doc,
        [
            {"t": "z̃", "i": True}, {"t": "i", "sub": True}, {"t": "(j)", "sup": True}, " = ( ",
            {"t": "z", "i": True}, {"t": "i", "sub": True}, {"t": "(j)", "sup": True}, " − μ",
            {"t": "j", "sub": True}, " ) / σ", {"t": "j", "sub": True}, ","
        ],
        "2",
    )
    add_equation_p(
        doc,
        [
            {"t": "z̃", "i": True}, {"t": "i", "sub": True}, " = [ ",
            {"t": "z̃", "i": True}, {"t": "i", "sub": True}, {"t": "OCTh", "sup": True}, ", ",
            {"t": "z̃", "i": True}, {"t": "i", "sub": True}, {"t": "OCTv", "sup": True}, ", ",
            {"t": "z̃", "i": True}, {"t": "i", "sub": True}, {"t": "OCTA", "sup": True}, " ],"
        ],
        "3",
    )

    add_body_p(doc, [
        "where μ", {"t": "j", "sub": True}, " and σ", {"t": "j", "sub": True}, " were estimated exclusively on the meta-training "
        "folds and applied unchanged to validation/test logits. An unweighted L2-regularized logistic regression meta-learner "
        "[39], [40] computes the fused logit ", {"t": "s", "i": True}, {"t": "i", "sub": True}, " and posterior active-mCNV "
        "probability ", {"t": "p", "i": True}, {"t": "i", "sub": True}, ":"
    ], first_indent=0.0)

    add_equation_p(
        doc,
        [
            {"t": "s", "i": True}, {"t": "i", "sub": True}, " = Σ", {"t": "j=1..3", "sub": True}, " ",
            {"t": "w", "i": True}, {"t": "(j)", "sup": True}, " ", {"t": "z̃", "i": True}, {"t": "i", "sub": True},
            {"t": "(j)", "sup": True}, " + ", {"t": "b", "i": True}, ","
        ],
        "4",
    )
    add_equation_p(
        doc,
        [
            {"t": "w", "i": True}, " = [ ", {"t": "w", "i": True}, {"t": "OCTh", "sup": True}, ", ",
            {"t": "w", "i": True}, {"t": "OCTv", "sup": True}, ", ", {"t": "w", "i": True}, {"t": "OCTA", "sup": True}, " ],"
        ],
        "5",
    )
    add_equation_p(
        doc,
        [{"t": "p", "i": True}, {"t": "i", "sub": True}, " = 1 / ( 1 + exp(−", {"t": "s", "i": True}, {"t": "i", "sub": True}, ") ),"],
        "6",
    )
    add_equation_p(
        doc,
        [
            "+ (1 − ", {"t": "y", "i": True}, {"t": "i", "sub": True}, ") log(1 − ",
            {"t": "p", "i": True}, {"t": "i", "sub": True}, " + ε) ] + (1 / 2",
            {"t": "C", "i": True}, ") ‖", {"t": "w", "i": True}, "‖", {"t": "2", "sup": True}, ","
        ],
        "7",
        line1_segments=[
            {"t": "L", "i": True}, {"t": "meta", "sub": True}, " = −(1/", {"t": "N", "i": True}, ") Σ",
            {"t": "i=1..N", "sub": True}, " [ ", {"t": "y", "i": True}, {"t": "i", "sub": True}, " log(",
            {"t": "p", "i": True}, {"t": "i", "sub": True}, " + ε)"
        ],
    )

    add_body_p(doc, [
        "optimized via L-BFGS [41], [42]. Nested patient-grouped 5-fold cross-validation selected ", {"t": "C", "i": True},
        " = 0.3 to generate unbiased outer-fold OOF meta-predictions, followed by fitting the locked meta-learner on all 873 "
        "OOF logit triplets for single-shot test evaluation. Because (7) omits inverse-frequency class weights, ",
        {"t": "p", "i": True}, {"t": "i", "sub": True}, " directly estimates the true clinical posterior probability rather "
        "than a prior-shifted score."
    ], first_indent=0.0)

    add_body_p(doc, [
        "To rigorously contextualize both backbone efficiency and fusion strategy on the identical paired 873/119 split, we "
        "implemented: 1) pairwise and three-modality ablations, zero-parameter equal-weight probability averaging, class-balanced "
        "meta-LR, and 13 candidate meta-learners (spanning pairwise logit interactions, soft-OR max-logit pooling, non-negative "
        "convex pooling, bootstrap-bagged LR, patient-weighted LR, spline generalized additive models, noisy-OR, and shallow "
        "gradient-boosted trees); 2) single-seed Swin-Tiny (Seed 42; 27.5M parameters/branch, 82.5M total) alongside VGG16 "
        "(134.3M/branch, 402.8M total) [25], EfficientNet-B0 (4.0M/branch, 12.0M total) [26], and the self-supervised "
        "ophthalmic foundation model RETFound-OCT (ViT-Large/16 pretrained on 736,442 retinal OCT scans; 303.3M/branch, "
        "910.0M total) [50], each coupled to the identical calibrated stacking protocol; and 3) an end-to-end three-branch "
        "joint mid-level fusion network (E2E Swin CrossAttn+Concat, 87.9M parameters) featuring three unshared Swin-Tiny "
        "encoders, learnable modality embeddings, an 8-head cross-modality self-attention transformer block, and a 2,304-dimensional "
        "concatenated multilayer perceptron head trained jointly on paired triplets. All experiments ran on an NVIDIA DGX Spark "
        "workstation (Blackwell GB10 GPU, 20-core Grace ARM CPU, 128 GB unified memory)."
    ])

    # -----------------------------------------------------------------------
    # II-E. Statistical Analysis, Operating Points, and Evaluation Metrics
    # -----------------------------------------------------------------------
    doc.add_paragraph("E. Statistical Analysis, Operating-Point Selection, and Evaluation Metrics", style="Heading 2")
    add_body_p(doc, [
        "Threshold-dependent classification performance was quantified from true positives (TP), false positives (FP), true "
        "negatives (TN), and false negatives (FN) [43] using accuracy, sensitivity (recall), specificity, precision (positive "
        "predictive value, PPV), negative predictive value (NPV = TN / [TN + FN]), F1-score, and balanced accuracy [44], "
        "together with threshold-free AUROC [45] and AUPRC [46]:"
    ], first_indent=0.0)

    add_equation_p(doc, ["Accuracy = (TP + TN) / (TP + FN + FP + TN),"], "8")
    add_equation_p(doc, ["Sensitivity = TP / (TP + FN),"], "9")
    add_equation_p(doc, ["Specificity = TN / (TN + FP),"], "10")
    add_equation_p(doc, ["Precision = TP / (TP + FP),"], "11")
    add_equation_p(doc, ["F1-score = (2 × Sensitivity × Precision) / (Sensitivity + Precision),"], "12")
    add_equation_p(doc, ["Balanced Accuracy = (Sensitivity + Specificity) / 2,"], "13")
    add_equation_p(doc, ["AUROC = ∫₀¹ TPR(FPR) d(FPR),"], "14")
    add_equation_p(doc, ["AUPRC = ∫₀¹ P(R) dR."], "15")

    add_body_p(doc, [
        "Probability calibration was evaluated via standard BCE (log-loss), Brier score, and 10-bin expected calibration error "
        "(ECE) [51]. Rather than applying an arbitrary 0.50 cutoff—which is suboptimal when active prevalence is 12.9%—decision "
        "thresholds were locked strictly on the 77-patient OOF predictions without accessing test labels: 1) a primary ",
        {"t": "OOF Youden's J", "i": True}, " operating point maximizing Sensitivity + Specificity − 1 (", {"t": "τ", "i": True},
        " = 0.0786 for Swin-Tiny Meta-LR); and 2) a companion clinical ", {"t": "rule-out", "i": True}, " operating point "
        "defined as the highest OOF threshold whose patient-cluster bootstrap 95% lower confidence bound achieved Sensitivity "
        "≥ 92% (", {"t": "τ", "i": True}, " = 0.0442). To separate genuine multimodal discrimination gains from threshold shifts, "
        "sensitivity was also compared at matched specificity (85%, 90%, and the meta-learner's test specificity of 82.7%) and "
        "specificity at matched sensitivity (85% and 90%). Net clinical utility across threshold probabilities ",
        {"t": "p", "i": True}, {"t": "t", "sub": True}, " ∈ [0.01, 0.50] was quantified via decision curve analysis (DCA) [52], "
        "Net Benefit = (TP / ", {"t": "N", "i": True}, ") − (FP / ", {"t": "N", "i": True}, ")[", {"t": "p", "i": True},
        {"t": "t", "sub": True}, " / (1 − ", {"t": "p", "i": True}, {"t": "t", "sub": True}, ")]. Because longitudinal visits "
        "from the same patient are correlated, all 95% confidence intervals (CIs) and two-sided paired model-difference ",
        {"t": "p", "i": True}, "-values were computed via non-parametric patient-cluster bootstrap resampling (",
        {"t": "B", "i": True}, " = 5,000 patient-level resamples) [53]."
    ], first_indent=0.0)

    # -----------------------------------------------------------------------
    # II-F. Ensemble Score-CAM Visual Explanation
    # -----------------------------------------------------------------------
    doc.add_paragraph("F. Ensemble Score-CAM Visual Explanation", style="Heading 2")
    add_body_p(doc, [
        "To provide gradient-free spatial interpretability suited to self-attention representations [47]–[49], we extended "
        "Score-CAM [27] across all 15 checkpoints per modality (Fig. 7). For each checkpoint ", {"t": "m", "i": True},
        " ∈ {1, …, 15}, activation maps ", {"t": "A", "i": True}, {"t": "k", "sub": True}, {"t": "(m)", "sup": True},
        " ∈ ℝ", {"t": "7×7", "sup": True}, " (", {"t": "k", "i": True}, " = 1, …, 768) were extracted from the final Swin-Tiny "
        "layer-normalization output, normalized to [0, 1], and upsampled to ", {"t": "M", "i": True}, {"t": "k", "sub": True},
        {"t": "(m)", "sup": True}, " ∈ [0, 1]", {"t": "224×224", "sup": True}, ". To prevent artificial edge responses in dark "
        "vitreous regions when zero-masking standardized tensors, masked inputs were blended against a true-black ImageNet-"
        "normalized baseline ", {"t": "B", "i": True}, "0: ", {"t": "X̃", "i": True}, {"t": "k", "sub": True}, " = ",
        {"t": "X", "i": True}, " ⊙ ", {"t": "M", "i": True}, {"t": "k", "sub": True}, {"t": "(m)", "sup": True}, " + ",
        {"t": "B", "i": True}, "0 ⊙ (1 − ", {"t": "M", "i": True}, {"t": "k", "sub": True}, {"t": "(m)", "sup": True}, "). "
        "Forwarding ", {"t": "X̃", "i": True}, {"t": "k", "sub": True}, " yielded temperature-calibrated logits ",
        {"t": "z", "i": True}, {"t": "k", "sub": True}, {"t": "(m)", "sup": True}, " = ", {"t": "u", "i": True},
        {"t": "k", "sub": True}, {"t": "(m)", "sup": True}, " / ", {"t": "T", "i": True}, {"t": "m", "sub": True},
        {"t": "*", "sup": True}, "; dual-class channel importance weights for active (", {"t": "t", "i": True}, " = 1, score +",
        {"t": "z", "i": True}, {"t": "k", "sub": True}, {"t": "(m)", "sup": True}, ") and inactive (", {"t": "t", "i": True},
        " = 0, score −", {"t": "z", "i": True}, {"t": "k", "sub": True}, {"t": "(m)", "sup": True}, ") predictions were "
        "computed via channel-wise softmax, ", {"t": "β", "i": True}, {"t": "k", "sub": True}, {"t": "t,(m)", "sup": True},
        " = softmax", {"t": "k", "sub": True}, "((2", {"t": "t", "i": True}, " − 1)", {"t": "z", "i": True},
        {"t": "k", "sub": True}, {"t": "(m)", "sup": True}, "), and averaged across the 15 checkpoints:"
    ], first_indent=0.0)

    add_equation_p(
        doc,
        [
            {"t": "M", "i": True}, {"t": "Score-CAM", "sub": True}, {"t": "t", "sup": True},
            " = (1/15) Σ", {"t": "m=1..15", "sub": True}, " ReLU( Σ", {"t": "k=1..768", "sub": True}, " ",
            {"t": "β", "i": True}, {"t": "k", "sub": True}, {"t": "t,(m)", "sup": True}, " ",
            {"t": "A", "i": True}, {"t": "k", "sub": True}, {"t": "(m)", "sup": True}, " )."
        ],
        "16",
    )

    add_fullwidth_block_start(doc)
    add_inline_figure(
        doc,
        os.path.join(ORIG_DIAG_DIR, "Fig6_ScoreCAM_Pipeline.png"),
        width_in=6.45,
        caption_segments=[
            {"t": "Fig. 7.  ", "b": True},
            "Pipeline of the 15-checkpoint ensemble Score-CAM visualization for Swin-Tiny. Phase 1 extracts final normalized "
            "feature maps (", {"t": "A", "i": True}, {"t": "k", "sub": True}, " ∈ ℝ", {"t": "7×7×768", "sup": True},
            ") and upsamples them into spatial masks ", {"t": "M", "i": True}, {"t": "k", "sub": True}, " blended with a "
            "true-black ImageNet baseline. Phase 2 evaluates masked inputs to obtain temperature-calibrated class logits "
            "weighted via channel-wise softmax and averaged across all 15 ensemble checkpoints."
        ],
    )
    add_twocol_block_resume(doc)

    # =======================================================================
    # III. RESULTS
    # =======================================================================
    doc.add_paragraph("III. RESULTS", style="Heading 1")

    doc.add_paragraph("A. Convergence and Controlled Paired Performance of Swin-Tiny Base Models", style="Heading 2")
    add_body_p(doc, [
        "Five-fold patient-grouped training and validation learning curves (mean ± SD across folds) for the locked Swin-Tiny "
        "base models are presented in Fig. 8. All three branches converged smoothly without abrupt validation divergence, "
        "revealing distinct modality-specific optimization dynamics: structural ", *OCTh(), " (Fig. 8(a), (d)) and ", *OCTv(),
        " (Fig. 8(b), (e)) improved steadily through epochs 18–25 before plateauing around ~90% accuracy, whereas ",
        {"t": "en face", "i": True}, " OCTA (Fig. 8(c), (f)) reached minimum validation BCE loss substantially earlier "
        "(epochs 8–12) before exhibiting mild validation loss rise due to background flow-speckle variability, justifying "
        "independent per-modality early stopping. Across the three random seeds {42, 100, 2026}, single-seed OOF AUROC remained "
        "highly reproducible (", *OCTh(), ": 0.9314 ± 0.0038; ", *OCTv(), ": 0.8828 ± 0.0140; OCTA: 0.7851 ± 0.0076), and "
        "3-seed calibrated logit averaging consistently improved OOF AUROC to 0.9498, 0.8947, and 0.8186, respectively (Table III)."
    ], first_indent=0.0)

    add_fullwidth_block_start(doc)
    add_inline_figure(
        doc,
        os.path.join(COMP_FIG_DIR, "Fig7_Learning_Curves.png"),
        width_in=6.40,
        caption_segments=[
            {"t": "Fig. 8.  ", "b": True},
            "Five-fold patient-grouped learning curves (mean ± SD shaded bands) of the Swin-Tiny base models across modalities. "
            "Top row (a)–(c): classification accuracy; bottom row (d)–(f): binary cross-entropy (BCE) loss for (a, d) ",
            *OCTh(), ", (b, e) ", *OCTv(), ", and (c, f) OCTA."
        ],
    )
    add_ieee_table(
        doc, "III",
        "Controlled Paired 77-Patient 5-Fold OOF Cross-Validation Performance (N = 873 Exams: 113 Active, 760 Inactive)",
        ["Model Configuration", "OOF Thr", "Bal. Acc [95% CI]", "Sensitivity [95% CI] (TP/113)",
         "Specificity [95% CI] (TN/760)", "NPV", "F1", "AUROC [95% CI]", "AUPRC [95% CI]", "BCE / ECE"],
        [
            ["OCTh (Swin-Tiny 3-Seed)", "0.1409", "0.8925 [0.849, 0.929]", "0.8850 [0.812, 0.943] (100/113)",
             "0.9000 [0.856, 0.935] (684/760)", "0.9813", "0.6920", "0.9498 [0.912, 0.977]", "0.8051 [0.699, 0.887]", "0.1778 / 0.0306"],
            ["OCTv (Swin-Tiny 3-Seed)", "0.0935", "0.8295 [0.776, 0.875]", "0.8761 [0.784, 0.951] (99/113)",
             "0.7829 [0.706, 0.846] (595/760)", "0.9770", "0.5252", "0.8947 [0.840, 0.936]", "0.6794 [0.545, 0.789]", "0.2378 / 0.0304"],
            ["OCTA (Swin-Tiny 3-Seed)", "0.1345", "0.7611 [0.700, 0.814]", "0.7788 [0.663, 0.874] (88/113)",
             "0.7434 [0.660, 0.815] (565/760)", "0.9576", "0.4444", "0.8186 [0.759, 0.868]", "0.4132 [0.311, 0.518]", "0.3104 / 0.0356"],
            ["Meta-LR (OCTh + OCTv)", "0.1146", "0.9046 [0.864, 0.938]", "0.9027 [0.838, 0.957] (102/113)",
             "0.9066 [0.861, 0.942] (689/760)", "0.9843", "0.7133", "0.9552 [0.920, 0.980]", "0.8204 [0.718, 0.897]", "0.1669 / 0.0228"],
            ["Meta-LR (OCTh + OCTA)", "0.0909", "0.8897 [0.844, 0.926]", "0.8938 [0.821, 0.950] (101/113)",
             "0.8855 [0.834, 0.926] (673/760)", "0.9825", "0.6711", "0.9533 [0.919, 0.978]", "0.8126 [0.712, 0.891]", "0.1733 / 0.0206"],
            ["Meta-LR (OCTv + OCTA)", "0.0809", "0.8433 [0.795, 0.885]", "0.9115 [0.835, 0.975] (103/113)",
             "0.7750 [0.696, 0.841] (589/760)", "0.9833", "0.5323", "0.9173 [0.874, 0.950]", "0.6940 [0.596, 0.779]", "0.2218 / 0.0139"],
            ["Equal-Weight Avg (3-Mod)", "0.1247", "0.9090 [0.869, 0.942]", "0.9469 [0.892, 0.989] (107/113)",
             "0.8711 [0.807, 0.921] (662/760)", "0.9910", "0.6730", "0.9541 [0.921, 0.978]", "0.8159 [0.724, 0.886]", "0.1914 / 0.0522"],
            ["Meta-LR 3-Mod Balanced (Abl.)", "0.3247", "0.9019 [0.857, 0.938]", "0.9381 [0.878, 0.983] (106/113)",
             "0.8658 [0.805, 0.914] (658/760)", "0.9895", "0.6604", "0.9578 [0.928, 0.980]", "0.8139 [0.718, 0.894]", "0.2743 / 0.1297"],
            ["Meta-LR 3-Mod Calib (Primary)", "0.0786", "0.9039 [0.859, 0.940]", "0.9381 [0.878, 0.983] (106/113)",
             "0.8697 [0.809, 0.918] (661/760)", "0.9895", "0.6667", "0.9583 [0.927, 0.981]", "0.8281 [0.734, 0.899]", "0.1652 / 0.0209"],
        ],
        [1.35, 0.44, 0.84, 1.05, 1.05, 0.42, 0.42, 0.82, 0.82, 0.62],
        footnote_text="All models are evaluated on the identical 873 paired OOF exams at their OOF Youden's J thresholds. Bracketed intervals denote B = 5,000 patient-cluster bootstrap 95% CIs.",
        bold_rows=(8,),
    )
    add_twocol_block_resume(doc)

    add_body_p(doc, [
        "On controlled paired evaluation (Tables III and IV), ", *OCTh(), " achieved the highest single-modality discrimination "
        "on both 77-patient OOF cross-validation (AUROC 0.9498 [0.912, 0.977], AUPRC 0.8051 [0.699, 0.887], sensitivity 88.50% "
        "[100/113], specificity 90.00% [684/760]) and the 11-patient held-out test set (AUROC 0.8698 [0.733, 0.965], AUPRC "
        "0.6924, specificity 83.67% [82/98], sensitivity 66.67% [14/21] at its OOF-locked Youden threshold 0.1409; Fig. 9(a)). "
        "Notably, ", *OCTv(), " yielded second-highest OOF discrimination (AUROC 0.8947) and captured the highest single-modality "
        "test AUPRC (0.7089) and test sensitivity (80.95% [17/21], specificity 78.57% [77/98]; Fig. 9(b)), detecting juxtafoveal "
        "exudation displaced superiorly or inferiorly from the horizontal scan plane. Standalone OCTA achieved an OOF AUROC of "
        "0.8186 and test AUROC of 0.7590 (sensitivity 61.90% [13/21], specificity 71.43% [70/98]; Fig. 9(c)), reflecting "
        "persisting tangled vessels in quiescent fibrotic plaques when interpreted without structural exudation cues."
    ])

    add_fullwidth_block_start(doc)
    add_ieee_table(
        doc, "IV",
        "Controlled Paired 11-Patient Held-Out Test Performance Using Strictly OOF-Locked Thresholds (N = 119: 21 Active, 98 Inactive)",
        ["Model & Locked Operating Point", "Acc", "Bal. Acc [95% CI]", "Sensitivity [95% CI] (TP/21)",
         "Specificity [95% CI] (TN/98)", "NPV", "F1", "AUROC [95% CI]", "AUPRC [95% CI]", "BCE / ECE"],
        [
            ["OCTh (OOF Youden = 0.1409)", "0.8067", "0.7517 [0.579, 0.893]", "0.6667 [0.357, 0.939] (14/21)",
             "0.8367 [0.565, 0.970] (82/98)", "0.9213", "0.5490", "0.8698 [0.733, 0.965]", "0.6924 [0.340, 0.932]", "0.3221 / 0.0565"],
            ["OCTv (OOF Youden = 0.0935)", "0.7899", "0.7976 [0.642, 0.930]", "0.8095 [0.556, 1.000] (17/21)",
             "0.7857 [0.443, 0.957] (77/98)", "0.9506", "0.5763", "0.8285 [0.677, 0.971]", "0.7089 [0.464, 0.913]", "0.3129 / 0.0315"],
            ["OCTA (OOF Youden = 0.1345)", "0.6975", "0.6667 [0.556, 0.762]", "0.6190 [0.312, 0.840] (13/21)",
             "0.7143 [0.557, 0.875] (70/98)", "0.8974", "0.4194", "0.7590 [0.610, 0.861]", "0.5464 [0.234, 0.803]", "0.3920 / 0.0440"],
            ["Meta-LR OCTh+OCTv (0.1146)", "0.7983", "0.7279 [0.556, 0.874]", "0.6190 [0.273, 0.917] (13/21)",
             "0.8367 [0.545, 0.986] (82/98)", "0.9111", "0.5200", "0.8897 [0.763, 0.974]", "0.7289 [0.400, 0.942]", "0.3217 / 0.0864"],
            ["Equal-Weight Avg 3-Mod (0.1247)", "0.8067", "0.7704 [0.632, 0.883]", "0.7143 [0.400, 1.000] (15/21)",
             "0.8265 [0.593, 0.951] (81/98)", "0.9310", "0.5660", "0.8960 [0.789, 0.981]", "0.7674 [0.513, 0.956]", "0.2847 / 0.0622"],
            ["Meta-LR Balanced Abl. (0.3247)", "0.8151", "0.7942 [0.653, 0.913]", "0.7619 [0.480, 1.000] (16/21)",
             "0.8265 [0.544, 0.971] (81/98)", "0.9419", "0.5926", "0.8907 [0.778, 0.976]", "0.7563 [0.502, 0.947]", "0.3749 / 0.1314"],
            ["Meta-LR Calib (Youden = 0.0786)", "0.8151", "0.7942 [0.653, 0.913]", "0.7619 [0.480, 1.000] (16/21)",
             "0.8265 [0.544, 0.971] (81/98)", "0.9419", "0.5926", "0.8897 [0.777, 0.974]", "0.7501 [0.498, 0.943]", "0.2934 / 0.0545"],
            ["Meta-LR Calib (Rule-Out = 0.0442)", "0.7395", "0.7857 [0.659, 0.877]", "0.8571 [0.650, 1.000] (18/21)",
             "0.7143 [0.459, 0.853] (70/98)", "0.9589", "0.5373", "0.8897 [0.777, 0.974]", "0.7501 [0.498, 0.943]", "0.2934 / 0.0545"],
        ],
        [1.48, 0.40, 0.82, 1.00, 0.98, 0.40, 0.40, 0.78, 0.78, 0.60],
        footnote_text="Every row is evaluated on the exact same 119 held-out paired exams with thresholds locked exclusively on 77-patient OOF cross-validation.",
        bold_rows=(6, 7),
    )
    add_inline_figure(
        doc,
        os.path.join(COMP_FIG_DIR, "Fig8_Confusion_Matrices_Test.png"),
        width_in=6.55,
        caption_segments=[
            {"t": "Fig. 9.  ", "b": True},
            "Confusion matrices on the identical paired held-out test set (", {"t": "N", "i": True},
            " = 119 exams: 21 active, 98 inactive) at OOF-locked Youden thresholds for (a) ", *OCTh(), ", (b) ", *OCTv(),
            ", (c) OCTA, and (d) the calibrated Swin-Tiny stacking meta-learner."
        ],
    )
    add_twocol_block_resume(doc)

    # -----------------------------------------------------------------------
    # III-B. Modality Ablation, Matched-Specificity, and Meta-Learner Calibration
    # -----------------------------------------------------------------------
    doc.add_paragraph("B. Modality Ablation, Matched-Specificity Analysis, and Meta-Learner Calibration", style="Heading 2")
    add_body_p(doc, [
        "Integrating all three modalities via the calibrated L2 meta-learner (", {"t": "C", "i": True}, " = 0.3) achieved the "
        "strongest overall OOF discrimination and probability calibration across all pairwise and three-modality configurations "
        "(Table III): OOF AUROC reached 0.9583 [0.927, 0.981], AUPRC 0.8281 [0.734, 0.899], BCE 0.1652, Brier score 0.0481, and "
        "ECE 0.0209, correctly identifying 106/113 active exams (sensitivity 93.81% [87.8%, 98.3%]) and 661/760 inactive exams "
        "(specificity 86.97% [80.9%, 91.8%], NPV 98.95%). In paired patient-cluster bootstrap tests (", {"t": "B", "i": True},
        " = 5,000; Table V), three-modality stacking significantly outperformed ", *OCTv(), " (ΔAUROC = +0.0636, ",
        {"t": "p", "i": True}, " < 0.0001; ΔAUPRC = +0.1487, ", {"t": "p", "i": True}, " < 0.0001) and OCTA (ΔAUROC = +0.1397, ",
        {"t": "p", "i": True}, " < 0.0001; ΔAUPRC = +0.4149, ", {"t": "p", "i": True}, " < 0.0001) on OOF validation, showed a "
        "consistent positive trend over ", *OCTh(), " alone (ΔAUROC = +0.0085, ", {"t": "p", "i": True}, " = 0.0596; ΔBCE = "
        "−0.0126, ", {"t": "p", "i": True}, " = 0.0528), and significantly improved test AUROC over OCTA (+0.1307, ",
        {"t": "p", "i": True}, " = 0.0436) while raising test AUPRC to 0.7501 (+0.0577 over ", *OCTh(), " and +0.0212 over ",
        "bi-modal ", *OCTh(), "+", *OCTv(), ")."
    ], first_indent=0.0)

    add_body_p(doc, [
        "To verify that sensitivity gains reflect intrinsic multimodal fusion rather than a shifted threshold, Table V compares "
        "models at matched specificities. At fixed 85% OOF specificity, the three-modality meta-learner improved sensitivity to "
        "94.7% versus 91.2% (", *OCTh(), "), 79.6% (", *OCTv(), "), and 60.2% (OCTA); at 90% OOF specificity, sensitivity "
        "remained 90.3% versus 88.5%, 69.0%, and 47.8%. On the paired held-out test set at matched 82.7% specificity (81/98 TN), "
        "the meta-learner detected 76.2% (16/21) of active mCNV exams versus 66.7% (14/21) for ", *OCTh(), ", 71.4% (15/21) for "
        "bi-modal ", *OCTh(), "+", *OCTv(), ", and 57.1% (12/21) for OCTA, while improving test specificity at 85% sensitivity "
        "to 71.4% (70/98) compared with 48.0% (47/98) for ", *OCTv(), " alone. Furthermore, under the companion OOF-locked "
        "rule-out threshold (", {"t": "τ", "i": True}, " = 0.0442; Table IV), test sensitivity reached 85.71% (18/21) with "
        "95.89% NPV while reducing false positives by 31.7% relative to ", *OCTh(), " at its rule-out point (28 vs. 41 FPs)."
    ])

    add_fullwidth_block_start(doc)
    add_ieee_table(
        doc, "V",
        "Matched-Specificity Sensitivity, Matched-Sensitivity Specificity, and Paired Patient-Cluster Bootstrap Tests (B = 5,000)",
        ["Model", "OOF Sens @Sp85%", "OOF Sens @Sp90%", "OOF Spec @Se90%", "Test Sens @Sp82.7%", "Test Spec @Se85%",
         "OOF ΔAUROC vs. Meta (p)", "OOF ΔBCE vs. Meta (p)", "Test ΔAUROC vs. Meta (p)"],
        [
            ["OCTh (Swin-Tiny)", "91.2%", "88.5%", "88.0%", "66.7% (14/21)", "70.4% (69/98)",
             "+0.0085 (p = 0.0596)", "−0.0126 (p = 0.0528)", "+0.0199 (p = 0.2064)"],
            ["OCTv (Swin-Tiny)", "79.6%", "69.0%", "73.2%", "76.2% (16/21)", "48.0% (47/98)",
             "+0.0636 (p < 0.0001*)", "−0.0725 (p < 0.0001*)", "+0.0612 (p = 0.1704)"],
            ["OCTA (Swin-Tiny)", "60.2%", "47.8%", "51.4%", "57.1% (12/21)", "43.9% (43/98)",
             "+0.1397 (p < 0.0001*)", "−0.1452 (p < 0.0001*)", "+0.1307 (p = 0.0436*)"],
            ["Meta-LR (OCTh + OCTv)", "93.8%", "90.3%", "90.7%", "71.4% (15/21)", "70.4% (69/98)",
             "+0.0031 (p = 0.1620)", "−0.0016 (p = 0.5424)", "+0.0000 (p = 0.9808)"],
            ["Equal-Weight Avg (3-Mod)", "94.7%", "88.5%", "89.2%", "76.2% (16/21)", "76.5% (75/98)",
             "+0.0042 (p = 0.1092)", "−0.0262 (p = 0.0004*)", "−0.0063 (p = 0.5540)"],
            ["Meta-LR Balanced (Abl.)", "93.8%", "89.4%", "89.9%", "76.2% (16/21)", "71.4% (70/98)",
             "+0.0005 (p = 0.7100)", "−0.1091 (p < 0.0001*)", "−0.0010 (p = 0.5496)"],
            ["Meta-LR Calib (Primary)", "94.7%", "90.3%", "90.0%", "76.2% (16/21)", "71.4% (70/98)",
             "Reference", "Reference", "Reference"],
        ],
        [1.26, 0.62, 0.62, 0.62, 0.80, 0.80, 0.92, 0.92, 0.92],
        footnote_text="Positive ΔAUROC and negative ΔBCE favor Meta-LR Calib (C = 0.3); * denotes two-sided patient-cluster bootstrap p < 0.05.",
        bold_rows=(6,),
    )
    add_twocol_block_resume(doc)

    add_body_p(doc, [
        "Across all 13 nested-CV meta-learner candidates (summarized in Table VI), parsimonious linear L2 stacking on "
        "calibrated logits ranked first in OOF AUROC (0.9583) and AUPRC (0.8281), outperforming non-linear spline GAMs "
        "(0.9501), noisy-OR (0.9491), and shallow gradient-boosted trees (0.9380), while avoiding interaction-term variance "
        "on 77 patient clusters. Learned standardized coefficients for Swin-Tiny were ", {"t": "w", "i": True},
        {"t": "OCTh", "sup": True}, " = 1.4470 (outer-CV mean ± SD: 1.444 ± 0.089), ", {"t": "w", "i": True},
        {"t": "OCTv", "sup": True}, " = 0.6339 (0.633 ± 0.086), and ", {"t": "w", "i": True}, {"t": "OCTA", "sup": True},
        " = 0.3278 (0.327 ± 0.084) with intercept ", {"t": "b", "i": True}, " = −3.0854 (Table VI and Fig. 10(a)), confirming "
        "positive complementary contributions from all three modalities anchored by ", *OCTh(), ". Critically, whereas "
        "class-balanced meta-LR inflated predicted risks across the entire unit interval (OOF ECE = 0.1297, Test ECE = 0.1314; "
        "ΔBCE ", {"t": "p", "i": True}, " < 0.0001), unweighted calibrated Meta-LR tracked the identity diagonal closely on "
        "both OOF (ECE = 0.0209) and held-out test sets (ECE = 0.0545; Fig. 10(b)), and significantly improved log-loss over "
        "equal-weight averaging (ΔBCE = −0.0262, ", {"t": "p", "i": True}, " = 0.0004)."
    ], first_indent=0.0)

    add_fullwidth_block_start(doc)
    add_ieee_table(
        doc, "VI",
        "Learned Meta-Learner Fusion Weights Across Backbones and Representative Nested OOF Meta-Learner Architecture Ablation",
        ["Panel A: Stacking Backbone", "C", "w_OCTh", "w_OCTv", "w_OCTA", "Intercept b",
         "Panel B: Meta-Learner Design (Swin-Tiny OOF)", "AUROC", "AUPRC", "BCE / ECE"],
        [
            ["Swin-Tiny (3-Seed Primary)", "0.3", "1.4470", "0.6339", "0.3278", "−3.0854",
             "Linear L2 Calib (Primary)", "0.9583", "0.8281", "0.1652 / 0.0209"],
            ["RETFound-OCT (303M, S42)", "0.3", "1.1838", "1.1462", "0.2484", "−3.2186",
             "Linear + Max-Logit (Soft-OR)", "0.9566", "0.8239", "0.1657 / 0.0201"],
            ["VGG16 (134M, S42)", "0.3", "1.3584", "1.0060", "0.3950", "−3.0093",
             "Patient-Bootstrap Bagged LR (100×)", "0.9564", "0.8255", "0.1656 / 0.0226"],
            ["EfficientNet-B0 (4M, S42)", "1.0", "1.8922", "2.4021", "1.2400", "−4.3293",
             "Non-Negative Convex Pool (w ≥ 0)", "0.9563", "0.8250", "0.1659 / 0.0207"],
            ["Swin-Tiny Balanced (Abl.)", "0.3", "1.6384", "0.7431", "0.4585", "−1.4142",
             "Pairwise Logit Interactions", "0.9554", "0.8063", "0.1644 / 0.0218"],
            ["Swin-Tiny OCTh+OCTv (Abl.)", "1.0", "1.6110", "0.7002", "—", "−3.0958",
             "Spline GAM / Shallow GBT", "0.9501 / 0.9380", "0.7947 / 0.7789", "0.1731 / 0.1805"],
        ],
        [1.28, 0.34, 0.48, 0.48, 0.48, 0.56, 1.70, 0.60, 0.60, 0.68],
        footnote_text="Panel A lists standardized L2 logistic regression coefficients on paired OOF calibrated logits. Panel B summarizes representative models from the 13-architecture nested 5-fold OOF fusion benchmark.",
        bold_rows=(0,),
    )
    add_inline_figure(
        doc,
        os.path.join(COMP_FIG_DIR, "Fig11_MetaWeights_and_Calibration.png"),
        width_in=6.25,
        caption_segments=[
            {"t": "Fig. 10.  ", "b": True},
            "(a) Learned standardized meta-learner weights across ", *OCTh(), ", ", *OCTv(), ", and OCTA for Swin-Tiny, "
            "EfficientNet-B0, VGG16, and RETFound-OCT. (b) Reliability diagram comparing calibrated unweighted Meta-LR versus "
            "class-balanced Meta-LR on OOF and test cohorts (10-bin ECE in parentheses)."
        ],
    )
    add_twocol_block_resume(doc)

    # -----------------------------------------------------------------------
    # III-C. Comparison With CNNs, RETFound-OCT, and End-to-End Mid-Fusion
    # -----------------------------------------------------------------------
    doc.add_paragraph("C. Comparison With CNNs, Ophthalmic Foundation Model, and End-to-End Mid-Level Fusion", style="Heading 2")
    add_body_p(doc, [
        "Table VII and Figs. 11–14 compare our Swin-Tiny stacking framework against CNN baselines (VGG16, EfficientNet-B0), "
        "the ophthalmic foundation model RETFound-OCT (303M ViT-L/16), and end-to-end joint three-branch Swin fusion "
        "(E2E Swin CrossAttn+Concat) trained and evaluated under the identical paired split and calibration protocol. Across "
        "every backbone, decision-level Meta-LR consistently outperformed its constituent single-modality branches on OOF "
        "cross-validation (Fig. 13(a)). Primary 3-seed Swin-Tiny Meta-LR achieved the highest OOF AUROC (0.9583), AUPRC "
        "(0.8281), sensitivity (93.81% [106/113]), and balanced accuracy (90.39%), statistically outperforming VGG16 Meta-LR "
        "(AUROC 0.9368, ΔAUROC = +0.0215, ", {"t": "p", "i": True}, " = 0.0080; ΔAUPRC = +0.0694, ", {"t": "p", "i": True},
        " = 0.0352), EfficientNet-B0 Meta-LR (AUROC 0.9333, ΔAUROC = +0.0250, ", {"t": "p", "i": True}, " = 0.0032; ΔAUPRC = "
        "+0.1027, ", {"t": "p", "i": True}, " = 0.0020), and E2E Swin CrossAttn+Concat (AUROC 0.9332, ΔAUROC = +0.0252, ",
        {"t": "p", "i": True}, " = 0.0100; ΔAUPRC = +0.0802, ", {"t": "p", "i": True}, " = 0.0020; ΔBCE = −0.0471, ",
        {"t": "p", "i": True}, " < 0.0001). Even under strict single-seed parity (Seed 42), calibrated Swin-Tiny stacking "
        "(OOF AUROC 0.9467, BCE 0.1847) significantly improved calibration/log-loss over joint E2E Swin mid-fusion (BCE 0.2123, ",
        {"t": "p", "i": True}, " = 0.0216)."
    ], first_indent=0.0)

    add_inline_figure(
        doc,
        os.path.join(COMP_FIG_DIR, "Fig9_ROC_Curves_Test.png"),
        width_in=3.32,
        caption_segments=[
            {"t": "Fig. 11.  ", "b": True},
            "Receiver operating characteristic (ROC) curves on the paired held-out test set (", {"t": "N", "i": True},
            " = 119) comparing Swin-Tiny, EfficientNet-B0, VGG16, and RETFound-OCT for (a) ", *OCTh(), ", (b) ", *OCTv(),
            ", (c) OCTA, and (d) the stacking meta-learner (with E2E Swin)."
        ],
    )

    add_inline_figure(
        doc,
        os.path.join(COMP_FIG_DIR, "Fig10_PR_Curves_Test.png"),
        width_in=3.32,
        caption_segments=[
            {"t": "Fig. 12.  ", "b": True},
            "Precision–recall (PR) curves on the paired held-out test set (", {"t": "N", "i": True},
            " = 119; dotted line = 0.176 active prevalence) for (a) ", *OCTh(), ", (b) ", *OCTv(), ", (c) OCTA, and "
            "(d) the stacking meta-learner (with E2E Swin)."
        ],
    )

    add_body_p(doc, [
        "Comparison against RETFound-OCT (910.0M total 3-branch parameters, 11× larger than Swin-Tiny's 82.5M; Fig. 13(c)) "
        "revealed an informative domain-specificity trade-off: RETFound-OCT excelled on domain-matched structural ", *OCTv(),
        " B-scans (OOF AUROC 0.9276, Test AUROC 0.8722) thanks to large-scale retinal OCT pretraining, but degraded on ",
        {"t": "en face", "i": True}, " OCTA microvascular slabs (OOF AUROC 0.7645 vs. 0.8186 for Swin-Tiny), which were "
        "absent from RETFound pretraining. Consequently, RETFound-OCT Meta-LR yielded comparable overall discrimination "
        "(OOF AUROC 0.9475, ", {"t": "p", "i": True}, " = 0.4296 vs. 3-seed Swin-Tiny; Test AUROC 0.8878, Test AUPRC 0.7919) "
        "with high specificity (97.96% [96/98]) but lower active-case sensitivity at its OOF Youden point (66.67% [14/21] vs. "
        "76.19% [16/21] for Swin-Tiny; Fig. 14). Conversely, E2E Swin CrossAttn+Concat selected a low OOF threshold (0.0545) "
        "that produced 95.24% (20/21) test sensitivity at the expense of 65.31% (64/98) specificity (34 FPs, F1 0.5333 vs. "
        "0.5926 for Swin-Tiny Meta-LR)."
    ])

    add_fullwidth_block_start(doc)
    add_ieee_table(
        doc, "VII",
        "Controlled Paired Multi-Architecture Benchmark Across Single Modalities, Calibrated Stacking, and Joint Mid-Fusion",
        ["Architecture & Modality", "Params", "OOF AUROC [95% CI]", "OOF AUPRC [95% CI]", "OOF Sens / Spec (TP, TN)",
         "Test AUROC [95% CI]", "Test AUPRC [95% CI]", "Test Sens / Spec (TP/21, TN/98)", "Test F1 / BCE"],
        [
            ["Swin-Tiny (3-Seed) | OCTh", "27.5M", "0.9498 [0.914, 0.977]", "0.8051 [0.695, 0.887]", "88.5% / 90.0% (100, 684)",
             "0.8698 [0.733, 0.965]", "0.6924 [0.340, 0.932]", "66.7% / 83.7% (14/21, 82/98)", "0.549 / 0.322"],
            ["Swin-Tiny (3-Seed) | OCTv", "27.5M", "0.8947 [0.842, 0.935]", "0.6794 [0.544, 0.786]", "87.6% / 78.3% (99, 595)",
             "0.8285 [0.677, 0.971]", "0.7089 [0.464, 0.913]", "81.0% / 78.6% (17/21, 77/98)", "0.576 / 0.313"],
            ["Swin-Tiny (3-Seed) | OCTA", "27.5M", "0.8186 [0.759, 0.869]", "0.4132 [0.314, 0.520]", "77.9% / 74.3% (88, 565)",
             "0.7590 [0.610, 0.861]", "0.5464 [0.234, 0.803]", "61.9% / 71.4% (13/21, 70/98)", "0.419 / 0.392"],
            ["Swin-Tiny (3-Seed) | Meta-LR", "82.5M", "0.9583 [0.928, 0.980]", "0.8281 [0.727, 0.899]", "93.8% / 87.0% (106, 661)",
             "0.8897 [0.777, 0.974]", "0.7501 [0.498, 0.943]", "76.2% / 82.7% (16/21, 81/98)", "0.593 / 0.293"],
            ["Swin-Tiny (Seed 42) | Meta-LR", "82.5M", "0.9467 [0.916, 0.968]", "0.7782 [0.664, 0.860]", "87.6% / 88.8% (99, 675)",
             "0.8848 [0.763, 0.974]", "0.7454 [0.493, 0.946]", "71.4% / 83.7% (15/21, 82/98)", "0.577 / 0.297"],
            ["RETFound-OCT (S42) | OCTh", "303.3M", "0.9213 [0.873, 0.959]", "0.7654 [0.681, 0.845]", "84.1% / 88.4% (95, 672)",
             "0.8596 [0.701, 0.967]", "0.7743 [0.506, 0.947]", "71.4% / 84.7% (15/21, 83/98)", "0.588 / 0.295"],
            ["RETFound-OCT (S42) | OCTv", "303.3M", "0.9276 [0.886, 0.961]", "0.7631 [0.644, 0.854]", "90.3% / 79.6% (102, 605)",
             "0.8722 [0.745, 0.984]", "0.7794 [0.535, 0.954]", "71.4% / 79.6% (15/21, 78/98)", "0.536 / 0.282"],
            ["RETFound-OCT (S42) | OCTA", "303.3M", "0.7645 [0.710, 0.810]", "0.3432 [0.213, 0.465]", "81.4% / 60.1% (92, 457)",
             "0.7886 [0.637, 0.895]", "0.4518 [0.208, 0.725]", "81.0% / 61.2% (17/21, 60/98)", "0.447 / 0.403"],
            ["RETFound-OCT (S42) | Meta-LR", "910.0M", "0.9475 [0.913, 0.973]", "0.8014 [0.705, 0.878]", "79.7% / 94.5% (90, 718)",
             "0.8878 [0.753, 0.986]", "0.7919 [0.542, 0.960]", "66.7% / 98.0% (14/21, 96/98)", "0.757 / 0.275"],
            ["E2E Swin Cross-Attn (S42)", "87.9M", "0.9332 [0.905, 0.957]", "0.7479 [0.638, 0.826]", "91.2% / 83.2% (103, 632)",
             "0.8965 [0.768, 0.976]", "0.7270 [0.453, 0.942]", "95.2% / 65.3% (20/21, 64/98)", "0.533 / 0.309"],
            ["VGG16 (S42) | Meta-LR", "402.8M", "0.9368 [0.902, 0.964]", "0.7588 [0.645, 0.847]", "79.7% / 94.1% (90, 715)",
             "0.8829 [0.747, 0.965]", "0.7173 [0.455, 0.921]", "57.1% / 89.8% (12/21, 88/98)", "0.558 / 0.302"],
            ["EfficientNet-B0 (S42) | Meta-LR", "12.0M", "0.9333 [0.899, 0.959]", "0.7254 [0.602, 0.819]", "91.2% / 82.8% (103, 629)",
             "0.8139 [0.661, 0.944]", "0.6710 [0.373, 0.885]", "71.4% / 83.7% (15/21, 82/98)", "0.577 / 0.411"],
        ],
        [1.38, 0.46, 0.84, 0.84, 0.96, 0.84, 0.84, 1.02, 0.56],
        footnote_text="All architectures were trained on the identical 77-patient 5-fold splits (N = 873) and evaluated once on the 11-patient test set (N = 119) at OOF-locked Youden thresholds. Single-modality VGG16 and EfficientNet-B0 metrics are plotted in Figs. 11–13.",
        bold_rows=(3,),
    )
    add_inline_figure(
        doc,
        os.path.join(COMP_FIG_DIR, "Fig15_Baseline_AUROC_and_Scale.png"),
        width_in=6.75,
        caption_segments=[
            {"t": "Fig. 13.  ", "b": True},
            "Controlled paired baseline benchmark across Swin-Tiny (3-seed and Seed 42), RETFound-OCT (303M), VGG16 (134M), "
            "EfficientNet-B0 (4M), and E2E Swin CrossAttn+Concat (87.9M). (a) 77-patient OOF CV AUROC (error bars = 95% "
            "patient-cluster CIs; dashed gold line = 3-seed Swin-Tiny Meta-LR). (b) 11-patient held-out test AUROC. "
            "(c) OOF AUROC versus total 3-branch parameter count (log scale)."
        ],
    )
    add_inline_figure(
        doc,
        os.path.join(COMP_FIG_DIR, "Fig16_Fusion_Sens_Spec.png"),
        width_in=6.35,
        caption_segments=[
            {"t": "Fig. 14.  ", "b": True},
            "Sensitivity and specificity (percentage and exact fraction) across multimodal fusion architectures at OOF-locked "
            "Youden thresholds on (a) 77-patient OOF CV (113 active, 760 inactive) and (b) 11-patient held-out test set "
            "(21 active, 98 inactive)."
        ],
    )
    add_twocol_block_resume(doc)

    # -----------------------------------------------------------------------
    # III-D. Clinical Utility via Decision Curve Analysis
    # -----------------------------------------------------------------------
    doc.add_paragraph("D. Clinical Utility via Decision Curve Analysis", style="Heading 2")
    add_body_p(doc, [
        "Decision curve analysis (Fig. 15) confirmed positive net clinical benefit for the calibrated Swin-Tiny meta-learner "
        "across the entire clinically relevant threshold range ", {"t": "p", "i": True}, {"t": "t", "sub": True},
        " ∈ [0.02, 0.50] on both 77-patient OOF validation (Fig. 15(a)) and 11-patient held-out testing (Fig. 15(b)). "
        "Relative to Treat-All (universal referral/injection) and Treat-None strategies, as well as standalone OCTA and "
        "individual structural B-scans, multimodal stacking consistently delivered higher or co-dominant net benefit across "
        "both the locked rule-out (", {"t": "τ", "i": True}, " = 0.0442) and Youden (", {"t": "τ", "i": True},
        " = 0.0786) operating regimes, translating probability calibration directly into reduced unnecessary clinical "
        "interventions per detected active mCNV recurrence."
    ], first_indent=0.0)

    add_fullwidth_block_start(doc)
    add_inline_figure(
        doc,
        os.path.join(COMP_FIG_DIR, "Fig14_Decision_Curve_Analysis.png"),
        width_in=6.30,
        caption_segments=[
            {"t": "Fig. 15.  ", "b": True},
            "Decision curve analysis comparing net clinical benefit of the calibrated stacking meta-learner against single "
            "modalities (", *OCTh(), ", ", *OCTv(), ", OCTA), Treat All, and Treat None across threshold probabilities "
            "0.01–0.50 on (a) 77-patient OOF CV and (b) 11-patient held-out test set. Vertical dotted and dash-dotted lines "
            "indicate the OOF-locked rule-out (0.044) and Youden (0.079) thresholds."
        ],
    )
    add_twocol_block_resume(doc)

    # -----------------------------------------------------------------------
    # III-E. Ensemble Score-CAM Interpretability and Complementarity
    # -----------------------------------------------------------------------
    doc.add_paragraph("E. Ensemble Score-CAM Interpretability, Error Analysis, and Cross-Modality Complementarity", style="Heading 2")
    add_body_p(doc, [
        "Fifteen-checkpoint ensemble Score-CAM visualizations across representative paired test cases (TP, FP, FN, and TN from "
        "four distinct patients; Fig. 16) and cross-modality rescue/suppression cases (Fig. 17) elucidated both anatomical "
        "grounding and multimodal failure modes. Numerical verification confirmed exact agreement between recomputed ensemble "
        "probabilities and saved test predictions across all visualized triplets (maximum absolute discrepancy 1.34 × 10",
        {"t": "−7", "sup": True}, "). In concordant TP lesions (Fig. 16, TP; ", {"t": "P", "i": True}, {"t": "meta", "sub": True},
        " = 0.988), active-class saliency localized tightly to dome-shaped subretinal hyperreflective exudation and flanking "
        "subretinal fluid pockets on both ", *OCTh(), " and ", *OCTv(), " while pinpointing the perfused neovascular tuft on "
        "OPL–BRM OCTA. Conversely, in concordant quiescent TN eyes (Fig. 16, TN; ", {"t": "P", "i": True},
        {"t": "meta", "sub": True}, " = 0.009), active-class responses remained minimal while inactive-class maps attended "
        "smoothly across intact outer-retinal bands."
    ], first_indent=0.0)

    add_body_p(doc, [
        "Paired error inspection directly revealed clinically meaningful error mechanisms (Fig. 16, FP and FN). In the "
        "representative FP case (", {"t": "P", "i": True}, {"t": "meta", "sub": True}, " = 0.830), a prominent dome-shaped "
        "fibrotic scar with irregular RPE contour mimicked active SHRM on both ", *OCTh(), " (0.925) and ", *OCTv(),
        " (0.675), overriding the correctly quiescent OCTA branch (0.023, which showed no active microvascular tangle). "
        "In the representative FN case (", {"t": "P", "i": True}, {"t": "meta", "sub": True}, " = 0.039), subtle juxtafoveal "
        "reactivation lay displaced from the horizontal foveal B-scan (", *OCTh(), " = 0.030) and exhibited faint OCTA flow "
        "(0.068), although the orthogonal ", *OCTv(), " branch successfully localized the off-axis lesion (0.253, exceeding its "
        "0.0935 Youden threshold). More broadly, Fig. 17 demonstrates three held-out active cases missed by ", *OCTh(),
        " alone (", {"t": "P", "i": True}, {"t": "OCTh", "sub": True}, " = 0.048–0.076) that were rescued by elevated ",
        *OCTv(), " and/or focal OCTA neovascular activation (Rescue 1 rescued at Youden; Rescues 2–3 rescued at the 0.0442 "
        "rule-out threshold), alongside an inactive eye (FP Supp.) where spurious OCTA projection clutter was suppressed by "
        "quiescent orthogonal structural B-scans (", {"t": "P", "i": True}, {"t": "meta", "sub": True}, " = 0.040)."
    ])

    add_fullwidth_block_start(doc)
    add_inline_figure(
        doc,
        os.path.join(COMP_FIG_DIR, "Fig12b_ScoreCAM_Paired_TP_FP_FN_TN.png"),
        width_in=6.85,
        caption_segments=[
            {"t": "Fig. 16.  ", "b": True},
            "Fifteen-checkpoint ensemble Score-CAM visualizations across four independent paired test patients illustrating "
            "true positive (TP), false positive (FP, prominent fibrotic scar on OCT vs. quiescent OCTA), false negative "
            "(FN, off-axis reactivation detected on ", *OCTv(), " but missed on ", *OCTh(), "), and true negative (TN) "
            "classifications across ", *OCTh(), ", ", *OCTv(), ", and OCTA. Rows depict original inputs and class-specific "
            "saliency maps for inactive (Class 0) and active (Class 1) predictions."
        ],
    )
    add_inline_figure(
        doc,
        os.path.join(COMP_FIG_DIR, "Fig12c_ScoreCAM_Complementarity.png"),
        width_in=6.85,
        caption_segments=[
            {"t": "Fig. 17.  ", "b": True},
            "Ensemble Score-CAM visualizations of cross-modality complementarity on the paired held-out test set: three active "
            "mCNV cases missed by ", *OCTh(), " alone but rescued by orthogonal ", *OCTv(), " and/or focal OCTA neovascular "
            "flow (Rescues 1–3), and one inactive case in which OCTA vascular projection clutter was suppressed by quiescent "
            "structural OCT B-scans (FP Supp.)."
        ],
    )
    add_twocol_block_resume(doc)

    # =======================================================================
    # IV. DISCUSSION
    # =======================================================================
    doc.add_paragraph("IV. DISCUSSION", style="Heading 1")

    doc.add_paragraph("A. Controlled Multimodal Synergy, Calibration, and Clinical Operating-Point Trade-offs", style="Heading 2")
    add_body_p(doc, [
        "Evaluating all single-modality and multimodal classifiers on the identical paired cohort (873 OOF and 119 held-out "
        "examinations) eliminates sample-mismatch bias and clarifies how orthogonal structural OCT and ", {"t": "en face", "i": True},
        " OCTA complement one another. Because myopic eyes frequently exhibit tilted discs, posterior staphyloma, and asymmetric "
        "juxtafoveal neovascular ingrowth, a single horizontal B-scan can miss exudation extending along the vertical meridian "
        "while fibrotic scars can retain non-leaking vascular trunks on OCTA [8], [10], [14]. Integrating ", *OCTh(), ", ",
        *OCTv(), ", and OCTA improved sensitivity at matched 85% OOF specificity from 91.2% (", *OCTh(), ") and 60.2% (OCTA) to "
        "94.7%, and at matched 82.7% test specificity from 66.7% (14/21, ", *OCTh(), ") to 76.2% (16/21; Table V). Moreover, "
        "preserving natural class priors via symmetric Focal BCE, per-fold temperature scaling, and unweighted L2 stacking "
        "reduced OOF calibration error six-fold relative to class-balanced stacking (ECE 0.0209 vs. 0.1297; Fig. 10(b)). "
        "Accurate risk calibration allows clinicians to deploy a single model across two transparent, OOF-locked clinical "
        "regimes: a balanced diagnostic threshold (", {"t": "τ", "i": True}, " = 0.0786; 82.65% test specificity, 94.19% NPV) "
        "for routine follow-up and a high-sensitivity screening rule-out threshold (", {"t": "τ", "i": True}, " = 0.0442; "
        "85.71% test sensitivity, 95.89% NPV) to flag subtle recurrences for specialist review [8], [46]."
    ], first_indent=0.0)

    doc.add_paragraph("B. Decision-Level Stacking Versus End-to-End Mid-Fusion and Ophthalmic Foundation Models", style="Heading 2")
    add_body_p(doc, [
        "Two architectural findings carry practical relevance for multimodal medical imaging under data scarcity. First, "
        "calibrated decision-level Swin-Tiny stacking significantly outperformed end-to-end three-branch cross-attention "
        "mid-fusion on 77-patient cross-validation (AUROC 0.9583 vs. 0.9332, ", {"t": "p", "i": True}, " = 0.0100; BCE 0.1652 "
        "vs. 0.2123, ", {"t": "p", "i": True}, " < 0.0001; Table VII). As shown by our learning curves (Fig. 8), OCTA "
        "overfits after ~8–12 epochs whereas ", *OCTh(), " continues improving past epoch 20; training an 87.9M-parameter "
        "three-branch network jointly forces a compromised shared stopping epoch and allows noisy OCTA gradients to perturb "
        "structural representations, whereas independent per-modality early stopping, temperature calibration, and 4-parameter "
        "L2 logit fusion immunize the ensemble against modality-convergence mismatch. Second, benchmarking against RETFound-OCT "
        "(910.0M 3-branch parameters) [50] showed that domain-specific self-supervised OCT pretraining boosts vertical B-scan "
        "encoding (OOF AUROC 0.9276), yet experiences a domain gap on ", {"t": "en face", "i": True}, " OCTA projections "
        "(0.7645 vs. 0.8186 for Swin-Tiny), allowing hierarchical Swin-Tiny stacking to match or slightly exceed RETFound-OCT "
        "at 11-fold smaller parameter scale while significantly outperforming VGG16 and EfficientNet-B0."
    ], first_indent=0.0)

    doc.add_paragraph("C. Interpretability, Error Modes, and Computational Deployment", style="Heading 2")
    add_body_p(doc, [
        "Aggregating dual-class Score-CAM maps across all 15 checkpoints with true-black normalized baseline masking produced "
        "spatially coherent anatomical explanations across OCT and OCTA (Figs. 16–17) while avoiding single-fold saliency "
        "noise [27], [47]–[49]. Importantly, inspecting paired FP and FN triplets provides actionable bedside context: when "
        "high meta-learner risk is driven solely by hyperreflective structural elevation on ", *OCTh(), "/", *OCTv(), " while "
        "OCTA saliency and probability remain quiescent (as in Fig. 16, FP), clinicians are alerted to differentiate mature "
        "fibrotic scarring from exudative SHRM. Computationally, direct benchmarking on our NVIDIA DGX Spark workstation "
        "measured an inference latency of 3.92 ms per single Swin-Tiny forward pass, corresponding to 11.67 ms per paired "
        "3-modality exam for a single-fold pipeline, 59.08 ms for the 1-seed 5-fold ensemble (15 passes; OOF AUROC 0.9467, "
        "Test AUROC 0.8848), and 177.24 ms (<0.18 s) for the full 45-checkpoint 3-seed ensemble—well within real-time chairside "
        "workflow requirements, with 1-seed ensemble deployment or knowledge distillation offering straightforward acceleration "
        "for edge clinic workstations."
    ], first_indent=0.0)

    doc.add_paragraph("D. Study Limitations and Future Directions", style="Heading 2")
    add_body_p(doc, [
        "Several limitations warrant candid discussion. First, because complete three-modality parity was restricted by strict "
        "OCTA motion-artifact quality control, the independent held-out test cohort comprised 119 paired examinations from 11 "
        "patients (21 active visits). Although strict patient-level isolation prevented data leakage and our 77-patient OOF "
        "benchmark (", {"t": "N", "i": True}, " = 873) provided well-powered statistical comparisons, patient-cluster bootstrap "
        "95% CIs on the 11-patient test set remain wide (e.g., test AUROC [0.777, 0.974]; Table IV), explaining why moderate "
        "test AUROC gains over ", *OCTh(), " (+0.0199) did not reach statistical significance on 11 clusters alone. Second, "
        "all scans were retrospectively acquired at a single tertiary center using a single spectral-domain device (Optovue "
        "RTVue XR Avanti) and relied on lesion-centered OCT cropping and reference activity labels established by a single "
        "senior macular specialist; masked multi-reader grading (quantifying inter-grader Cohen's κ and reader-versus-AI "
        "accuracy) and automated lesion-localization preprocessing were not yet incorporated. Third, while we benchmarked CNNs, "
        "RETFound-OCT, and end-to-end cross-attention fusion, integrating explicit quantitative OCTA vascular biomarkers "
        "(such as vessel density, fractal dimension, and junction complexity [10]) alongside deep logits and incorporating "
        "longitudinal prior-visit deltas represent promising extensions. Prospective multi-center, cross-vendor external "
        "validation with multi-reader clinical benchmarking is currently planned to establish broader generalizability."
    ], first_indent=0.0)

    # =======================================================================
    # V. CONCLUSION
    # =======================================================================
    doc.add_paragraph("V. CONCLUSION", style="Heading 1")
    add_body_p(doc, [
        "We presented an interpretable, probability-calibrated Swin Transformer stacking framework for non-invasive mCNV "
        "activity assessment integrating orthogonal ", *OCTh(), " and ", *OCTv(), " B-scans with outer-retinal ",
        {"t": "en face", "i": True}, " OCTA. By combining multi-seed patient-grouped cross-validation, symmetric focal "
        "optimization, per-fold temperature scaling, and unweighted L2 logistic meta-learning, the framework achieved strong "
        "discrimination and reliable risk calibration across controlled paired evaluations—outperforming CNNs and joint "
        "end-to-end mid-fusion while matching the 303M-parameter RETFound-OCT foundation model at 11-fold smaller parameter "
        "scale. Coupled with <0.18 s chairside inference, dual OOF-locked diagnostic and rule-out operating thresholds, and "
        "15-checkpoint ensemble Score-CAM visualizations that expose cross-modality rescue and scar-related false-positive "
        "mechanisms, this framework offers a practical foundation for AI-assisted longitudinal mCNV triage pending prospective "
        "multi-center validation."
    ], first_indent=0.0)

    # =======================================================================
    # JTEHM MANDATORY BACK-MATTER SECTIONS (Unnumbered Reference Head style)
    # =======================================================================
    doc.add_paragraph("ETHICAL CONSIDERATIONS", style="Reference Head")
    add_body_p(doc, [
        {"t": "1) Human Subject Ethics Review Approval: ", "b": True},
        "This retrospective study was reviewed and approved by the Institutional Review Board of National Taiwan University "
        "Hospital (NTUH IRB No. 202304126RINC, approved on July 11, 2023) and adhered to the tenets of the Declaration of Helsinki. ",
        {"t": "2) Informed Consent: ", "b": True},
        "The requirement for written informed consent was formally waived by the NTUH IRB because the study involved secondary "
        "retrospective analysis of routine clinical records carrying minimal risk. ",
        {"t": "3) Privacy and Confidentiality: ", "b": True},
        "All ophthalmic images and clinical metadata were fully de-identified and anonymized prior to extraction and model "
        "development, with no personally identifiable information retained. ",
        {"t": "4) Compensation Details: ", "b": True},
        "No participant recruitment or financial compensation was applicable to this retrospective chart-review study."
    ], first_indent=0.0)

    doc.add_paragraph("CONFLICTS OF INTEREST", style="Reference Head")
    add_body_p(doc, [
        "Cheng-Kuang Lee is employed by NVIDIA Corporation. The remaining authors declare no commercial or financial "
        "conflicts of interest related to this study."
    ], first_indent=0.0)

    doc.add_paragraph("AUTHOR CONTRIBUTIONS", style="Reference Head")
    add_body_p(doc, [
        "Wei-Chung Cheng and Chuan-Bor Chueh contributed to methodology design, software implementation, model training, "
        "statistical validation, visualization, and manuscript drafting. Mei-Chi Tsui and Tzyy-Chang Ho performed clinical "
        "data curation, diagnostic reference labeling, and ophthalmic interpretation. Zi-Cen Liu assisted in image "
        "preprocessing and quality control. Cheng-Kuang Lee contributed computational architecture optimization and technical "
        "supervision. Hsiang-Chieh Lee, Tzyy-Chang Ho, and Cheng-Kuang Lee jointly supervised the project, acquired funding, "
        "and critically revised the manuscript."
    ], first_indent=0.0)

    doc.add_paragraph("ACKNOWLEDGMENT", style="Reference Head")
    add_body_p(doc, [
        "The authors thank the clinical imaging staff of the Department of Ophthalmology, National Taiwan University Hospital, "
        "for technical assistance with standardized OCT and OCTA archival retrieval."
    ], first_indent=0.0)

    # =======================================================================
    # REFERENCES ([1]-[53], IEEE format)
    # =======================================================================
    doc.add_paragraph("REFERENCES", style="Reference Head")
    refs = [
        "[1] T. Y. Wong et al., “Epidemiology and disease burden of pathologic myopia and myopic choroidal neovascularization: An evidence-based systematic review,” Amer. J. Ophthalmol., vol. 157, no. 1, pp. 9–25.e12, Jan. 2014.",
        "[2] K. Ohno-Matsui, T. Y. Lai, C.-C. Lai, and C. M. G. Cheung, “Updates of pathologic myopia,” Prog. Retin. Eye Res., vol. 52, pp. 156–187, May 2016.",
        "[3] K. Neelam, C. M. G. Cheung, K. Ohno-Matsui, T. Y. Y. Lai, and T. Y. Wong, “Choroidal neovascularization in pathological myopia,” Prog. Retin. Eye Res., vol. 31, no. 5, pp. 495–525, Sep. 2012.",
        "[4] R. Bashshur and C. Ross, “World report on vision,” Int. J. Eye Banking, vol. 8, no. 1, 2020.",
        "[5] B. A. Holden et al., “Global prevalence of myopia and high myopia and temporal trends from 2000 through 2050,” Ophthalmology, vol. 123, no. 5, pp. 1036–1042, May 2016.",
        "[6] A. E. G. Haarman et al., “The complications of myopia: A review and meta-analysis,” Invest. Ophthalmol. Vis. Sci., vol. 61, no. 4, p. 49, Apr. 2020.",
        "[7] K. Ohno-Matsui et al., “IMI pathologic myopia,” Invest. Ophthalmol. Vis. Sci., vol. 62, no. 5, p. 5, Apr. 2021.",
        "[8] K. Ohno-Matsui, Y. Ikuno, T. Y. Y. Lai, and C. M. G. Cheung, “Diagnosis and treatment guideline for myopic choroidal neovascularization due to pathologic myopia,” Prog. Retin. Eye Res., vol. 63, pp. 92–106, Mar. 2018.",
        "[9] T. Y. Wong et al., “Myopic choroidal neovascularisation: Current concepts and update on clinical management,” Brit. J. Ophthalmol., vol. 99, no. 3, pp. 289–296, Mar. 2015.",
        "[10] S. Li et al., “Assessing the activity of myopic choroidal neovascularization: Comparison between optical coherence tomography angiography and dye angiography,” Retina, vol. 40, no. 9, pp. 1757–1764, Sep. 2020.",
        "[11] K. A. Kwiterovich, M. G. Maguire, R. P. Murphy, A. P. Schachat, N. M. Bressler, S. B. Bressler, and S. L. Fine, “Frequency of adverse systemic reactions after fluorescein angiography: Results of a prospective study,” Ophthalmology, vol. 98, no. 7, pp. 1139–1142, Jul. 1991.",
        "[12] I. S. Kornblau and J. F. El-Annan, “Adverse reactions to fluorescein angiography: A comprehensive review of the literature,” Surv. Ophthalmol., vol. 64, no. 5, pp. 679–693, Sep. 2019.",
        "[13] D. Huang et al., “Optical coherence tomography,” Science, vol. 254, no. 5035, pp. 1178–1181, Nov. 1991.",
        "[14] L. Querques et al., “Optical coherence tomography angiography of myopic choroidal neovascularisation,” Brit. J. Ophthalmol., vol. 101, no. 5, pp. 609–615, May 2017.",
        "[15] T. Rabinovitch, N. Barayev, A. Barak, A. Loewenstein, and D. Zur, “Evaluation of accuracy and agreement of optical coherence tomography angiography interpretation of common retinal findings and diagnoses,” Ophthalmologica, vol. 244, no. 2, pp. 141–149, 2021.",
        "[16] J. De Fauw et al., “Clinically applicable deep learning for diagnosis and referral in retinal disease,” Nature Med., vol. 24, no. 9, pp. 1342–1350, Sep. 2018.",
        "[17] F. Li, H. Chen, Z. Liu, X. Zhang, and Z. Wu, “Deep learning-based automated detection of retinal diseases using optical coherence tomography images,” Biomed. Opt. Express, vol. 10, no. 12, pp. 6204–6226, Dec. 2019.",
        "[18] A. Choudhary, S. Ahlawat, S. Urooj, N. Pathak, A. Lay-Ekuakille, and N. Sharma, “A deep learning-based framework for retinal disease classification,” Healthcare, vol. 11, no. 2, p. 212, Jan. 2023.",
        "[19] G. Ryu, K. Lee, D. Park, S. H. Park, and M. Sagong, “A deep learning model for identifying diabetic retinopathy using optical coherence tomography angiography,” Sci. Rep., vol. 11, no. 1, p. 23024, Nov. 2021.",
        "[20] J. He, J. Wang, Z. Han, J. Ma, C. Wang, and M. Qi, “An interpretable transformer network for the retinal disease classification using optical coherence tomography,” Sci. Rep., vol. 13, no. 1, p. 3637, Mar. 2023.",
        "[21] Z. Li, Y. Han, and X. Yang, “Multi-fundus diseases classification using retinal optical coherence tomography images with Swin Transformer V2,” J. Imaging, vol. 9, no. 10, p. 203, Oct. 2023.",
        "[22] Z. Liu et al., “Swin Transformer: Hierarchical vision transformer using shifted windows,” in Proc. IEEE/CVF Int. Conf. Comput. Vis. (ICCV), Oct. 2021, pp. 10012–10022.",
        "[23] S. Ho et al., “Diagnostic accuracy of OCTA and OCT for myopic choroidal neovascularisation: A systematic review and meta-analysis,” Eye, vol. 37, no. 1, pp. 21–29, Jan. 2023.",
        "[24] D. Müller, I. Soto-Rey, and F. Kramer, “An analysis on ensemble learning optimized medical image classification with deep convolutional neural networks,” IEEE Access, vol. 10, pp. 66467–66480, 2022.",
        "[25] K. Simonyan and A. Zisserman, “Very deep convolutional networks for large-scale image recognition,” in Proc. Int. Conf. Learn. Represent. (ICLR), 2015, pp. 1–14.",
        "[26] M. Tan and Q. V. Le, “EfficientNet: Rethinking model scaling for convolutional neural networks,” in Proc. 36th Int. Conf. Mach. Learn. (ICML), vol. 97, 2019, pp. 6105–6114.",
        "[27] H. Wang et al., “Score-CAM: Score-weighted visual explanations for convolutional neural networks,” in Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. Workshops (CVPRW), Jun. 2020, pp. 111–119.",
        "[28] E. Bruyère, A. Miere, V. Cohen, T. Martiano, C. Sikorav, A. Popeanga, O. Semoun, and E. H. Souied, “Neovascularization secondary to high myopia imaged by optical coherence tomography angiography,” Retina, vol. 37, no. 11, pp. 2095–2101, Nov. 2017.",
        "[29] P. Iacono, M. Battaglia Parodi, A. Papayannis, S. La Spina, B. L. Varano, and F. Bandello, “Structural and optical coherence tomography angiography in myopic choroidal neovascularization: Agreement with conventional fluorescein angiography,” Eur. J. Ophthalmol., vol. 31, no. 1, pp. 149–157, Jan. 2021.",
        "[30] I. E. Tampu, A. Eklund, and N. Haj-Hosseini, “Inflation of test accuracy due to data leakage in deep learning-based classification of OCT images,” Sci. Data, vol. 9, no. 1, p. 580, Sep. 2022.",
        "[31] C. Shorten and T. M. Khoshgoftaar, “A survey on image data augmentation for deep learning,” J. Big Data, vol. 6, no. 1, p. 60, Jul. 2019.",
        "[32] M. Buda, A. Maki, and M. A. Mazurowski, “A systematic study of the class imbalance problem in convolutional neural networks,” Neural Netw., vol. 106, pp. 249–259, Oct. 2018.",
        "[33] T.-Y. Lin, P. Goyal, R. Girshick, K. He, and P. Dollár, “Focal loss for dense object detection,” in Proc. IEEE Int. Conf. Comput. Vis. (ICCV), Oct. 2017, pp. 2980–2988.",
        "[34] H. He and E. A. Garcia, “Learning from imbalanced data,” IEEE Trans. Knowl. Data Eng., vol. 21, no. 9, pp. 1263–1284, Sep. 2009.",
        "[35] A. I. Naimi and L. B. Balzer, “Stacked generalization: An introduction to super learning,” Eur. J. Epidemiol., vol. 33, no. 5, pp. 459–464, May 2018.",
        "[36] D. H. Wolpert, “Stacked generalization,” Neural Netw., vol. 5, no. 2, pp. 241–259, 1992.",
        "[37] L. Prechelt, “Automatic early stopping using cross validation: Quantifying the criteria,” Neural Netw., vol. 11, no. 4, pp. 761–767, Jun. 1998.",
        "[38] T. Fawcett, “An introduction to ROC analysis,” Pattern Recognit. Lett., vol. 27, no. 8, pp. 861–874, Jun. 2006.",
        "[39] T. Hastie, R. Tibshirani, and J. Friedman, The Elements of Statistical Learning, 2nd ed. New York, NY, USA: Springer, 2009.",
        "[40] L. Breiman, “Stacked regressions,” Mach. Learn., vol. 24, no. 1, pp. 49–64, Jul. 1996.",
        "[41] J. Nocedal and S. J. Wright, Numerical Optimization, 2nd ed. New York, NY, USA: Springer, 2006.",
        "[42] R.-E. Fan, K.-W. Chang, C.-J. Hsieh, X.-R. Wang, and C.-J. Lin, “LIBLINEAR: A library for large linear classification,” J. Mach. Learn. Res., vol. 9, pp. 1871–1874, Aug. 2008.",
        "[43] D. M. W. Powers, “Evaluation: From precision, recall and F-measure to ROC, informedness, markedness and correlation,” Int. J. Mach. Learn. Technol., vol. 2, no. 1, pp. 37–63, 2011.",
        "[44] K. H. Brodersen, C. S. Ong, K. E. Stephan, and J. M. Buhmann, “The balanced accuracy and its posterior distribution,” in Proc. 20th Int. Conf. Pattern Recognit. (ICPR), Aug. 2010, pp. 3121–3124.",
        "[45] J. A. Hanley and B. J. McNeil, “The meaning and use of the area under a receiver operating characteristic (ROC) curve,” Radiology, vol. 143, no. 1, pp. 29–36, Apr. 1982.",
        "[46] J. Davis and M. Goadrich, “The relationship between precision-recall and ROC curves,” in Proc. 23rd Int. Conf. Mach. Learn. (ICML), 2006, pp. 233–240.",
        "[47] A. Hatamizadeh et al., “UNETR: Transformers for 3D medical image segmentation,” in Proc. IEEE/CVF Winter Conf. Appl. Comput. Vis. (WACV), Jan. 2022, pp. 574–584.",
        "[48] H. Cao et al., “Swin-Unet: Unet-like pure transformer for medical image segmentation,” in Proc. Eur. Conf. Comput. Vis. Workshops (ECCVW), 2023, pp. 205–218.",
        "[49] R. R. Selvaraju, M. Cogswell, A. Das, R. Vedantam, D. Parikh, and D. Batra, “Grad-CAM: Visual explanations from deep networks via gradient-based localization,” Int. J. Comput. Vis., vol. 128, no. 2, pp. 336–359, Feb. 2020.",
        "[50] Y. Zhou et al., “A foundation model for generalizable disease detection from retinal images,” Nature, vol. 622, no. 7981, pp. 156–163, Oct. 2023.",
        "[51] C. Guo, G. Pleiss, Y. Sun, and K. Q. Weinberger, “On calibration of modern neural networks,” in Proc. 34th Int. Conf. Mach. Learn. (ICML), vol. 70, 2017, pp. 1321–1330.",
        "[52] A. J. Vickers and E. B. Elkin, “Decision curve analysis: A novel method for evaluating prediction models,” Med. Decis. Making, vol. 26, no. 6, pp. 565–574, Nov. 2006.",
        "[53] C. A. Field and A. H. Welsh, “Bootstrapping clustered data,” J. Roy. Statist. Soc. Ser. B (Statist. Methodol.), vol. 69, no. 3, pp. 369–390, Jun. 2007.",
    ]
    for rf in refs:
        pr = doc.add_paragraph(style="References")
        pr.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        pr.paragraph_format.left_indent = Inches(0.24)
        pr.paragraph_format.first_line_indent = Inches(-0.24)
        pr.paragraph_format.space_before = Pt(0)
        pr.paragraph_format.space_after = Pt(1.8)
        add_formatted_runs(pr, [rf], default_size=8.0)

    doc.save(OUT_MANUSCRIPT_DOCX)
    patch_footnotes_and_header(OUT_MANUSCRIPT_DOCX)
    print(f"SAVED REVISED JTEHM MANUSCRIPT -> {OUT_MANUSCRIPT_DOCX}")


# ===========================================================================
# PART 2: POINT-BY-POINT RESPONSE TO REVIEWERS & DETAILED EDIT LOG
# ===========================================================================
RESPONSE_MD_TEXT = """# Point-by-Point Response to Associate Editor and Reviewers

**Manuscript Title**: *A Stacking Ensemble Framework for Activity Classification of Myopic Choroidal Neovascularization with OCT and OCT Angiography Imaging*  
**Authors**: Wei-Chung Cheng, Chuan-Bor Chueh, Mei-Chi Tsui, Zi-Cen Liu, Cheng-Kuang Lee, Tzyy-Chang Ho, and Hsiang-Chieh Lee  
**Target Template**: IEEE Journal of Translational Engineering in Health and Medicine (*IEEE JTEHM*)

We sincerely thank the Associate Editor and the three Reviewers for their rigorous and constructive critique of our previous submission. In preparing this revised manuscript for *IEEE JTEHM*, we executed a comprehensive methodological overhaul, retrained and evaluated every model on an **identical controlled paired cohort** (`77` training/validation patients [`873` paired exams] and `11` held-out test patients [`119` paired exams]), added **patient-cluster bootstrap statistical inference (`B = 5,000`)**, **matched-specificity evaluations**, **13 meta-learner fusion ablations**, **all 7 modality subset ablations**, **RETFound-OCT (`303M` foundation model)**, **end-to-end 3-branch cross-attention Swin mid-fusion (`87.9M`)**, **probability calibration & decision curve analysis (DCA)**, and **15-checkpoint ensemble Score-CAM error & complementarity analyses**. Every comment is addressed point-by-point below with exact pointers to the revised manuscript.

---

## Response to Associate Editor

> **AE Comment**: *"The manuscript addresses a clinically relevant problem of mCNV activity assessment using OCT and OCTA images. However, the methodological novelty appears limited, as the proposed framework mainly combines existing Swin Transformer and stacking ensemble techniques without substantial technical innovation. The experimental validation is also insufficient, particularly regarding comparisons with relevant methods and ablation studies to demonstrate the contributions of different imaging modalities and fusion strategies. More importantly, the reported sensitivity improvement is based on different test cohorts, making the comparison unreliable. The independent evaluation is further limited to only 11 patients, without sufficient statistical analysis or clinical validation to support the generalizability of the findings."*

**Author Response**: We appreciate this clear synthesis of the four core weaknesses in our prior draft and have resolved each through substantial new experiments and translational reframing for *IEEE JTEHM*:

1. **Controlled Paired Cohort Across All Models (Eliminating the `256` vs. `119` Cohort Mismatch)**: All single-modality (`OCTh`, `OCTv`, `OCTA`), bi-modal, and tri-modal models are now trained, cross-validated, and tested strictly on the **exact same paired examinations** (`77` patients / `873` paired exams in 5-fold patient-grouped CV; `11` patients / `119` paired exams in held-out testing). Furthermore, **Table V** compares sensitivity at matched specificities (`85%`, `90%` OOF; `82.7%` Test) and specificity at matched sensitivities (`85%`, `90%`) to separate genuine multimodal fusion gains from operating-point shifts (**Section II-B, Table I, Tables III–V, Fig. 9**).
2. **Calibration-Preserving Multi-Seed Stacking & Translational Framing**: Rather than claiming a new backbone block, we re-centered and rigorously validated the translational contribution around **calibration-preserving multimodal decision-level fusion under clinical data scarcity**: decoupling hard-example focusing (**symmetric Focal BCE `γ = 2.0, α = 0.5`** without `WeightedRandomSampler`) from prior distortion, applying **per-fold post-hoc temperature scaling (`T*`)**, averaging across **3 seeds × 5 folds (`15` checkpoints/modality)**, and fusing via **unweighted standardized L2 logistic regression (`C = 0.3`)**. As shown in **Table III, Table VI, and Fig. 10(b)**, this reduces OOF expected calibration error six-fold compared with class-balanced stacking (`ECE = 0.0209` vs. `0.1297`, `ΔBCE p < 0.0001`) and enables dual OOF-locked clinical operating points (diagnostic Youden `τ = 0.0786` and high-sensitivity screening rule-out `τ = 0.0442`) verified by **Decision Curve Analysis (Fig. 15)**.
3. **Comprehensive Modality, Fusion-Strategy, Foundation-Model, and Mid-Fusion Benchmarks**:
   - **Modality & weighting ablations**: All 3 single modalities, all 3 pairwise combinations (`OCTh+OCTv`, `OCTh+OCTA`, `OCTv+OCTA`), equal-weight probability averaging, class-balanced Meta-LR, and **13 nested-CV meta-learner architectures** (**Tables III–VI**).
   - **SOTA foundation model & joint mid-level fusion baselines**: Added the self-supervised retinal OCT foundation model **`RETFound-OCT` (`303.3M` ViT-L/16/branch, `910.0M` total)** [50] and an **End-to-End 3-Branch Swin-Tiny Cross-Attention + Feature Concatenation network (`87.9M` joint parameters)** alongside retrained paired `VGG16` and `EfficientNet-B0` (**Table VII, Figs. 11–14**). Calibrated Swin-Tiny stacking (`82.5M`) statistically outperforms `E2E Swin CrossAttn` (`OOF AUROC 0.9583 vs. 0.9332, p = 0.0100; ΔBCE p < 0.0001`), `VGG16` (`p = 0.0080`), and `EfficientNet-B0` (`p = 0.0032`), while matching `RETFound-OCT` (`0.9475, p = 0.4296`) at **11× smaller scale**.
4. **Cluster-Adjusted Statistical Rigor & Candid Limitations**: We added patient-level longitudinal visit histograms and per-patient breakdowns (**Table I, Fig. 2**), **`B = 5,000` non-parametric patient-cluster bootstrap 95% CIs and paired two-sided `p`-values** across every OOF and test metric (**Tables III–V, VII**), and an expanded **Study Limitations** discussion (**Section IV-D**) candidly addressing the wide 11-patient test CIs and outlining planned multi-center, multi-reader validation.

---

## Response to Reviewer 1

> **R1 Comment 1 (Comparisons & Ablations)**: *"Insufficient comparison with task-specific methods. The experiments primarily compare generic backbone architectures rather than existing approaches to mCNV activity assessment, including the OCTA-based clinical feature method cited by the authors. The authors should clarify their contribution relative to prior work and establish the incremental value of stacking and the three inputs through representative method comparisons and modality ablations."*

**Author Response**: Thank you for this insightful comment. We have expanded both our benchmarking suite and modality/fusion ablations on the identical `873 / 119` paired split:
- **Ophthalmic domain-specific foundation model & joint multimodal fusion**: In addition to paired `VGG16` and `EfficientNet-B0`, we added **`RETFound-OCT`** [50] (pretrained specifically on `736,442` clinical OCT scans) and a joint **End-to-End 3-Branch Swin Cross-Attention + Feature Concatenation** baseline (**Section II-D, Section III-C, Table VII, Figs. 11–14**). Notably, `RETFound-OCT` excels on structural `OCTv` (`0.9276` OOF AUROC) but underperforms Swin-Tiny on *en face* `OCTA` (`0.7645` vs. `0.8186`), demonstrating why hierarchical shifted-window attention plus modality-specific calibration is uniquely well suited to hybrid cross-sectional OCT + *en face* OCTA mCNV assessment.
- **Complete 3-input & 13-meta-learner ablations**: **Tables III–VI** now evaluate `OCTh`, `OCTv`, `OCTA`, all three bi-modal pairs (`OCTh+OCTv`, `OCTh+OCTA`, `OCTv+OCTA`), zero-parameter `Equal-Weight Avg`, `Class-Balanced Meta-LR`, and `13` linear/non-linear meta-learner variants. Furthermore, **Fig. 16** and **Fig. 17** provide direct case-level visual proof of how `OCTv` and `OCTA` rescue active mCNV lesions missed by `OCTh` alone while structural OCT suppresses OCTA projection artifacts. We also explicitly discuss integrating handcrafted quantitative OCTA vascular biomarkers (Li et al. [10]) with deep logits in **Section IV-D (Study Limitations and Future Directions)**.

> **R1 Comment 2 (Uncontrolled `256` vs. `119` Cohort & Matched Specificity)**: *"The central performance comparison is not controlled. The OCTh and OCTv single-modality test sets each contain 256 images, whereas the stacking test set contains 119 paired examinations... All models should be evaluated on the same paired test set, with sensitivity also compared at matched specificity to distinguish fusion benefits from changes in the operating point."*

**Author Response**: Completely resolved. We eliminated all unpaired scans (`Table I` in the old draft) and restricted every single-modality and multimodal model to the **exact same `873` paired OOF exams and `119` paired test exams** (**Section II-B, Table I, Tables III–IV, Fig. 9**). In addition, **Table V** explicitly reports **sensitivity at matched specificity** and **specificity at matched sensitivity**:
- At matched **85% OOF specificity**, 3-modality Meta-LR reaches **94.7%** sensitivity vs. **91.2%** (`OCTh`), **79.6%** (`OCTv`), and **60.2%** (`OCTA`); at **90% OOF specificity**, **90.3%** vs. **88.5% / 69.0% / 47.8%**.
- On the paired held-out test set at matched **82.7% specificity (`81/98` TN)**, Meta-LR detects **76.2% (`16/21`)** active exams vs. **66.7% (`14/21`)** for `OCTh`, **71.4% (`15/21`)** for `OCTh+OCTv`, and **57.1% (`12/21`)** for `OCTA`, while lifting test specificity at **85% sensitivity** from **48.0% (`OCTv`)** to **71.4% (`Meta-LR`)**.

> **R1 Comment 3 (Longitudinal Correlation, Patient Exam Distribution & Cluster CIs)**: *"The 119 paired test examinations originate from only 11 patients, and repeated examinations from the same patient are correlated. The authors should report the distribution of examinations across patients, provide confidence intervals accounting for within-patient correlation, and conduct more extensive independent validation."*

**Author Response**: Directly addressed in **Section II-B, Section II-E, Table I, Fig. 2, and Tables III–V, VII**:
- **Patient-level exam distribution (Table I & new Fig. 2)**: Reported mean ± SD, median [IQR], range, patients with ≥1 active visit, and mixed longitudinal patients (`77` dev patients: `11.34 ± 10.55`, median `9.0 [4.0, 15.0]`, range `1–63`, `45/77` mixed; `11` test patients: `10.82 ± 9.14`, median `10.0 [4.0, 15.5]`, range `1–29`, `8/11` mixed), plus a per-patient active/inactive breakdown chart for all 11 test patients (**Fig. 2(b)**).
- **Cluster-adjusted statistical inference (`B = 5,000`)**: Every OOF and test metric now carries non-parametric **patient-cluster bootstrap 95% CIs** and paired cluster-bootstrap two-sided `p`-values [53], resampling whole patients with replacement to preserve intra-patient longitudinal correlation. We also highlight the `77`-patient OOF benchmark (`N = 873`) alongside the `11`-patient test cohort and candidly discuss the wide 11-cluster CIs and planned multi-center validation in **Section IV-D**.

> **R1 Comment 4 (Labeling Criteria, FA Role, Scan Selection & Lesion-Centered Cropping)**: *"The criteria for assigning activity labels, whether contemporaneous FA was incorporated, and the procedures for lesion localization, scan selection, and lesion-centered cropping remain unclear."*

**Author Response**: Expanded in detail in **Sections II-A and II-B**:
- **Diagnostic Reference Standard (Section II-A)**: Explicitly specifies the multimodal clinical criteria used by the senior macular specialist (presence of intraretinal/subretinal fluid, dome-shaped SHRM with fuzzy/ill-defined hyperreflective borders and EZ/RPE disruption, fresh subretinal hemorrhage, active OCTA neovascular tufts/anastomotic loops, and clinical anti-VEGF retreatment records including contemporaneous FA leakage when clinically performed, vs. well-demarcated consolidated fibrotic SHRM without fluid under observation).
- **Quality Control & Lesion-Centered Cropping (Section II-B)**: Details quality-control exclusion criteria (media-opacity outer-retinal shadowing on OCT; blink/motion decorrelation artifacts on OCTA), anatomical rationale for selecting the OPL–BRM slab, and the lesion-centered square ROI cropping procedure centering the subfoveal/juxtafoveal hyperreflective mCNV complex while stripping peripheral report borders/overlays blinded to model predictions prior to `224 × 224` bicubic resizing.

---

## Response to Reviewer 2

> **R2 Comment 1 (Methodological Novelty)**: *"Lack of methodological novelty. The proposed framework simply combines existing techniques, including Swin Transformer, stacking ensemble learning, Focal BCE, and Score-CAM..."*

**Author Response**: Targeting *IEEE JTEHM*'s translational engineering scope, we clarified and experimentally proved why **calibration-preserving decision-level stacking** solves two critical failure modes of standard multimodal deep learning in small longitudinal ophthalmic cohorts (**Sections I, II-C/D, III-B/C, IV-A/B**):
1. **Modality-convergence mismatch**: `OCTA` reaches minimum validation loss around epochs `8–12` whereas `OCTh` converges around epochs `18–25` (**Fig. 8**). Consequently, our calibrated decision-level stacking statistically outperforms a joint **End-to-End 3-Branch Cross-Attention Swin fusion network (`87.9M`)** on the identical paired data (`OOF AUROC 0.9583 vs. 0.9332, p = 0.0100; ΔBCE = −0.0471, p < 0.0001`).
2. **Posterior calibration preservation for clinical triage**: Replacing legacy `WeightedRandomSampler` + inverse-frequency focal weights + class-balanced logistic regression with **NoWS + symmetric Focal BCE + per-fold post-hoc temperature scaling (`T*`) + unweighted L2 Meta-LR (`C = 0.3`)** cuts calibration error six-fold (`ECE 0.0209 vs. 0.1297, p < 0.0001`; **Fig. 10(b)**), enabling dual OOF-locked clinical thresholds verified via **Decision Curve Analysis (Fig. 15)** and **15-checkpoint ensemble background-corrected Score-CAM (Figs. 7, 16, 17)**.

> **R2 Comment 2 (Comparisons With SOTA Methods)**: *"The experiments only compare conventional backbones such as VGG16 and EfficientNet-B0. Relevant state-of-the-art methods in medical image classification, multimodal fusion, and retinal image analysis are entirely missing..."*

**Author Response**: Resolved in **Section II-D, Section III-C, Table VII, and Figs. 11–14**. On the identical paired `873 / 119` split, we added:
1. **`RETFound-OCT` (`303.3M` ViT-L/16 per branch, `910.0M` total)** [50] — the benchmark *Nature* 2023 self-supervised retinal OCT foundation model;
2. **`E2E Swin CrossAttn+Concat` (`87.9M`)** — end-to-end 3-branch Swin mid-level cross-attention + feature concatenation fusion;
3. **`13` meta-learner fusion architectures** (**Table VI**) plus retrained paired `VGG16` and `EfficientNet-B0`.

> **R2 Comment 3 (Ablations, 11-Patient Statistical Reliability, Reference Standard & Limitations)**: *"No ablation studies are provided... Furthermore, the independent test set contains only 11 patients... The diagnostic reference standard and labeling criteria are insufficiently described, and external validation and clinical expert comparisons are lacking."*

**Author Response**: Resolved across **Sections II-A/B/E, III-B, IV-D, Tables I, III–VI, and Fig. 2**:
- Added full single-modality, pairwise, weighting, calibration, and 13-model meta-learner ablations (**Tables III–VI, Fig. 10**).
- Added `B = 5,000` patient-cluster bootstrap 95% CIs and paired hypothesis tests (**Tables III–V, VII**) plus per-patient longitudinal distributions (**Table I, Fig. 2**).
- Detailed the clinical reference standard in **Section II-A** and transparently acknowledged single-center data, single-specialist grading (lack of masked multi-reader comparison), and the 11-patient test sample size in **Section IV-D (Study Limitations and Future Directions)**.

---

## Response to Reviewer 3

> **R3 Comment 1 (Incremental Value, SOTA Baselines & Alternative Fusion Strategies)**: *"The comparisons are largely restricted to VGG16 and EfficientNet-B0, without sufficient benchmarking against existing mCNV-related methods or alternative fusion strategies. The incremental contribution of the proposed framework remains insufficiently demonstrated."*

**Author Response**: Addressed via **Tables III–VII and Figs. 10–14**, adding `RETFound-OCT` [50], joint `E2E 3-Branch Swin Cross-Attention + Concatenation` mid-fusion, all 3 pairwise modality combinations, equal-weight averaging, class-balanced vs. calibrated stacking, and 13 meta-learner fusion architectures—demonstrating statistically significant OOF gains over `VGG16` (`p = 0.0080`), `EfficientNet-B0` (`p = 0.0032`), `E2E Swin CrossAttn` (`p = 0.0100`), `OCTv` (`p < 0.0001`), `OCTA` (`p < 0.0001`), and `EqAvg` calibration (`ΔBCE p = 0.0004`).

> **R3 Comment 2 (Uncontrolled `256` vs. `119` Test Comparison)**: *"The OCTh model was evaluated on 256 test images, whereas the stacking framework used 119 paired samples. The claimed sensitivity improvement from 76.32% to 90.48% therefore lacks a controlled comparison. Both models should be evaluated on identical test samples."*

**Author Response**: Completely fixed. Every model in the revised manuscript is trained and evaluated strictly on the **identical `873` paired OOF exams and `119` paired test exams** (**Table I, Tables III–V, Table VII, Fig. 9**). On the controlled `119`-exam test set at OOF-locked Youden thresholds, `OCTh` achieves `66.67% (14/21)` sensitivity (`83.67% [82/98]` specificity, `AUROC 0.8698`), whereas calibrated 3-modality Meta-LR achieves `76.19% (16/21)` sensitivity (`82.65% [81/98]` specificity, `AUROC 0.8897, AUPRC 0.7501`), and reaches `85.71% (18/21)` sensitivity (`95.89%` NPV) at the OOF-locked rule-out operating point (`τ = 0.0442`).

> **R3 Comment 3 (`11` Patients / `21` Active Test Cases Without Patient-Level CIs or Statistical Tests)**: *"The test set includes only 11 patients and 21 active samples... without patient-level confidence intervals or statistical comparisons."*

**Author Response**: Addressed across **Section II-E, Tables III–V, Table VII, and Section IV-D**. All metrics on both the `77`-patient OOF benchmark (`113` active / `760` inactive) and the `11`-patient test cohort (`21` active / `98` inactive) are now reported with exact fractions (`TP/N`, `TN/N`), **`B = 5,000` patient-cluster bootstrap 95% CIs**, and **two-sided paired cluster-bootstrap `p`-values**, accompanied by a candid discussion of 11-cluster CI width in **Section IV-D**.
"""


EDIT_LOG_MD_TEXT = """# Detailed Manuscript Edit Log ("Where We Edited" Map)

**Revised Manuscript File**: `/srv/mCNV_ML/Swin_Meta/outputs/manuscript_revision_pack/mCNV_JTEHM_Revised_Manuscript.docx`  
**Base Word Template**: Uploaded IEEE JTEHM Template (`media_1798430625089_5deeb382.docx`)  
**Note on Scope**: `ConvNeXt-Tiny` is intentionally excluded from all tables, figures, and text in this manuscript (reserved for your follow-up multi-center study).

---

## 1. Template & Front/Back-Matter Structural Edits (IEEE JTEHM Compliance)

| Location in Revised Manuscript | Original Manuscript (`mCNV_JBHI_Final_04.pdf`) | What Was Edited & Why |
|---|---|---|
| **Page 1 — Running Header** | `IEEE TRANSACTIONS AND JOURNALS TEMPLATE` | Updated to `IEEE JOURNAL OF TRANSLATIONAL ENGINEERING IN HEALTH AND MEDICINE`. |
| **Page 1 — Title & Authors** | Clipped 3rd title line (`...with OCT and OCT`) & `EEE` typo in uploaded template textbox | Placed full unclipped title (`...with OCT and OCT Angiography Imaging`) in native JTEHM `Title` style and fixed `Chuan-Bor Chueh, Graduate Student Member, IEEE` in `Authors` style. |
| **Page 1 — Unnumbered Bottom Footnote** | JBHI footnote format | Populated directly into `footnotes.xml` (`id="2"`) per JTEHM rules (NSTC `112-2221-E-002-034-MY3` & `114-2223-E-002-005-MY4`, NTUH `114-UN0061`, Royal Palm Elite Doctoral Scholarship, all 7 author affiliations/emails, and 3 corresponding authors). |
| **Page 1 — Structured Abstract (`242` words)** | Unstructured 1-paragraph abstract quoting legacy `83.50%` BalAcc & `90.48%` Sens | Rewritten into mandatory JTEHM 4-subhead format (*Objective:*, *Technology or Method:*, *Results:*, *Conclusions:*), strictly `< 250` words (`242` words excluding subheads), zero undefined nonstandard abbreviations, reporting locked Stage 3 paired OOF (`AUROC 0.9583, AUPRC 0.8281, Sens 93.81%, Spec 86.97%, ECE 0.0209`) and paired Test (`AUROC 0.8897, AUPRC 0.7501, Youden BalAcc 79.42% [76.19%/82.65%], Rule-Out Sens 85.71% / NPV 95.89%`) + `RETFound-OCT` & `E2E Swin` comparisons. |
| **Page 1 — Index Terms** | Non-alphabetical (`myopic choroidal..., Swin Transformer`) | Reordered strictly alphabetically per JTEHM instructions (`Deep learning, myopic choroidal neovascularization (mCNV), optical coherence tomography (OCT), optical coherence tomography angiography (OCTA), probability calibration, stacking ensemble, Swin Transformer`). |
| **Page 1 — Clinical and Impact** | Absent in JBHI format | Added mandatory JTEHM *Clinical and Impact* translational summary statement beneath *Index Terms*. |
| **Global Text Fix (4 occurrences)** | Typo `"preliminary performance"` (orig. p. 2 ×2, p. 6, p. 12) | Corrected to `"generalization performance"` across the entire manuscript. |
| **End Matter (Pages 13–14)** | Missing JTEHM mandatory disclosures | Added unnumbered JTEHM sections: **`ETHICAL CONSIDERATIONS`** (all 4 required items: IRB `202304126RINC`, consent waiver, anonymization, no compensation), **`CONFLICTS OF INTEREST`**, **`AUTHOR CONTRIBUTIONS`**, **`ACKNOWLEDGMENT`** (non-financial only per JTEHM rule), and **`REFERENCES`** (`[1]–[53]`). |

---

## 2. Section-by-Section Scientific & Methodological Edits

| Section in Revised Manuscript | Specific Edits Made | Reviewer Comment Addressed |
|---|---|---|
| **I. Introduction** | Preserved epidemiology, clinical anti-VEGF rationale, FA vs. OCT/OCTA motivation, and CNN/Transformer literature `[1]–[24]`; added ophthalmic foundation model (`RETFound` `[50]`), joint mid-fusion overfitting vs. modality-convergence mismatch, and probability-calibration motivation `[51]`; updated contribution list to 4 concise points. | AE, R1, R2, R3 |
| **II-A. Study Population, Clinical Reference Standard & Ethical Approval** | Kept Optovue RTVue XR Avanti & 4-slab specifications; **added explicit clinical diagnostic criteria for active vs. inactive mCNV** (SRF/IRF, fuzzy dome-shaped SHRM with EZ/RPE disruption, hemorrhage, OCTA neovascular tufts/loops, longitudinal retreatment & contemporaneous FA records vs. consolidated fibrotic SHRM under observation). | R1 (Comment 4), R2 (Comment 3) |
| **II-B. Image Preprocessing, Lesion-Centered Cropping & Controlled Paired Cohort** | Kept MATLAB report extraction (**Fig. 1**) and OPL–BRM rationale `[28], [29]`; **added explicit lesion-centered square ROI cropping procedure**; **replaced old unpaired Table I (`104` pts, `256` OCT vs. `119` OCTA) and old Table III** with unified **Table I** (`77` dev pts / `873` paired exams; `11` test pts / `119` paired exams) and **new Fig. 2** (per-patient longitudinal visit distribution). | AE, R1 (Comments 2–4), R3 (Comment 2) |
| **II-C. Calibration-Preserving Class Imbalance & Optimization Strategy** | **Replaced legacy `WeightedRandomSampler` + inverse-frequency `α_t = (0.110, 0.890)` + `2e-6..4e-6` LR** with locked Stage 3 protocol: **natural sampling (`NoWS`) + Symmetric Focal BCE (`γ = 2.0, α = 0.5`, Eq. (1)) + `LLRD_FULL` (`0.1×`, decay `0.85`), `WD = 0.05`, `drop = 0.2`, scale crop `≥ 0.85`, Gaussian blur + per-fold post-hoc temperature scaling (`T*`)** (**Table II**). | AE, R2 (Comment 1) |
| **II-D. Multi-Seed Stacking Ensemble & Baseline Architectures** | Kept **Figs. 3–6** and Eqs. `(2)–(7)`, but **updated single-fold inference to 3-seed × 5-fold (`15`-checkpoint) calibrated logit averaging** and **removed class weights `α_t` from `L_meta` Eq. (7)** (`C = 0.3`, unweighted calibrated posterior). Added specifications of **`RETFound-OCT` (`303.3M`/branch)**, **`E2E 3-Branch Swin CrossAttn+Concat` (`87.9M`)**, paired `VGG16`, paired `EfficientNet-B0`, and `13` meta-learner ablation designs. | AE, R1 (Comment 1), R2 (Comments 1–2), R3 (Comment 1) |
| **II-E. Statistical Analysis, Operating-Point Selection & Evaluation Metrics** | Kept Eqs. `(8)–(15)`; **replaced arbitrary `0.50` cutoff** with strictly **OOF-locked Youden (`τ = 0.0786`)** and **OOF-locked Boot95 Rule-Out (`τ = 0.0442`)**; added **ECE/Brier/BCE calibration**, **matched-specificity sensitivity**, **Decision Curve Analysis (DCA)** `[52]`, and **`B = 5,000` patient-cluster bootstrap 95% CIs & paired two-sided `p`-values** `[53]`. | AE, R1 (Comments 2–3), R2 (Comment 3), R3 (Comment 3) |
| **II-F. Ensemble Score-CAM Visual Explanation** | **Fixed technical mismatch in old Fig. 6 caption & Eq. (16)** (changed `"Sigmoid scores"` to **temperature-calibrated class logits + channel-wise `softmax` + true-black ImageNet-normalized background masking averaged across 15 checkpoints**, **Fig. 7**). | Internal audit + Interpretability rigor |
| **III-A. Base-Model Convergence & Controlled Paired Results** | Updated **Fig. 8** (5-fold mean ± SD learning curves showing `OCTA` early peak ep `8–12` vs. `OCTh` ep `18–25`), reported 3-seed stability (`0.9314±0.0038`, `0.8828±0.0140`, `0.7851±0.0076`), and replaced uncontrolled Tables IV–V & Fig. 8 with controlled paired **Table III (OOF `N=873`)**, **Table IV (Test `N=119`)**, and **Fig. 9 (controlled `N=119` confusion matrices)**. | AE, R1, R3 |
| **III-B. Modality Ablation, Matched-Specificity & Calibration** | Added **Table V** (matched-specificity sensitivity + `B=5,000` paired cluster-bootstrap `ΔAUROC / ΔBCE` `p`-values), **Table VI** (meta-learner weights across backbones + 13-model fusion ablation), and **Fig. 10** (`(a)` weights bar chart + `(b)` calibration reliability diagram proving `ECE 0.0209 vs. 0.1297`). | AE, R1, R2, R3 |
| **III-C. Comparison With CNNs, RETFound-OCT & E2E Mid-Fusion** | Added **Table VII** and **Figs. 11–14** comparing `Swin-Tiny (3-Seed & S42)`, `RETFound-OCT`, `E2E Swin CrossAttn+Concat`, `VGG16`, and `EfficientNet-B0` on identical paired data (`p = 0.0100` vs. E2E Swin, `p = 0.0080` vs. VGG16, `p = 0.0032` vs. EffNet-B0, matching `11×` larger RETFound-OCT). | AE, R1, R2, R3 |
| **III-D. Decision Curve Analysis** | Added clinical net-benefit evaluation across `p_t = 0.01–0.50` on OOF and Test cohorts (**Fig. 15**). | AE, R2 (Clinical utility) |
| **III-E. Ensemble Score-CAM, Error Modes & Complementarity** | Added paired 4-patient `TP / FP / FN / TN` analysis (**Fig. 16**, explaining fibrotic-scar OCT FP vs. quiescent OCTA `0.023` and off-axis `OCTv`-detected FN) and cross-modality rescue/FP-suppression cases (**Fig. 17**). | R1, R2 |
| **IV. Discussion & V. Conclusion** | Reorganized into 4 focused subsections (**IV-A** Synergy/Calibration/Thresholds; **IV-B** Stacking vs. E2E Mid-Fusion & RETFound; **IV-C** Interpretability & exact measured **DGX Spark GB10 latencies: `3.92 ms` single scan, `11.67 ms` 1-fold exam, `59.08 ms` 1-seed 5-fold, `177.24 ms` 3-seed 45-ckpt** replacing legacy `4.4102 ms`; **IV-D** Candid Study Limitations on `11` test patients, single grader, single device, and future multi-center validation) + non-repetitive translational **Section V. Conclusion**. | AE, R1, R2, R3, JTEHM guidelines |

---

## 3. Complete Figure & Table Mapping in the Revised Manuscript

- **Tables (`TABLE I` – `TABLE VII`)**:
  - `TABLE I`: Controlled Paired Cohort & Patient-Level Longitudinal Exam Distribution
  - `TABLE II`: Unified Stage 3 Training, Regularization & Calibration Hyperparameters
  - `TABLE III`: Controlled Paired 77-Patient OOF CV Performance (`N = 873`, `B = 5,000` Cluster 95% CIs)
  - `TABLE IV`: Controlled Paired 11-Patient Held-Out Test Performance (`N = 119`, OOF-Locked Youden & Rule-Out)
  - `TABLE V`: Matched-Specificity Sensitivity, Matched-Sensitivity Specificity & Paired Cluster Bootstrap Tests
  - `TABLE VI`: Learned Meta-Learner Weights Across Backbones & Nested OOF Meta-Learner Architecture Ablation
  - `TABLE VII`: Controlled Paired Multi-Architecture Benchmark (`Swin-Tiny`, `RETFound-OCT`, `E2E Swin`, `VGG16`, `EfficientNet-B0`)
- **Figures (`Fig. 1` – `Fig. 17`, all minimal-word original-palette figures embedded at 300–400 DPI)**:
  - `Fig. 1`: Clinical report extraction (`OCTh`, `OCTv`, 4 OCTA slabs)
  - `Fig. 2`: **NEW** Patient-level longitudinal examination distribution (`Fig13_Patient_Distribution.png`)
  - `Fig. 3`: Patient-grouped 5-fold CV & held-out test partitioning
  - `Fig. 4`: Two-stage multimodal stacking overview
  - `Fig. 5`: Swin-Tiny hierarchical 4-stage architecture
  - `Fig. 6`: SW-MSA shifted-window partitioning
  - `Fig. 7`: 15-checkpoint ensemble Score-CAM pipeline (with corrected calibrated-logit softmax caption)
  - `Fig. 8`: **UPDATED** 5-fold mean ± SD learning curves (`Fig7_Learning_Curves.png`)
  - `Fig. 9`: **UPDATED** Controlled paired `N = 119` confusion matrices (`Fig8_Confusion_Matrices_Test.png`)
  - `Fig. 10`: **UPDATED** Meta-learner weights across 4 backbones + calibration reliability diagram (`Fig11_MetaWeights_and_Calibration.png`)
  - `Fig. 11`: **UPDATED** Paired test 2×2 ROC curves across architectures (`Fig9_ROC_Curves_Test.png`)
  - `Fig. 12`: **UPDATED** Paired test 2×2 PR curves across architectures (`Fig10_PR_Curves_Test.png`)
  - `Fig. 13`: **NEW** Single-modality vs. Meta-LR AUROC & parameter efficiency (`Fig15_Baseline_AUROC_and_Scale.png`)
  - `Fig. 14`: **NEW** Multimodal fusion sensitivity & specificity (`%` + exact fractions, `Fig16_Fusion_Sens_Spec.png`)
  - `Fig. 15`: **NEW** Decision curve analysis on OOF & Test (`Fig14_Decision_Curve_Analysis.png`)
  - `Fig. 16`: **UPDATED** 15-checkpoint ensemble Score-CAM paired `TP / FP / FN / TN` (`Fig12b_ScoreCAM_Paired_TP_FP_FN_TN.png`)
  - `Fig. 17`: **NEW** Ensemble Score-CAM cross-modality rescue & FP suppression (`Fig12c_ScoreCAM_Complementarity.png`)
"""


def md_to_simple_docx(md_text: str, out_docx: str):
    doc = Document()
    for s in doc.sections:
        s.left_margin = Inches(0.8)
        s.right_margin = Inches(0.8)
        s.top_margin = Inches(0.8)
        s.bottom_margin = Inches(0.8)

    lines = md_text.strip().splitlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        if not line.strip() or line.strip() == "---":
            i += 1
            continue
        if line.startswith("# "):
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(4)
            p.paragraph_format.space_after = Pt(6)
            add_formatted_runs(p, [{"t": line[2:].strip(), "b": True}], default_size=16)
            i += 1
        elif line.startswith("## "):
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(10)
            p.paragraph_format.space_after = Pt(4)
            add_formatted_runs(p, [{"t": line[3:].strip(), "b": True}], default_size=13)
            i += 1
        elif line.startswith("> "):
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Inches(0.3)
            p.paragraph_format.space_before = Pt(3)
            p.paragraph_format.space_after = Pt(4)
            clean = line[2:].strip().replace("*", "")
            add_formatted_runs(p, [{"t": clean, "i": True}], default_size=10)
            i += 1
        elif line.startswith("|"):
            tbl_lines = []
            while i < len(lines) and lines[i].startswith("|"):
                if "---" not in lines[i]:
                    cells = [c.strip() for c in lines[i].strip("|").split("|")]
                    tbl_lines.append(cells)
                i += 1
            if tbl_lines:
                ncols = max(len(r) for r in tbl_lines)
                tbl = doc.add_table(rows=len(tbl_lines), cols=ncols)
                tbl.style = "Table Grid"
                for r_idx, r_vals in enumerate(tbl_lines):
                    for c_idx in range(min(ncols, len(r_vals))):
                        p = tbl.rows[r_idx].cells[c_idx].paragraphs[0]
                        p.paragraph_format.space_before = Pt(2)
                        p.paragraph_format.space_after = Pt(2)
                        txt = r_vals[c_idx].replace("**", "").replace("`", "")
                        add_formatted_runs(p, [{"t": txt, "b": r_idx == 0}], default_size=9.0)
        else:
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(2)
            p.paragraph_format.space_after = Pt(3)
            if line.lstrip().startswith(("- ", "1. ", "2. ", "3. ", "4. ")):
                p.paragraph_format.left_indent = Inches(0.22)
            clean = line.strip().replace("**", "").replace("`", "")
            add_formatted_runs(p, [clean], default_size=10.5)
            i += 1

    doc.save(out_docx)


def build_responses_and_editlog():
    with open(OUT_RESPONSE_MD, "w", encoding="utf-8") as f:
        f.write(RESPONSE_MD_TEXT)
    with open(OUT_EDITLOG_MD, "w", encoding="utf-8") as f:
        f.write(EDIT_LOG_MD_TEXT)
    md_to_simple_docx(RESPONSE_MD_TEXT, OUT_RESPONSE_DOCX)
    md_to_simple_docx(EDIT_LOG_MD_TEXT, OUT_EDITLOG_DOCX)
    print(f"SAVED REVIEWER RESPONSE -> {OUT_RESPONSE_DOCX} (+ .md)")
    print(f"SAVED DETAILED EDIT LOG -> {OUT_EDITLOG_DOCX} (+ .md)")


if __name__ == "__main__":
    build_manuscript()
    build_responses_and_editlog()
