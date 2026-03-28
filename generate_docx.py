"""
Generate a professionally formatted DOCX from PROJECT_DOCUMENT.md
NiryatRakshak-AI Academic Project Document
"""

from docx import Document
from docx.shared import Pt, Inches, Cm, RGBColor, Emu
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.section import WD_ORIENT
from docx.oxml.ns import qn, nsdecls
from docx.oxml import parse_xml
import re

# ── Colour palette ──────────────────────────────────────────────────
NAVY      = RGBColor(0x1B, 0x2A, 0x4A)   # Deep navy for headings
DARK_BLUE = RGBColor(0x2C, 0x3E, 0x6B)   # Section headings
MID_BLUE  = RGBColor(0x34, 0x6B, 0x8D)   # Sub-headings
ACCENT    = RGBColor(0xE8, 0x6F, 0x2C)   # Orange accent
BLACK     = RGBColor(0x2D, 0x2D, 0x2D)   # Body text
GREY      = RGBColor(0x5A, 0x5A, 0x5A)   # Secondary text
WHITE     = RGBColor(0xFF, 0xFF, 0xFF)
LIGHT_BG  = "F0F4F8"                       # Light blue-grey for table header
TABLE_HDR = "1B2A4A"                       # Navy for table headers
TABLE_ALT = "F7F9FC"                       # Alternating row colour

doc = Document()

# ── Page setup ──────────────────────────────────────────────────────
for section in doc.sections:
    section.top_margin    = Cm(2.54)
    section.bottom_margin = Cm(2.54)
    section.left_margin   = Cm(2.54)
    section.right_margin  = Cm(2.54)
    section.header_distance = Cm(1.27)
    section.footer_distance = Cm(1.27)

# ── Default style tweaks ────────────────────────────────────────────
style = doc.styles['Normal']
font  = style.font
font.name  = 'Calibri'
font.size  = Pt(11)
font.color.rgb = BLACK
pf = style.paragraph_format
pf.space_after  = Pt(6)
pf.space_before = Pt(0)
pf.line_spacing_rule = WD_LINE_SPACING.MULTIPLE
pf.line_spacing = 1.15

# Heading 1 style
h1 = doc.styles['Heading 1']
h1.font.name = 'Calibri'
h1.font.size = Pt(18)
h1.font.bold = True
h1.font.color.rgb = NAVY
h1.paragraph_format.space_before = Pt(24)
h1.paragraph_format.space_after  = Pt(12)
h1.paragraph_format.keep_with_next = True
h1_element = h1.element
h1_rpr = h1_element.find(qn('w:rPr'))
if h1_rpr is None:
    h1_rpr = parse_xml(f'<w:rPr {nsdecls("w")}></w:rPr>')
    h1_element.insert(0, h1_rpr)
# Remove underline if any
for u in h1_rpr.findall(qn('w:u')):
    h1_rpr.remove(u)

# Heading 2 style
h2 = doc.styles['Heading 2']
h2.font.name = 'Calibri'
h2.font.size = Pt(14)
h2.font.bold = True
h2.font.color.rgb = DARK_BLUE
h2.paragraph_format.space_before = Pt(18)
h2.paragraph_format.space_after  = Pt(8)
h2.paragraph_format.keep_with_next = True

# Heading 3 style
h3 = doc.styles['Heading 3']
h3.font.name = 'Calibri'
h3.font.size = Pt(12)
h3.font.bold = True
h3.font.color.rgb = MID_BLUE
h3.paragraph_format.space_before = Pt(12)
h3.paragraph_format.space_after  = Pt(6)
h3.paragraph_format.keep_with_next = True

# ── Helpers ─────────────────────────────────────────────────────────

def add_horizontal_line(doc):
    """Add a thin decorative horizontal line."""
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after  = Pt(4)
    pPr = p._p.get_or_add_pPr()
    pBdr = parse_xml(
        f'<w:pBdr {nsdecls("w")}>'
        f'  <w:bottom w:val="single" w:sz="6" w:space="1" w:color="1B2A4A"/>'
        f'</w:pBdr>'
    )
    pPr.append(pBdr)

def shade_cell(cell, color_hex):
    """Apply background shading to a table cell."""
    shading = parse_xml(
        f'<w:shd {nsdecls("w")} w:fill="{color_hex}" w:val="clear"/>'
    )
    cell._tc.get_or_add_tcPr().append(shading)

def set_cell_border(cell, **kwargs):
    """Set cell borders."""
    tc = cell._tc
    tcPr = tc.get_or_add_tcPr()
    tcBorders = parse_xml(f'<w:tcBorders {nsdecls("w")}></w:tcBorders>')
    for edge, val in kwargs.items():
        element = parse_xml(
            f'<w:{edge} {nsdecls("w")} w:val="{val.get("val","single")}" '
            f'w:sz="{val.get("sz","4")}" w:space="0" '
            f'w:color="{val.get("color","1B2A4A")}"/>'
        )
        tcBorders.append(element)
    tcPr.append(tcBorders)

def add_styled_table(doc, headers, rows, col_widths=None):
    """Add a professionally styled table."""
    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = True

    # Style header row
    for j, header_text in enumerate(headers):
        cell = table.rows[0].cells[j]
        shade_cell(cell, TABLE_HDR)
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = p.add_run(header_text)
        run.font.bold = True
        run.font.color.rgb = WHITE
        run.font.size = Pt(10)
        run.font.name = 'Calibri'

    # Style data rows
    for i, row_data in enumerate(rows):
        for j, cell_text in enumerate(row_data):
            cell = table.rows[i + 1].cells[j]
            if i % 2 == 1:
                shade_cell(cell, TABLE_ALT)
            p = cell.paragraphs[0]
            p.paragraph_format.space_before = Pt(2)
            p.paragraph_format.space_after  = Pt(2)
            run = p.add_run(str(cell_text))
            run.font.size = Pt(9.5)
            run.font.name = 'Calibri'
            run.font.color.rgb = BLACK

    # Set column widths if provided
    if col_widths:
        for row in table.rows:
            for j, width in enumerate(col_widths):
                row.cells[j].width = Inches(width)

    # Add thin borders to all cells
    for row in table.rows:
        for cell in row.cells:
            set_cell_border(cell,
                top={"val": "single", "sz": "4", "color": "D0D5DD"},
                bottom={"val": "single", "sz": "4", "color": "D0D5DD"},
                start={"val": "single", "sz": "4", "color": "D0D5DD"},
                end={"val": "single", "sz": "4", "color": "D0D5DD"},
            )
    # Header bottom border
    for cell in table.rows[0].cells:
        set_cell_border(cell,
            bottom={"val": "single", "sz": "8", "color": "E86F2C"},
        )

    doc.add_paragraph()  # spacing after table
    return table

def add_rich_paragraph(doc, text, style='Normal', bold=False, italic=False,
                       font_size=None, color=None, alignment=None,
                       space_before=None, space_after=None, first_indent=None):
    """Add a paragraph with inline bold/italic markers **bold** and *italic*."""
    p = doc.add_paragraph(style=style)
    if alignment:
        p.alignment = alignment
    if space_before is not None:
        p.paragraph_format.space_before = Pt(space_before)
    if space_after is not None:
        p.paragraph_format.space_after = Pt(space_after)
    if first_indent is not None:
        p.paragraph_format.first_line_indent = Cm(first_indent)

    # Parse inline formatting: **bold**, *italic*, `code`
    parts = re.split(r'(\*\*.*?\*\*|\*.*?\*|`[^`]+`)', text)
    for part in parts:
        if part.startswith('**') and part.endswith('**'):
            run = p.add_run(part[2:-2])
            run.bold = True
        elif part.startswith('*') and part.endswith('*') and not part.startswith('**'):
            run = p.add_run(part[1:-1])
            run.italic = True
        elif part.startswith('`') and part.endswith('`'):
            run = p.add_run(part[1:-1])
            run.font.name = 'Consolas'
            run.font.size = Pt(9.5)
            run.font.color.rgb = RGBColor(0xC7, 0x25, 0x4E)
        else:
            run = p.add_run(part)

        if bold:
            run.bold = True
        if italic:
            run.italic = True
        if font_size:
            run.font.size = Pt(font_size)
        if color:
            run.font.color.rgb = color
        if run.font.name is None:
            run.font.name = 'Calibri'

    return p

def add_equation_block(doc, equation_text):
    """Add a centered equation (as formatted text)."""
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(8)
    p.paragraph_format.space_after  = Pt(8)
    run = p.add_run(equation_text)
    run.font.name = 'Cambria Math'
    run.font.size = Pt(11)
    run.font.color.rgb = DARK_BLUE
    run.italic = True
    return p

def add_bullet(doc, text, level=0):
    """Add a bullet point with inline formatting."""
    p = doc.add_paragraph(style='List Bullet')
    p.paragraph_format.left_indent = Cm(1.27 + level * 0.63)
    p.paragraph_format.space_before = Pt(2)
    p.paragraph_format.space_after  = Pt(2)
    # Clear default text
    p.clear()
    parts = re.split(r'(\*\*.*?\*\*|\*.*?\*|`[^`]+`)', text)
    for part in parts:
        if part.startswith('**') and part.endswith('**'):
            run = p.add_run(part[2:-2])
            run.bold = True
        elif part.startswith('*') and part.endswith('*') and not part.startswith('**'):
            run = p.add_run(part[1:-1])
            run.italic = True
        elif part.startswith('`') and part.endswith('`'):
            run = p.add_run(part[1:-1])
            run.font.name = 'Consolas'
            run.font.size = Pt(9.5)
            run.font.color.rgb = RGBColor(0xC7, 0x25, 0x4E)
        else:
            run = p.add_run(part)
        run.font.size = Pt(10.5)
        run.font.name = 'Calibri'
    return p

def add_numbered_item(doc, number, text):
    """Add a numbered item with inline formatting."""
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Cm(1.27)
    p.paragraph_format.first_line_indent = Cm(-0.63)
    p.paragraph_format.space_before = Pt(3)
    p.paragraph_format.space_after  = Pt(3)
    run = p.add_run(f"{number}. ")
    run.bold = True
    run.font.size = Pt(10.5)
    run.font.color.rgb = ACCENT
    run.font.name = 'Calibri'
    # Rest of text with inline formatting
    parts = re.split(r'(\*\*.*?\*\*|\*.*?\*|`[^`]+`)', text)
    for part in parts:
        if part.startswith('**') and part.endswith('**'):
            run = p.add_run(part[2:-2])
            run.bold = True
        elif part.startswith('*') and part.endswith('*') and not part.startswith('**'):
            run = p.add_run(part[1:-1])
            run.italic = True
        elif part.startswith('`') and part.endswith('`'):
            run = p.add_run(part[1:-1])
            run.font.name = 'Consolas'
            run.font.size = Pt(9.5)
            run.font.color.rgb = RGBColor(0xC7, 0x25, 0x4E)
        else:
            run = p.add_run(part)
        run.font.size = Pt(10.5)
        run.font.name = 'Calibri'
    return p

def add_page_break(doc):
    doc.add_page_break()

# ══════════════════════════════════════════════════════════════════════
#  TITLE PAGE
# ══════════════════════════════════════════════════════════════════════

# Add empty space at top
for _ in range(4):
    doc.add_paragraph().paragraph_format.space_after = Pt(12)

# Decorative top line
add_horizontal_line(doc)

# Title
p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
p.paragraph_format.space_before = Pt(24)
p.paragraph_format.space_after  = Pt(6)
run = p.add_run('NiryatRakshak-AI')
run.font.size = Pt(36)
run.font.bold = True
run.font.color.rgb = NAVY
run.font.name = 'Calibri'

# Subtitle
p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
p.paragraph_format.space_after = Pt(6)
run = p.add_run('ML Forecasts of Trade-Diversion Effects\nfrom an EU\u2013USA Free Trade Agreement\non Indian Manufacturing Exports')
run.font.size = Pt(16)
run.font.color.rgb = DARK_BLUE
run.font.name = 'Calibri'

# Accent line
p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
p.paragraph_format.space_before = Pt(12)
p.paragraph_format.space_after  = Pt(12)
run = p.add_run('\u2500' * 40)
run.font.color.rgb = ACCENT
run.font.size = Pt(12)

# Author info
info_lines = [
    ("Submitted by", "Krishna Mohan (IEC2023043)"),
    ("Course", "Innovation Management / Data Science Research Project"),
    ("Date", "March 2026"),
]
for label, value in info_lines:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after  = Pt(4)
    run = p.add_run(f"{label}:  ")
    run.font.size = Pt(12)
    run.font.color.rgb = GREY
    run.font.name = 'Calibri'
    run = p.add_run(value)
    run.font.size = Pt(12)
    run.font.bold = True
    run.font.color.rgb = NAVY
    run.font.name = 'Calibri'

# Bottom decorative line
doc.add_paragraph().paragraph_format.space_after = Pt(6)
add_horizontal_line(doc)

# ── Header & Footer for subsequent pages ────────────────────────────
section = doc.sections[0]
header = section.header
hp = header.paragraphs[0]
hp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
run = hp.add_run('NiryatRakshak-AI  |  IEC2023043')
run.font.size = Pt(8)
run.font.color.rgb = GREY
run.font.name = 'Calibri'
run.italic = True

footer = section.footer
fp = footer.paragraphs[0]
fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
run = fp.add_run('Page ')
run.font.size = Pt(8)
run.font.color.rgb = GREY
# Add page number field
fldChar1 = parse_xml(f'<w:fldChar {nsdecls("w")} w:fldCharType="begin"/>')
instrText = parse_xml(f'<w:instrText {nsdecls("w")} xml:space="preserve"> PAGE </w:instrText>')
fldChar2 = parse_xml(f'<w:fldChar {nsdecls("w")} w:fldCharType="end"/>')
run2 = fp.add_run()
run2._r.append(fldChar1)
run3 = fp.add_run()
run3._r.append(instrText)
run4 = fp.add_run()
run4._r.append(fldChar2)
run5 = fp.add_run('  |  NiryatRakshak-AI: Krishna Mohan (IEC2023043)')
run5.font.size = Pt(8)
run5.font.color.rgb = GREY

# ══════════════════════════════════════════════════════════════════════
#  TABLE OF CONTENTS PAGE
# ══════════════════════════════════════════════════════════════════════
add_page_break(doc)
doc.add_heading('Table of Contents', level=1)
add_horizontal_line(doc)

toc_items = [
    ("1.", "Introduction"),
    ("2.", "Literature Review"),
    ("3.", "Research Gap"),
    ("4.", "Research Objectives and Questions"),
    ("5.", "Theoretical Framework"),
    ("6.", "Datasets and Data Sources"),
    ("7.", "Common Variables and Dataset Merging Strategy"),
    ("8.", "Data Preprocessing and Feature Engineering"),
    ("9.", "Machine Learning Models and Methodology"),
    ("10.", "Why ML Is Appropriate for This Problem"),
    ("11.", "Prediction and Inference Using Models"),
    ("12.", "Evaluation Metrics and Model Comparison"),
    ("13.", "Results and Evidence"),
    ("14.", "Discussion and Policy Implications"),
    ("15.", "Conclusion"),
    ("16.", "References"),
]
for num, title in toc_items:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after  = Pt(4)
    p.paragraph_format.tab_stops.add_tab_stop(Cm(1.5))
    run = p.add_run(f"{num}")
    run.font.bold = True
    run.font.color.rgb = ACCENT
    run.font.size = Pt(11)
    run.font.name = 'Calibri'
    run = p.add_run(f"\t{title}")
    run.font.size = Pt(11)
    run.font.color.rgb = NAVY
    run.font.name = 'Calibri'

# ══════════════════════════════════════════════════════════════════════
#  SECTION 1 – INTRODUCTION
# ══════════════════════════════════════════════════════════════════════
add_page_break(doc)
doc.add_heading('1. Introduction', level=1)
add_horizontal_line(doc)

add_rich_paragraph(doc,
    "International trade agreements fundamentally reshape the flow of goods and services across borders. "
    "When two major economic blocs such as the European Union (EU) and the United States (USA) enter into "
    "a preferential trade agreement, third-party countries that are not signatories \u2014 such as India \u2014 face "
    "the risk of **trade diversion**: a redirection of trade away from an efficient outside supplier toward "
    "the now-preferentially-treated partner within the agreement.")

add_rich_paragraph(doc,
    "India, as the world\u2019s fifth-largest economy and a significant exporter of manufactures to both the EU "
    "and the USA, is particularly exposed to such dynamics. A potential EU\u2013USA Free Trade Agreement (FTA) "
    "would reduce or eliminate tariffs on transatlantic trade across multiple manufacturing sectors, making "
    "EU and US goods relatively cheaper for each other compared to Indian goods that continue to face Most "
    "Favoured Nation (MFN) tariff rates. This tariff-margin shift can erode India\u2019s competitive advantage "
    "in key sectors like Textiles & Apparel, Chemicals, Machinery & Electronics, and Vehicles & Transport.")

add_rich_paragraph(doc,
    "India\u2019s own experience with FTAs has been mixed. As Pandey and Unnikrishnan (2023) document, India "
    "has signed 13 FTAs, yet with the exception of agreements with South Asian neighbours, India has faced "
    "secular rises in trade deficits and reductions in export potential of competitive sectors. This track "
    "record underscores the importance of rigorous, data-driven assessment of how new mega-regional "
    "agreements between India\u2019s key trading partners would affect Indian manufacturing exports, and "
    "how India should calibrate its own trade policy response.")

add_rich_paragraph(doc,
    "**NiryatRakshak-AI** addresses this problem by combining econometric theory (the structural gravity model) "
    "with modern machine learning \u2014 XGBoost for nonlinear prediction, LSTM for time dynamics, Causal "
    "Forests for causal inference, Graph Neural Networks (GNNs) for trade network analysis, Reinforcement "
    "Learning (RL) for policy optimization, and SHAP-based explainable AI for model interpretability \u2014 to:")

bullets_intro = [
    "Forecast the magnitude and sectoral composition of trade diversion effects on India\u2019s manufacturing exports",
    "Identify the most vulnerable and most resilient manufacturing sectors",
    "Estimate heterogeneous causal effects of tariff-margin shifts on export growth",
    "Recommend optimal tariff-policy responses for India using Reinforcement Learning",
    "Provide a real-time interactive Streamlit dashboard for policymakers",
]
for b in bullets_intro:
    add_bullet(doc, b)

add_rich_paragraph(doc,
    "The project leverages **12 real public datasets** from authoritative international and national sources "
    "including the UN Comtrade Database, CEPII BACI, World Bank WITS, CEPII Gravity, World Bank WDI, "
    "IMF DOTS, CEPII MAcMap-HS6, WTO IDB, Reserve Bank of India, India\u2019s Ministry of Commerce Export "
    "Import Data Bank, UNCTAD NTMs, and the World Bank Temporary Trade Barriers Database.")

# ══════════════════════════════════════════════════════════════════════
#  SECTION 2 – LITERATURE REVIEW
# ══════════════════════════════════════════════════════════════════════
add_page_break(doc)
doc.add_heading('2. Literature Review', level=1)
add_horizontal_line(doc)

add_rich_paragraph(doc,
    "This section reviews the academic literature across four key domains relevant to the project: "
    "(i) gravity models of trade, (ii) trade diversion from FTAs and mega-regional agreements, "
    "(iii) India\u2019s trade agreement experience, and (iv) machine learning applications in international "
    "trade research. All cited papers are drawn from the 10 research papers selected for this project.")

# 2.1
doc.add_heading('2.1 The Gravity Model as the Workhorse of Trade Analysis', level=2)

add_rich_paragraph(doc,
    "The gravity model is the theoretical and empirical backbone of international trade research. "
    "Originally proposed by Tinbergen (1962), it posits that bilateral trade flows are proportional to "
    "the product of economic sizes (GDPs) and inversely proportional to the distance between them. "
    "Anderson and van Wincoop (2003) provided the seminal micro-founded theoretical derivation, "
    "introducing **multilateral resistance terms** that account for a country\u2019s average trade barriers "
    "with all partners. Their structural gravity equation is:")

add_equation_block(doc,
    "X\u1d62\u2c7c = (Y\u1d62 \u00b7 E\u2c7c / Y\u1d42) \u00b7 (t\u1d62\u2c7c / P\u1d62 \u00b7 \u03a0\u2c7c)\u207d\u00b9\u207b\u03c3\u207e")

add_rich_paragraph(doc,
    "where X\u1d62\u2c7c is the trade flow from country i to j, Y\u1d62 is GDP of exporter i, E\u2c7c is expenditure "
    "of importer j, Y\u1d42 is world output, t\u1d62\u2c7c is the bilateral trade cost, and P\u1d62, \u03a0\u2c7c are outward "
    "and inward multilateral resistance terms.")

add_rich_paragraph(doc,
    "**Mao (2024)**, in *\"A Machine Learning\u2013Augmented Gravity Model for Predicting Bilateral Trade "
    "Flows,\"* demonstrates that while the gravity model provides the essential structural foundation, "
    "its log-linear OLS or PPML estimation imposes restrictive functional forms that fail to capture "
    "complex nonlinear interactions among macroeconomic fundamentals, trade policies, and historical "
    "trade dynamics. Mao proposes a ML-augmented gravity framework integrating standard gravity "
    "variables (GDP, distance, population, exchange rates, tariffs, FTA dummies) with Random Forests, "
    "XGBoost, and neural networks. Experimental results show that ML models consistently outperform "
    "the traditional gravity specification in predictive accuracy, especially for country pairs with "
    "volatile or rapidly changing trade patterns. Crucially, SHAP-based interpretation reveals that ML "
    "preserves core gravity insights \u2014 the positive role of economic size and the negative role of "
    "distance \u2014 while also uncovering nonlinear effects and interaction patterns involving tariffs, "
    "trade agreements, and exchange rate fluctuations.")

add_rich_paragraph(doc,
    "**Baier and Regmi (2023)**, in *\"Using Machine Learning to Capture Heterogeneity in Trade "
    "Agreements\"* (Open Economies Review), combine ML tools with gravity analysis to quantify features "
    "of trade agreements including volume, comprehensiveness, and legal enforceability. They find that "
    "more comprehensive agreements result in larger trade-creation estimates, and identify specific legally "
    "binding provisions \u2014 including antidumping, capital mobility, competition policy, customs "
    "harmonization, dispute settlement, e-commerce, environment, investment, SPS, services, TBT, and "
    "transparency \u2014 that have the largest trade-creation effects. This work directly informs our "
    "feature engineering by highlighting which FTA-provision dimensions to include as model inputs.")

# 2.2
doc.add_heading('2.2 Trade Diversion, NAFTA, and Mega-Regional Agreements', level=2)

add_rich_paragraph(doc,
    "**Caliendo and Parro (2015)**, in their influential *Review of Economic Studies* paper *\"Estimates "
    "of the Trade and Welfare Effects of NAFTA,\"* build a Ricardian model with sectoral linkages, "
    "trade in intermediate goods, and sectoral heterogeneity to quantify trade and welfare effects from "
    "tariff changes. They propose a new method to estimate **sectoral trade elasticities** consistent "
    "with any gravity-type model, and apply it to NAFTA\u2019s tariff reductions. They find Mexico\u2019s "
    "welfare increased by 1.31%, the US gained 0.08%, and Canada gained 0.06%, with substantial "
    "heterogeneity across sectors. Their methodology for estimating sector-level trade elasticities is "
    "directly adopted in NiryatRakshak-AI\u2019s trade diversion formula, where sector-specific Armington "
    "elasticities determine the magnitude of diversion for each of India\u2019s 9 manufacturing sectors.")

add_rich_paragraph(doc,
    "**Jungmittag and Welfens (2020)**, in *\"EU-US Trade Post-Trump Perspectives: TTIP Aspects Related "
    "to Foreign Direct Investment and Innovation\"* (International Economics and Economic Policy), argue "
    "that the standard CGE assessment of TTIP (Francois et al., 2013) underestimates the gains from deep "
    "integration because it ignores FDI-related and innovation-induced benefits. Using a Schumpeterian "
    "knowledge-production-function approach with panel data for 20 EU countries (2002\u20132012), they show "
    "that higher FDI stock-to-GDP ratios raise patent applications and that trade-related real income "
    "gains further stimulate innovation. They estimate a real income gain of nearly 2% for Germany from "
    "TTIP when trade, FDI, and innovation channels are combined. For our project, this finding is "
    "important because it suggests that the trade-diversion impact on India from an EU\u2013USA FTA could "
    "be amplified when FDI reorientation and innovation dynamics (which cluster within FTA blocs) are "
    "considered, beyond what tariff-only models predict.")

add_rich_paragraph(doc,
    "**Baldwin, Donato, and Reverdy (2024)**, in *\"Identifying Spillovers of Trade Agreements through "
    "Impact Assessments: A New Database,\"* construct a country- and sector-specific database of EU and "
    "US trade agreement impact assessments from 1990\u20132023. They find differences in methodology between "
    "EU and US approaches, an evolving coverage of non-trade outcomes (labour, environment, human rights), "
    "and that the depth of evaluation correlates with the partner country\u2019s social protection performance. "
    "For the EU, sectoral inclusion is driven by economic reasons; for the US, by political reasons. "
    "This paper provides context for how EU\u2013USA FTA negotiations may selectively address sectors, which "
    "informs our sector-level vulnerability analysis.")

# 2.3
doc.add_heading('2.3 India\u2019s Trade Agreements and Vulnerability', level=2)

add_rich_paragraph(doc,
    "**Pandey and Unnikrishnan (2023)**, in *\"Free Trade Agreements (FTAs) by India: Review and "
    "Implications for Future\"* (IIM Ahmedabad Research Brief), provide a comprehensive review of India\u2019s "
    "13 FTAs and ongoing negotiations with the UK, Canada, and the EU. Their key finding is that, except "
    "for FTAs with South Asian neighbours, India has experienced secular rises in trade deficits and "
    "reductions in export potential of competitive sectors. They attribute this to stringent rules of "
    "origin (ROO), insufficient trade facilitation, and inadequate domestic policy support. They recommend "
    "relaxation of ROO requirements, improved trade facilitation, and complementary domestic policies for "
    "future FTAs. Their work directly contextualizes why India must adopt a proactive, data-driven trade "
    "policy response to an EU\u2013USA FTA rather than relying on passive negotiation.")

add_rich_paragraph(doc,
    "**Chakraborty and Singh (2020)**, in *\"Technical Barriers to Trade and the Performance of Indian "
    "Exporters\"* (ERIA Discussion Paper), study the effects of TBTs imposed by destination markets on "
    "prices, marginal costs, and markups of Indian manufacturing exporters. Using firm-product-level data "
    "from PROWESS, they find that: (i) introduction of TBTs increases marginal costs by 5% and prices by "
    "4%, (ii) there is considerable heterogeneity based on initial exporter productivity, (iii) productive "
    "exporters experience increased marginal costs but decreased markups, and (iv) effects are driven by "
    "private firms in intermediate-input industries. This finding is directly relevant because an EU\u2013USA "
    "FTA would likely involve **regulatory harmonization and mutual recognition of TBTs** between the EU "
    "and USA, effectively creating new non-tariff barriers for Indian exporters who are not party to such "
    "mutual recognition. Their estimated cost impacts are incorporated into our non-tariff measure (NTM) "
    "feature engineering.")

# 2.4
doc.add_heading('2.4 Machine Learning in International Trade Econometrics', level=2)

add_rich_paragraph(doc,
    "**Athey and Imbens (2019)**, in their comprehensive survey *\"Machine Learning Methods Economists "
    "Should Know About,\"* discuss the fundamental differences between ML and traditional econometrics "
    "\u2014 ML focuses on prediction while econometrics focuses on causal inference and parameter estimation. "
    "They identify supervised learning (regression/classification), unsupervised learning, and matrix "
    "completion as key ML methods for economists, and highlight newly developed methods at the ML-econometrics "
    "intersection, including **causal inference for average treatment effects, optimal policy estimation**, "
    "and estimation of counterfactual effects. This paper provides the methodological justification for our "
    "multi-model approach: XGBoost and LSTM for prediction, Causal Forests (following Athey\u2019s own work on "
    "Causal Forests) for causal treatment effects, and PPO-RL for optimal policy.")

add_rich_paragraph(doc,
    "**Breinlich, Corradi, Rocha, Ruta, Santos Silva, and Zylkin (2021)**, in the World Bank Policy "
    "Research Working Paper *\"Machine Learning in International Trade Research: Evaluating the Impact of "
    "Trade Agreements,\"* address the longstanding problem of **overfitting and severe multicollinearity** "
    "when estimating the effects of multiple FTA provisions on trade flows. They propose novel data-driven "
    "methods using ML-based variable selection that outperform the standard LASSO in selecting the most "
    "important provisions and quantifying their impact. Their analysis finds that provisions related to "
    "**technical barriers to trade, antidumping, trade facilitation, subsidies, and competition policy** "
    "are most associated with enhancing the trade-increasing effect of agreements. This directly informs "
    "our feature selection: rather than including all tariff provisions, we use ML-based importance measures "
    "to identify the most impactful tariff and NTM dimensions.")

add_rich_paragraph(doc,
    "**Baier and Regmi (2023)** (discussed above) further demonstrate that ML tools \u2014 particularly text "
    "analysis of treaty texts and dimensionality reduction \u2014 can quantify FTA heterogeneity in ways that "
    "standard dummy-variable approaches cannot. Their finding that FTA depth and legal enforceability matter "
    "for trade creation provides the conceptual basis for our \u201cliberalization depth\u201d parameter (\u03bbk), "
    "which varies by sector and scenario.")

# 2.5
doc.add_heading('2.5 Synthesis: Aligning Literature with the Project', level=2)

synthesis_items = [
    "**The gravity model remains the structural foundation** for trade-flow prediction (Anderson & van Wincoop, 2003; Mao, 2024; Baier & Regmi, 2023), but ML augmentation significantly improves predictive accuracy for nonlinear, high-dimensional trade data.",
    "**Trade diversion from mega-regional FTAs is sector-specific and heterogeneous** (Caliendo & Parro, 2015; Baldwin et al., 2024), requiring sector-level elasticity estimates rather than aggregate measures.",
    "**FTA impacts extend beyond tariffs** to include FDI reorientation, innovation dynamics (Jungmittag & Welfens, 2020), TBT/regulatory harmonization (Chakraborty & Singh, 2020; Breinlich et al., 2021), and rules of origin (Pandey & Unnikrishnan, 2023).",
    "**ML methods are essential** for handling the multicollinearity, nonlinearity, and high dimensionality inherent in trade data (Athey & Imbens, 2019; Breinlich et al., 2021; Mao, 2024), while Causal Forests provide valid causal inference.",
    "**India\u2019s past FTA experience has been suboptimal** (Pandey & Unnikrishnan, 2023), making data-driven policy optimization via RL a valuable contribution.",
]
for i, item in enumerate(synthesis_items, 1):
    add_numbered_item(doc, i, item)

# ══════════════════════════════════════════════════════════════════════
#  SECTION 3 – RESEARCH GAP
# ══════════════════════════════════════════════════════════════════════
add_page_break(doc)
doc.add_heading('3. Research Gap', level=1)
add_horizontal_line(doc)

add_rich_paragraph(doc, "The literature reveals several gaps that NiryatRakshak-AI addresses:")

gaps = [
    "**Methodological Gap \u2014 No ML Ensemble for EU\u2013USA FTA Impact on India:** Prior studies on transatlantic FTA impacts on India (Francois et al., 2013; Jungmittag & Welfens, 2020) rely on CGE or linear gravity models. While Mao (2024) and Breinlich et al. (2021) demonstrate ML\u2019s superiority for trade prediction, no study has applied an **ensemble of ML techniques** (XGBoost, LSTM, Causal Forests, GNNs, RL) specifically to forecast EU\u2013USA FTA trade-diversion effects on India.",
    "**Sectoral Granularity Gap:** Most FTA impact studies operate at the aggregate level. Caliendo and Parro (2015) demonstrate the importance of sectoral heterogeneity for NAFTA \u2014 our project extends this to **9 Indian manufacturing sectors** with sector-specific Armington elasticities, tariff rates, NTM coverage ratios, and export composition shares from 12 datasets.",
    "**Non-Tariff Measure Integration Gap:** Chakraborty and Singh (2020) show that TBTs significantly affect Indian exporters, and Breinlich et al. (2021) identify TBT provisions as key drivers of FTA trade effects. Yet no study integrates **NTM/TBT data jointly with tariff data** in an ML framework for India-specific trade-diversion analysis.",
    "**Temporal Dynamics Gap:** Static CGE models cannot capture the **phase-in dynamics** of FTA implementation (typically 5 years) or the evolution of India\u2019s trade structure over time. LSTM-based time-series modeling with monthly IMF DOTS data addresses this limitation.",
    "**Network Effects Gap:** No prior study models the **trade-network structure** when analyzing EU\u2013USA FTA impacts on India. GNN-based link prediction (using BACI bilateral trade as edges and gravity/WDI variables as features) captures how shocks propagate through the global trade network.",
    "**Policy Optimization Gap:** Existing studies identify vulnerability but do not provide **actionable policy recommendations**. Pandey and Unnikrishnan (2023) call for better policy design for India\u2019s FTAs. Our PPO-RL model optimizes India\u2019s tariff-cut response across 9 sectors simultaneously, balancing export gains against domestic adjustment costs \u2014 addressing this gap directly.",
    "**Data Recency and Comprehensiveness Gap:** Many studies use data up to 2015\u20132018 and rely on 2\u20133 datasets. NiryatRakshak-AI integrates **12 datasets with data through 2024\u20132025**, incorporating post-COVID trade restructuring and the latest tariff/NTM changes.",
]
for i, gap in enumerate(gaps, 1):
    add_numbered_item(doc, i, gap)

# ══════════════════════════════════════════════════════════════════════
#  SECTION 4 – RESEARCH OBJECTIVES AND QUESTIONS
# ══════════════════════════════════════════════════════════════════════
add_page_break(doc)
doc.add_heading('4. Research Objectives and Questions', level=1)
add_horizontal_line(doc)

doc.add_heading('4.1 Research Objectives', level=2)

add_rich_paragraph(doc, "**Primary Objective:**", space_after=2)
add_rich_paragraph(doc,
    "To develop and evaluate an ensemble of machine learning models that forecast the trade-diversion "
    "effects of a potential EU\u2013USA Free Trade Agreement on India\u2019s manufacturing exports at the sector "
    "level, and to derive optimal trade-policy responses.", space_after=8)

add_rich_paragraph(doc, "**Specific Objectives:**", space_after=2)

objectives = [
    "To construct a comprehensive multi-source panel dataset by merging bilateral trade flows, tariff data, gravity variables, macroeconomic indicators, exchange rates, non-tariff measures, and temporary trade barriers from 12 authoritative datasets.",
    "To engineer ML-ready features capturing trade dynamics, gravity variables, tariff margins, NTM coverage, exchange rate effects, and interaction effects \u2014 following the ML-augmented gravity framework of Mao (2024).",
    "To train and evaluate five complementary ML models (XGBoost+SHAP, LSTM+Attention, Causal Forest/DML, GCN, PPO-RL) using the multi-model approach justified by Athey and Imbens (2019).",
    "To estimate **heterogeneous treatment effects** (CATE) of tariff-margin changes on India\u2019s export growth across 9 manufacturing sectors, following the Causal Forest methodology.",
    "To identify the most important provisions and features driving trade diversion, using SHAP explainability and the variable-selection approach of Breinlich et al. (2021).",
    "To project India\u2019s manufacturing exports under 4 FTA scenarios through 2035, with sector-specific estimates of diversion and creation.",
    "To derive India\u2019s optimal tariff-policy response using Reinforcement Learning, directly addressing the policy design gaps identified by Pandey and Unnikrishnan (2023).",
]
for i, obj in enumerate(objectives, 1):
    add_numbered_item(doc, i, obj)

doc.add_heading('4.2 Research Questions', level=2)

rqs = [
    ("RQ1:", "What is the projected magnitude and sectoral composition of trade diversion on India\u2019s manufacturing exports from a full EU\u2013USA FTA, as predicted by ML-augmented gravity models?"),
    ("RQ2:", "Which manufacturing sectors are most vulnerable and most resilient to trade diversion, and what features (tariff margins, NTM coverage, elasticities, FDI exposure) are the key determinants of sector-level vulnerability?"),
    ("RQ3:", "How do different ML architectures (tree-based, sequential, causal, graph-based) compare in forecasting bilateral trade flows, and does the ML-augmented gravity approach outperform traditional gravity as found by Mao (2024)?"),
    ("RQ4:", "What is the heterogeneous causal effect (CATE) of tariff-margin shifts on export growth across sectors, and which sectors show statistically significant diversion?"),
    ("RQ5:", "What is India\u2019s optimal tariff-response strategy to mitigate trade-diversion losses while minimizing domestic adjustment costs, considering the lessons from India\u2019s past FTAs documented by Pandey and Unnikrishnan (2023)?"),
]
for label, text in rqs:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after  = Pt(6)
    p.paragraph_format.left_indent = Cm(0.63)
    run = p.add_run(label + " ")
    run.bold = True
    run.font.color.rgb = ACCENT
    run.font.size = Pt(11)
    run.font.name = 'Calibri'
    run = p.add_run(text)
    run.font.size = Pt(11)
    run.font.name = 'Calibri'

# ══════════════════════════════════════════════════════════════════════
#  SECTION 5 – THEORETICAL FRAMEWORK
# ══════════════════════════════════════════════════════════════════════
add_page_break(doc)
doc.add_heading('5. Theoretical Framework', level=1)
add_horizontal_line(doc)

add_rich_paragraph(doc,
    "NiryatRakshak-AI is grounded in the **Structural Gravity Model** of international trade (Anderson & "
    "van Wincoop, 2003), augmented with sector-level Armington substitution elasticities estimated "
    "following the Caliendo-Parro (2015) methodology, the Viner (1950) trade-diversion/creation "
    "framework, and the ML-augmented gravity approach of Mao (2024).")

doc.add_heading('5.1 The Gravity Equation', level=2)

add_rich_paragraph(doc, "The core prediction equation is:")

add_equation_block(doc,
    "ln T\u1d62\u2c7c,t = \u03b1 + \u03b2\u2081 ln GDP\u1d62,t + \u03b2\u2082 ln GDP\u2c7c,t + \u03b2\u2083 ln d\u1d62\u2c7c "
    "+ \u03b2\u2084 FTA\u1d62\u2c7c,t + \u03b3 X\u1d62\u2c7c,t + \u03b5\u1d62\u2c7c,t")

add_rich_paragraph(doc,
    "where T\u1d62\u2c7c,t is the bilateral trade flow from country i to country j at time t, d\u1d62\u2c7c is bilateral "
    "distance, FTA\u1d62\u2c7c,t is a free trade agreement indicator, and X\u1d62\u2c7c,t is a vector of controls "
    "(common language, colonial links, contiguity, tariff rates, NTM indices, exchange rates, etc.).")

add_rich_paragraph(doc,
    "Following Mao (2024), this linear gravity equation serves as the **baseline** against which ML "
    "models are compared. The ML-augmented versions replace the log-linear functional form with nonlinear "
    "learners (XGBoost, LSTM, neural networks) while retaining the same gravity input features plus "
    "additional engineered features.")

add_rich_paragraph(doc, "**Calibrated parameters** used in the data engine (from Disdier & Head 2008 meta-analysis):")

params = [
    "GDP elasticity (exporter): \u03b2\u2081 = 0.95",
    "GDP elasticity (importer): \u03b2\u2082 = 0.90",
    "Distance elasticity: \u03b2\u2083 = \u22121.10",
    "FTA premium: \u03b2\u2084 = +0.30 (log scale)",
]
for param in params:
    add_bullet(doc, param)

doc.add_heading('5.2 Trade Diversion Formula', level=2)

add_rich_paragraph(doc, "For each sector k, the diversion effect is computed using the Caliendo-Parro (2015) inspired formula:")

add_equation_block(doc,
    "\u0394X(India,k) = \u03b5k \u00b7 \u0394\u03c4k \u00b7 \u03bbk \u00b7 X(India,k,baseline)")

add_rich_paragraph(doc, "where:")

diversion_params = [
    "\u03b5k is the Armington import-demand elasticity for sector k (from Broda & Weinstein, 2006; Kee, Nicita & Olarreaga, 2008)",
    "\u0394\u03c4k is the change in tariff margin (India\u2019s MFN rate minus the new EU\u2013USA preferential rate), computed from WTO IDB and MAcMap-HS6 data",
    "\u03bbk is the liberalization depth (proportion of tariff eliminated, from 0 to 1), following the FTA comprehensiveness measures of Baier and Regmi (2023)",
    "X(India,k,baseline) is India\u2019s baseline export in sector k, from UN Comtrade/BACI data",
]
for param in diversion_params:
    add_bullet(doc, param)

add_rich_paragraph(doc,
    "**Trade creation** is modeled as a partial offset (approximately 12\u201315% of diversion), arising from "
    "regulatory alignment and increased market access opportunities.")

doc.add_heading('5.3 Causal Inference Framework', level=2)

add_rich_paragraph(doc,
    "The Double Machine Learning (DML) framework (Chernozhukov et al., 2018; Athey & Imbens, 2019) "
    "is used for causal inference:")

add_numbered_item(doc, 1,
    "**First stage:** ML models (Gradient Boosting) predict the outcome (Y = export growth) and treatment "
    "(T = tariff margin) from confounders (W = GDP, distance, trade openness, NTM coverage, exchange rates, "
    "sector, time)")
add_numbered_item(doc, 2,
    "**Second stage:** The treatment effect is estimated from residuals: \u03b8\u0302 = \u03a3 Y\u0303\u1d62 T\u0303\u1d62 / \u03a3 T\u0303\u1d62\u00b2")

add_rich_paragraph(doc,
    "The **Causal Forest** (Wager & Athey, 2018, as advocated in Athey & Imbens, 2019) extends this by "
    "allowing the treatment effect to vary across sectors (X), yielding Conditional Average Treatment "
    "Effects (CATE).")

doc.add_heading('5.4 NTM-Augmented Framework', level=2)

add_rich_paragraph(doc,
    "Following Chakraborty and Singh (2020), the model accounts for non-tariff barriers by including "
    "**NTM coverage ratios** and **TBT indices** from the UNCTAD TRAINS database as additional features. "
    "The estimated 5% marginal-cost increase from TBTs documented by Chakraborty and Singh provides a "
    "calibration benchmark for the NTM impact channel.")

# ══════════════════════════════════════════════════════════════════════
#  SECTION 6 – DATASETS
# ══════════════════════════════════════════════════════════════════════
add_page_break(doc)
doc.add_heading('6. Datasets and Data Sources', level=1)
add_horizontal_line(doc)

add_rich_paragraph(doc,
    "NiryatRakshak-AI uses **12 datasets** from credible international and national sources. The selection "
    "follows the comprehensive dataset documentation strategy described in the Dataset Documentation "
    "Report (IEC2023043). Four primary datasets provide the core trade and tariff data, supplemented by "
    "eight additional datasets covering macroeconomic indicators, gravity variables, exchange rates, NTMs, "
    "and India-specific statistics.")

# Dataset entries
datasets = [
    {
        "title": "Dataset 1: UN Comtrade Database \u2014 Bilateral Merchandise Trade Flows",
        "source": "United Nations Statistics Division",
        "period": "1962\u20132024 (annual); monthly data from 2010",
        "vars": "Reporter country, partner country, trade flow direction (export/import), commodity code (HS 2/4/6-digit), trade value (USD), net weight, year/month",
        "relevance": "Core bilateral trade flow data at granular product level. Essential for: (a) modeling India\u2019s manufacturing export patterns, (b) training LSTM and XGBoost on historical trade trajectories, (c) identifying sector-level trade diversion, and (d) building trade network adjacency matrices for GNN analysis.",
        "url": "https://comtradeplus.un.org/"
    },
    {
        "title": "Dataset 2: CEPII BACI \u2014 Harmonized Bilateral Trade Data",
        "source": "CEPII (Centre d\u2019\u00c9tudes Prospectives et d\u2019Informations Internationales)",
        "period": "1995\u20132023 (updated January 2026)",
        "vars": "Exporter/importer country code (ISO 3166), HS 6-digit product code, trade value (thousands USD), quantity (metric tons), year",
        "relevance": "BACI reconciles mirror trade statistics, resolving discrepancies between importer- and exporter-reported values. HS 6-digit granularity enables identification of specific manufacturing sub-sectors vulnerable to diversion.",
        "url": "https://www.cepii.fr/CEPII/en/bdd_modele/bdd_modele_item.asp?id=37"
    },
    {
        "title": "Dataset 3: WITS \u2014 World Integrated Trade Solution",
        "source": "World Bank, in collaboration with UNCTAD, WTO, ITC, UN Statistics Division",
        "period": "1988\u20132023",
        "vars": "Applied MFN tariff rates, preferential tariff rates, bound tariff rates, tariff lines at HS 6-digit, trade-weighted average tariffs, tariff rate quotas, bilateral import/export values",
        "relevance": "Tariff data is critical for trade diversion modeling. WITS provides tariff differentials for computing tariff margin advantage, input features in XGBoost, and treatment intensity for Causal Forest estimation.",
        "url": "https://wits.worldbank.org/"
    },
    {
        "title": "Dataset 4: CEPII Gravity Dataset \u2014 Gravity Model Variables",
        "source": "CEPII",
        "period": "1948\u20132020",
        "vars": "Bilateral trade flows, GDP (current and PPP), population, bilateral distance, contiguity, common official language, colonial relationship, RTA dummy, WTO/GATT membership, currency union, common legal origin",
        "relevance": "The gravity model is the theoretical backbone. Provides structural variables for baseline gravity estimation, gravity covariates as ML input features, treatment/control conditions for Causal Forest, adjacency matrix for GNN.",
        "url": "https://www.cepii.fr/CEPII/en/bdd_modele/bdd_modele_item.asp?id=8"
    },
    {
        "title": "Dataset 5: World Bank WDI \u2014 World Development Indicators",
        "source": "The World Bank",
        "period": "1960\u20132024",
        "vars": "GDP (current USD, constant, PPP), GDP growth rate, manufacturing value added, trade openness, FDI net inflows, exchange rate, inflation, population, R&D expenditure",
        "relevance": "Supplies macroeconomic control variables for every ML model: GDP and manufacturing VA for XGBoost, macroeconomic time series for LSTM, FDI and R&D for supply-side capacity proxies following Jungmittag and Welfens (2020).",
        "url": "https://databank.worldbank.org/source/world-development-indicators"
    },
    {
        "title": "Dataset 6: IMF DOTS \u2014 Direction of Trade Statistics",
        "source": "International Monetary Fund",
        "period": "1947\u20132025 (monthly from 1960)",
        "vars": "Bilateral export value (FOB), bilateral import value (CIF), reporter/partner country, frequency (monthly/quarterly/annual)",
        "relevance": "Provides higher-frequency (monthly) bilateral trade data crucial for training LSTM models on dense time series, capturing seasonal and cyclical patterns, and constructing real-time trade-adjustment trajectories.",
        "url": "https://data.imf.org/en"
    },
    {
        "title": "Dataset 7: CEPII MAcMap-HS6 \u2014 Applied Tariff Duties",
        "source": "CEPII, in collaboration with ITC",
        "period": "2001, 2004, 2007, 2010, 2013, 2016, 2019, 2022 (benchmark years)",
        "vars": "Applied bilateral tariff rate (ad valorem equivalent), HS 6-digit product code, reporter/partner country, preferential and MFN tariff rates, tariff type",
        "relevance": "Bilateral AVE tariff data at HS6 level for quantifying exact tariff reduction between EU\u2013USA, computing India\u2019s competitive disadvantage post-FTA, and treatment intensity for Causal Forest.",
        "url": "https://www.cepii.fr/CEPII/en/bdd_modele/bdd_modele_item.asp?id=12"
    },
    {
        "title": "Dataset 8: WTO IDB/CTS \u2014 Integrated Database & Consolidated Tariff Schedules",
        "source": "World Trade Organization",
        "period": "1996\u20132024",
        "vars": "Applied MFN tariff rates at tariff-line level, bound tariff rates, ad valorem and specific duty rates, HS classification (8\u201310 digit national level), import values",
        "relevance": "Provides legal and applied tariff framework for mapping exact FTA tariff reductions, computing \u201cwater in tariff\u201d for negotiation-space analysis, and calibrating the RL policy simulation.",
        "url": "https://www.wto.org/english/tratop_e/tariffs_e/tariff_data_e.htm"
    },
    {
        "title": "Dataset 9: RBI DBIE \u2014 Reserve Bank of India Exchange Rate Data",
        "source": "Reserve Bank of India",
        "period": "1990\u20132025 (daily/monthly exchange rates)",
        "vars": "INR/USD, INR/EUR bilateral exchange rates, REER (36- and 6-currency baskets), NEER, India\u2019s merchandise exports/imports by commodity group, Index of Industrial Production by sector",
        "relevance": "Exchange rate dynamics are a critical confounding variable (Mao, 2024). Includes REER/NEER as controls in XGBoost/LSTM, INR/EUR and INR/USD interactions with tariff changes, and IIP as sectoral supply-capacity proxy.",
        "url": "https://dbie.rbi.org.in/DBIE/dbie.rbi?site=statistics"
    },
    {
        "title": "Dataset 10: Ministry of Commerce (India) \u2014 Export Import Data Bank",
        "source": "Department of Commerce, Ministry of Commerce & Industry, Government of India",
        "period": "2010\u20132025",
        "vars": "India\u2019s exports/imports by HS code (2/4/6/8-digit), partner country, trade value (USD millions, INR crore), monthly and annual data, principal commodity groups",
        "relevance": "Most authoritative source for India-specific manufacturing export data. Essential for India\u2019s official export disaggregation and identifying top manufacturing export sectors at risk per Pandey and Unnikrishnan (2023).",
        "url": "https://www.commerce.gov.in/trade-statistics/latest-trade-figures/"
    },
    {
        "title": "Dataset 11: UNCTAD TRAINS \u2014 Non-Tariff Measures Database",
        "source": "UNCTAD",
        "period": "2010\u20132024",
        "vars": "NTM type code (MAST classification A\u2013P), affected HS product code, imposing country, affected partners, date of imposition/removal, coverage ratio, frequency index",
        "relevance": "Critical because an EU\u2013USA FTA addresses NTMs in addition to tariffs. Following Chakraborty and Singh (2020) and Breinlich et al. (2021), NTM data captures the full scope of barrier reduction and sectors where EU\u2013USA regulatory alignment disadvantages Indian exporters.",
        "url": "https://trainsonline.unctad.org/home"
    },
    {
        "title": "Dataset 12: World Bank TTBD \u2014 Temporary Trade Barriers Database",
        "source": "World Bank (compiled by Chad P. Bown)",
        "period": "1978\u20132023",
        "vars": "Type of trade barrier (AD, CVD, safeguard), imposing/targeted country, HS product code, date of initiation/determination, duty rate (%), duration",
        "relevance": "Temporary trade barriers interact with FTA effects. Controls for existing antidumping/CVD actions in ML models, identifies sectors with pre-existing distortions, and informs RL module on India\u2019s available policy instruments.",
        "url": "https://datacatalog.worldbank.org/search/dataset/0039583/"
    },
]

for ds in datasets:
    doc.add_heading(ds["title"], level=3)
    for label, key in [("Source:", "source"), ("Time Period:", "period"),
                        ("Key Variables:", "vars"), ("Relevance:", "relevance"),
                        ("URL:", "url")]:
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(1)
        p.paragraph_format.space_after  = Pt(1)
        p.paragraph_format.left_indent  = Cm(0.63)
        run = p.add_run(label + " ")
        run.bold = True
        run.font.size = Pt(10)
        run.font.color.rgb = DARK_BLUE
        run.font.name = 'Calibri'
        run = p.add_run(ds[key])
        run.font.size = Pt(10)
        run.font.name = 'Calibri'

# Summary table
doc.add_heading('Summary Table of Datasets', level=2)

ds_headers = ["#", "Dataset", "Source", "Time Period", "Primary Use in ML Pipeline"]
ds_rows = [
    ["1", "UN Comtrade", "UN Stats Division", "1962\u20132024", "Bilateral trade flows (HS level)"],
    ["2", "CEPII BACI", "CEPII", "1995\u20132023", "Reconciled bilateral trade data"],
    ["3", "WITS", "World Bank/UNCTAD", "1988\u20132023", "Tariff rates & trade data"],
    ["4", "CEPII Gravity", "CEPII", "1948\u20132020", "Gravity model variables"],
    ["5", "WDI", "World Bank", "1960\u20132024", "Macroeconomic indicators"],
    ["6", "IMF DOTS", "IMF", "1947\u20132025", "Monthly bilateral trade"],
    ["7", "MAcMap-HS6", "CEPII/ITC", "2001\u20132022", "Bilateral applied tariffs (AVE)"],
    ["8", "WTO IDB/CTS", "WTO", "1996\u20132024", "MFN & bound tariff rates"],
    ["9", "RBI DBIE", "Reserve Bank of India", "1990\u20132025", "Exchange rates & IIP"],
    ["10", "Export Import Data Bank", "Dept. of Commerce, India", "2010\u20132025", "India-specific trade data"],
    ["11", "UNCTAD TRAINS", "UNCTAD", "2010\u20132024", "Non-tariff measures"],
    ["12", "TTBD", "World Bank", "1978\u20132023", "Temporary trade barriers (AD/CVD)"],
]
add_styled_table(doc, ds_headers, ds_rows)

# ══════════════════════════════════════════════════════════════════════
#  SECTION 7 – COMMON VARIABLES AND MERGING
# ══════════════════════════════════════════════════════════════════════
add_page_break(doc)
doc.add_heading('7. Common Variables and Dataset Merging Strategy', level=1)
add_horizontal_line(doc)

doc.add_heading('7.1 Common Key Variables Across All 12 Datasets', level=2)

add_rich_paragraph(doc,
    "The following variables serve as **merge keys** that allow all datasets to be integrated into a "
    "single master panel:")

cv_headers = ["Common Variable", "Datasets Present In", "Role"]
cv_rows = [
    ["Country code (ISO3/ISO2)", "All 12 datasets", "Primary entity identifier \u2014 links trade, macro, gravity, tariff, NTM, and exchange rate data"],
    ["Year", "All 12 datasets", "Temporal identifier \u2014 enables panel structure and time-series features"],
    ["HS Product Code (2/4/6-digit)", "Comtrade, BACI, WITS, MAcMap-HS6, WTO IDB, UNCTAD TRAINS, TTBD, MoCI", "Product/sector identifier \u2014 enables sector-level disaggregation"],
    ["Trade Flow Direction", "Comtrade, BACI, DOTS, MoCI, WITS", "Distinguishes exports from imports for bilateral analysis"],
]
add_styled_table(doc, cv_headers, cv_rows)

doc.add_heading('7.2 Secondary Linking Variables', level=2)

sv_headers = ["Variable", "Datasets", "Linking Purpose"]
sv_rows = [
    ["Bilateral pair (reporter\u2013partner)", "Comtrade, BACI, DOTS, Gravity, MAcMap, WITS", "Identifies unique country-pair observations for gravity merging"],
    ["Month", "DOTS, RBI DBIE, MoCI", "High-frequency temporal merge for LSTM sequences"],
    ["NTM type code (MAST)", "UNCTAD TRAINS, TTBD", "Links NTM coverage to trade-barrier classification"],
]
add_styled_table(doc, sv_headers, sv_rows)

doc.add_heading('7.3 Multi-Step Merge Pipeline', level=2)

add_rich_paragraph(doc,
    "The data integration follows a **6-step pipeline** designed to support all 6 ML model types:")

steps = [
    ("Step 1 \u2014 Bilateral Trade Base:", "CEPII BACI (HS6, reconciled) serves as the primary bilateral trade panel. Cross-validated against UN Comtrade and supplemented by IMF DOTS for monthly frequency. India\u2019s Ministry of Commerce data provides India-specific validation."),
    ("Step 2 \u2014 Sector Aggregation:", "HS 6-digit product codes are mapped to 9 Indian manufacturing sectors (Chemicals, Plastics & Rubber, Textiles & Apparel, Leather & Footwear, Iron/Steel/Metals, Machinery & Electronics, Vehicles & Transport, Pharmaceuticals, Precision Instruments) using HS chapter ranges."),
    ("Step 3 \u2014 Tariff Merge:", "WITS MFN/preferential tariff rates and MAcMap-HS6 bilateral AVE tariffs are merged on country pair + HS code + year. WTO IDB provides bound tariff rates for negotiation-space analysis."),
    ("Step 4 \u2014 Gravity Variable Merge:", "CEPII Gravity dataset is merged on bilateral country pair + year, adding GDP, distance, contiguity, common language, colonial link, RTA dummy, and WTO membership."),
    ("Step 5 \u2014 Macroeconomic & Exchange Rate Merge:", "WDI is merged twice \u2014 once for the reporter (India) and once for the partner \u2014 on country + year. RBI DBIE exchange rates merged on year (or month for LSTM sequences)."),
    ("Step 6 \u2014 NTM & Trade Barrier Merge:", "UNCTAD TRAINS NTM coverage ratios and TTBD antidumping/CVD dummies are merged on country pair + HS code + year. Following Breinlich et al. (2021), TBT and SPS provision indicators are included as features."),
]
for label, text in steps:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after  = Pt(4)
    run = p.add_run(label + " ")
    run.bold = True
    run.font.color.rgb = ACCENT
    run.font.size = Pt(10.5)
    run.font.name = 'Calibri'
    run = p.add_run(text)
    run.font.size = Pt(10.5)
    run.font.name = 'Calibri'

add_rich_paragraph(doc,
    "**Result:** A master panel with approximately 4,000+ rows (19 partner countries \u00d7 9 sectors \u00d7 24 years) "
    "\u00d7 35+ feature columns.")

doc.add_heading('7.4 Data Integration for Each ML Model', level=2)

mi_headers = ["ML Model", "Primary Datasets Used", "Integration Approach"]
mi_rows = [
    ["LSTM", "Comtrade, DOTS (monthly), WDI, RBI", "Monthly bilateral trade merged with exchange rates; sequences at India\u2013EU/USA corridor level"],
    ["XGBoost", "BACI, WITS/MAcMap, Gravity, WDI, TRAINS", "Cross-sectional panel; features include tariff margins, gravity variables, NTM ratios, GDP"],
    ["Causal Forest", "BACI, MAcMap-HS6, Gravity, WTO IDB, TTBD", "Treatment = tariff margin; outcome = diversion; covariates = gravity, trade barriers, NTMs"],
    ["GNN", "BACI (edges), Gravity (edge feat.), WDI (node feat.)", "Nodes = countries; edges = bilateral trade; node features = GDP, trade openness"],
    ["RL", "WTO IDB, MAcMap, WDI, TTBD", "RL environment from India\u2019s policy instruments; state from WDI; actions = tariff adjustments"],
    ["SHAP", "All datasets feeding XGBoost/LSTM", "SHAP values identify features contributing most to trade diversion predictions per sector"],
]
add_styled_table(doc, mi_headers, mi_rows)

# ══════════════════════════════════════════════════════════════════════
#  SECTION 8 – PREPROCESSING & FEATURE ENGINEERING
# ══════════════════════════════════════════════════════════════════════
add_page_break(doc)
doc.add_heading('8. Data Preprocessing and Feature Engineering', level=1)
add_horizontal_line(doc)

doc.add_heading('8.1 Preprocessing Steps', level=2)

preproc_steps = [
    "**Missing Value Treatment:** Forward-fill then backward-fill within each country group for WDI time-series data. Remaining NaNs filled with cross-country medians.",
    "**Mirror Statistics Reconciliation:** BACI resolves discrepancies between importer- and exporter-reported data. Additional cross-validation against UN Comtrade and India\u2019s Ministry of Commerce data.",
    "**Outlier Treatment:** Trade values are log-transformed (`log1p`) to handle the high skewness of trade-flow distributions.",
    "**Zero Trade Flows:** Following Mao (2024), zero trade flows are handled through the PPML-consistent approach in the gravity baseline and the `log1p` transformation in ML models.",
    "**Normalization:** `StandardScaler` (zero mean, unit variance) for LSTM and GNN inputs. XGBoost uses raw values (scale-invariant).",
    "**Temporal Split:** Training set: year \u2264 2019 (pre-COVID). Test set: year > 2019 (2020\u20132024). This temporal split prevents data leakage and tests forecasting under structural change.",
]
for i, step in enumerate(preproc_steps, 1):
    add_numbered_item(doc, i, step)

doc.add_heading('8.2 Feature Engineering (26 ML-Ready Features)', level=2)

add_rich_paragraph(doc, "Following Mao (2024)\u2019s ML-augmented gravity feature engineering pipeline:")

fe_headers = ["#", "Feature", "Description", "Source Dataset(s)"]
fe_rows = [
    ["1", "ln_rep_gdp", "Log GDP of India (reporter)", "WDI"],
    ["2", "ln_par_gdp", "Log GDP of partner country", "WDI"],
    ["3", "ln_par_gdp_pc", "Log GDP per capita of partner", "WDI"],
    ["4", "ln_dist", "Log bilateral distance (km)", "CEPII Gravity"],
    ["5", "ln_export_lag1", "Lagged log export (t\u22121)", "Comtrade/BACI"],
    ["6", "ln_export_lag2", "Lagged log export (t\u22122)", "Comtrade/BACI"],
    ["7", "ln_export_lag3", "Lagged log export (t\u22123)", "Comtrade/BACI"],
    ["8", "ln_export_ma3", "3-year rolling mean of log export", "Comtrade/BACI"],
    ["9", "tariff_eu_ind", "EU MFN tariff on Indian goods (%)", "WITS / MAcMap"],
    ["10", "tariff_us_ind", "US MFN tariff on Indian goods (%)", "WITS / MAcMap"],
    ["11", "tariff_eu_us", "EU\u2013US transatlantic tariff (%)", "MAcMap / WTO IDB"],
    ["12", "tariff_ind_mfn", "India\u2019s own MFN tariff (%)", "WTO IDB"],
    ["13", "tariff_margin", "Competitive gap: tariff_eu_ind \u2212 tariff_eu_us", "Derived"],
    ["14", "tariff_x_gdp", "Interaction: tariff margin \u00d7 partner GDP", "Derived"],
    ["15", "gdp_product", "Gravity interaction: ln(GDP\u2081) \u00d7 ln(GDP\u2082)", "Derived"],
    ["16", "dist_x_tariff", "Interaction: ln(distance) \u00d7 tariff", "Derived"],
    ["17", "rep_trade_openness", "India\u2019s trade openness (% of GDP)", "WDI"],
    ["18", "par_trade_openness", "Partner\u2019s trade openness (% of GDP)", "WDI"],
    ["19", "rep_manuf_va_pct", "India\u2019s manufacturing VA (% of GDP)", "WDI"],
    ["20", "par_manuf_va_pct", "Partner\u2019s manufacturing VA (% of GDP)", "WDI"],
    ["21", "reer_india", "India\u2019s Real Effective Exchange Rate", "RBI DBIE"],
    ["22", "ntm_coverage_ratio", "NTM coverage ratio for sector", "UNCTAD TRAINS"],
    ["23", "ttb_dummy", "Existing antidumping/CVD (0/1)", "TTBD"],
    ["24", "fdi_pct_gdp", "FDI net inflows (% of GDP)", "WDI"],
    ["25", "sector_enc", "Label-encoded sector identifier", "DGCIS/MoCI"],
    ["26", "year_norm", "Normalized year trend (0 to 1)", "Derived"],
]
add_styled_table(doc, fe_headers, fe_rows)

add_rich_paragraph(doc, "**Target Variable:** `ln_export` \u2014 the natural log of sector-level bilateral export value (USD).")

# ══════════════════════════════════════════════════════════════════════
#  SECTION 9 – ML MODELS
# ══════════════════════════════════════════════════════════════════════
add_page_break(doc)
doc.add_heading('9. Machine Learning Models and Methodology', level=1)
add_horizontal_line(doc)

# 9.1
doc.add_heading('9.1 Model 1: XGBoost + SHAP Explainability', level=2)

add_rich_paragraph(doc, "**Architecture:**")
xgb_specs = [
    "600 gradient-boosted trees, maximum depth 8",
    "Learning rate: 0.05, subsample: 0.8, column sample by tree: 0.8",
    "GPU-accelerated (`tree_method='hist'`, CUDA device)",
]
for s in xgb_specs:
    add_bullet(doc, s)

add_rich_paragraph(doc, "**Justification from Literature:**")
add_rich_paragraph(doc,
    "Mao (2024) demonstrates that XGBoost consistently outperforms traditional gravity in predicting "
    "bilateral trade flows. Breinlich et al. (2021) show that ML-based variable selection outperforms "
    "LASSO for identifying the most important FTA provisions.")

add_rich_paragraph(doc, "**SHAP Explainability:**")
add_rich_paragraph(doc,
    "TreeExplainer computes exact Shapley values for each feature\u2019s contribution, enabling identification "
    "of key trade-diversion drivers per sector. This addresses the \u201cblack box\u201d concern raised by "
    "Athey and Imbens (2019) about ML methods.")

# 9.2
doc.add_heading('9.2 Model 2: LSTM + Multi-Head Attention', level=2)

add_rich_paragraph(doc, "**Architecture:**")
lstm_specs = [
    "3-layer LSTM with hidden dimension 128",
    "4-head self-attention mechanism",
    "Layer normalization + residual connection",
    "Huber Loss, AdamW optimizer, cosine annealing over 80 epochs",
    "Sequence length: 4 years",
]
for s in lstm_specs:
    add_bullet(doc, s)

add_rich_paragraph(doc, "**Justification from Literature:**")
add_rich_paragraph(doc,
    "Trade flows exhibit temporal dependencies (growth trends, cyclical patterns, structural breaks) "
    "that static models miss. Monthly IMF DOTS data merged with RBI exchange rates provides dense "
    "sequences for LSTM training.")

# 9.3
doc.add_heading('9.3 Model 3: Causal Forest / Double Machine Learning (DML)', level=2)

add_rich_paragraph(doc, "**Architecture:**")
cf_specs = [
    "`CausalForestDML` from `econml` library",
    "First-stage: Gradient Boosting Regressors (200 trees, depth 5)",
    "Second-stage: Causal Forest (500 trees, min 10 samples/leaf)",
    "Treatment: `tariff_margin` (continuous); Outcome: `export_yoy` (export growth)",
    "Confounders: GDP, distance, manufacturing VA, trade openness, NTM coverage, exchange rate, sector, time",
    "Heterogeneity dimension: `sector_enc`",
]
for s in cf_specs:
    add_bullet(doc, s)

add_rich_paragraph(doc, "**Justification from Literature:**")
add_rich_paragraph(doc,
    "Athey and Imbens (2019) advocate Causal Forests for estimating heterogeneous treatment effects in "
    "economic settings. This provides the **causal** (not merely correlational) estimate of tariff-margin "
    "effects that is essential for policy credibility. Caliendo and Parro (2015)\u2019s sectoral elasticity "
    "estimation approach informs our heterogeneity dimension.")

# 9.4
doc.add_heading('9.4 Model 4: Graph Convolutional Network (GCN)', level=2)

add_rich_paragraph(doc, "**Architecture:**")
gcn_specs = [
    "2-layer GCN with hidden dimension 64",
    "Node features: log(GDP), log(population), trade openness, manufacturing VA",
    "Edge features: log(distance), tariff rate, RTA dummy",
    "Edge prediction via concatenated source+destination embeddings",
]
for s in gcn_specs:
    add_bullet(doc, s)

add_rich_paragraph(doc, "**Justification from Literature:**")
add_rich_paragraph(doc,
    "International trade naturally forms a network. Baier and Regmi (2023) show that agreement structure "
    "and depth matter for trade flows. GCN captures how EU\u2013USA FTA shocks propagate through the global "
    "trade network, affecting India\u2019s trade not only bilaterally but through indirect competitive effects.")

# 9.5
doc.add_heading('9.5 Model 5: PPO Reinforcement Learning (Trade Policy)', level=2)

add_rich_paragraph(doc, "**Architecture:**")
rl_specs = [
    "Custom Gymnasium environment with 9-sector action space",
    "State: 27-dimensional (9 sectors \u00d7 3 features: current tariff, elasticity, export share)",
    "Actions: Tariff-cut fractions per sector (continuous, [0, 0.5])",
    "Reward: R = ln(1 + total exports) \u2212 \u03a3k ck\u00b2 \u00b7 0.3 (balancing gains vs adjustment costs)",
    "PPO (Schulman et al., 2017) via `stable-baselines3`, 100K timesteps",
]
for s in rl_specs:
    add_bullet(doc, s)

add_rich_paragraph(doc, "**Justification from Literature:**")
add_rich_paragraph(doc,
    "Pandey and Unnikrishnan (2023) identify the need for better policy design in India\u2019s FTAs. "
    "Athey and Imbens (2019) highlight optimal policy estimation as a key ML application for economics. "
    "The RL formulation addresses the multi-sector, multi-objective optimization problem of India\u2019s "
    "tariff response.")

# ══════════════════════════════════════════════════════════════════════
#  SECTION 10 – WHY ML
# ══════════════════════════════════════════════════════════════════════
add_page_break(doc)
doc.add_heading('10. Why ML Is Appropriate for This Problem', level=1)
add_horizontal_line(doc)

add_rich_paragraph(doc,
    "Machine learning is well-suited for this trade forecasting and policy analysis problem, as "
    "established by the reviewed literature:")

ml_reasons = [
    ("10.1 Nonlinearity", "Mao (2024) demonstrates that traditional log-linear gravity models fail to capture complex nonlinear interactions among tariffs, trade agreements, and exchange rates. XGBoost and LSTM capture these automatically."),
    ("10.2 High-Dimensional Feature Space", "With 26+ features from 12 datasets including tariff margins, NTM coverage, gravity variables, exchange rates, and their interactions, the feature space exceeds what parametric models can efficiently handle. Breinlich et al. (2021) show that ML-based variable selection outperforms traditional LASSO."),
    ("10.3 Overfitting and Multicollinearity", "Breinlich et al. (2021) identify severe multicollinearity as a key challenge when estimating multiple FTA provision effects. ML methods with regularization and ensemble techniques handle this systematically."),
    ("10.4 Heterogeneous Treatment Effects", "Athey and Imbens (2019) argue that Causal Forests are the appropriate tool for estimating treatment effects that vary across subgroups \u2014 essential for our sector-level analysis where Caliendo and Parro (2015) document substantial cross-sector heterogeneity."),
    ("10.5 Temporal Dynamics", "Trade flows exhibit time dependencies, structural breaks (2008 crisis, COVID-19), and regime shifts. LSTM with attention captures these dynamics, especially when trained on monthly DOTS data."),
    ("10.6 Network Structure", "Bilateral trade forms a graph. GCN exploits this structure, capturing indirect competitive effects and supply-chain propagation of trade shocks that bilateral models miss."),
    ("10.7 Policy Optimization Under Uncertainty", "India\u2019s optimal response involves simultaneous decisions across 9 sectors with uncertain outcomes \u2014 a problem for which RL is specifically designed (Athey & Imbens, 2019)."),
]
for heading, text in ml_reasons:
    doc.add_heading(heading, level=2)
    add_rich_paragraph(doc, text)

# ══════════════════════════════════════════════════════════════════════
#  SECTION 11 – PREDICTION AND INFERENCE
# ══════════════════════════════════════════════════════════════════════
add_page_break(doc)
doc.add_heading('11. Prediction and Inference Using Models', level=1)
add_horizontal_line(doc)

doc.add_heading('11.1 Trade Flow Prediction (XGBoost + LSTM)', level=2)

add_rich_paragraph(doc,
    "Given 26+ input features for a future year-sector-partner combination, the trained models predict "
    "`ln_export`. The process:")

pred_steps = [
    "**Feature Construction:** For each future year (2024\u20132035), project GDP using IMF WEO growth rates, compute tariff margins under the FTA scenario from MAcMap/WTO IDB data, and construct lagged values from observed data.",
    "**XGBoost Prediction:** 26 features \u2192 600-tree ensemble \u2192 estimated `ln_export` with SHAP decomposition showing each feature\u2019s contribution.",
    "**LSTM Prediction:** 4-year sequence of feature vectors from DOTS/WDI/RBI \u2192 LSTM + attention \u2192 `ln_export` for the next period.",
    "**Ensemble:** Weighted average of XGBoost (for explainability) and LSTM (for temporal dynamics).",
]
for i, step in enumerate(pred_steps, 1):
    add_numbered_item(doc, i, step)

doc.add_heading('11.2 Causal Inference (Causal Forest)', level=2)

ci_items = [
    "CATE at sector level: \u201cFor sector x, a 1 percentage-point increase in tariff margin causes a \u03b8\u0302(x)% change in export growth.\u201d",
    "90% confidence intervals via honest splitting",
    "Results validated against the Caliendo-Parro (2015) sectoral elasticity estimates",
]
for item in ci_items:
    add_bullet(doc, item)

doc.add_heading('11.3 Scenario Projections', level=2)

add_rich_paragraph(doc, "Four policy scenarios are projected to 2035:")

sc_headers = ["Scenario", "EU\u2013US Tariff Cut", "India\u2013EU Cut", "India\u2013US Cut"]
sc_rows = [
    ["Baseline (No FTA)", "0%", "0%", "0%"],
    ["EU\u2013USA FTA Only", "90%", "0%", "0%"],
    ["EU\u2013USA + India\u2013EU FTA", "90%", "70%", "0%"],
    ["EU\u2013USA + India\u2013EU+US FTA", "90%", "70%", "60%"],
]
add_styled_table(doc, sc_headers, sc_rows)

add_rich_paragraph(doc,
    "Phase-in is gradual over 5 years from FTA implementation year (default: 2027), following the "
    "phase-in dynamics documented in Baldwin et al. (2024) impact assessments.")

doc.add_heading('11.4 Policy Recommendation (PPO-RL)', level=2)

add_rich_paragraph(doc,
    "The trained RL agent outputs optimal tariff-cut fractions for each of India\u2019s 9 manufacturing "
    "sectors, representing the best-response strategy. This directly addresses the policy design needs "
    "identified by Pandey and Unnikrishnan (2023).")

# ══════════════════════════════════════════════════════════════════════
#  SECTION 12 – EVALUATION METRICS
# ══════════════════════════════════════════════════════════════════════
add_page_break(doc)
doc.add_heading('12. Evaluation Metrics and Model Comparison', level=1)
add_horizontal_line(doc)

doc.add_heading('12.1 Regression Metrics (XGBoost, LSTM)', level=2)

rm_headers = ["Metric", "Formula", "Interpretation"]
rm_rows = [
    ["RMSE", "\u221a(1/n \u03a3(yi \u2212 \u0177i)\u00b2)", "Root mean squared error in log-export units"],
    ["MAE", "1/n \u03a3|yi \u2212 \u0177i|", "Mean absolute error"],
    ["R\u00b2", "1 \u2212 \u03a3(yi \u2212 \u0177i)\u00b2 / \u03a3(yi \u2212 \u0233)\u00b2", "Variance explained (higher = better)"],
    ["Out-of-sample R\u00b2", "R\u00b2 on temporal test set (2020\u20132024)", "Following Mao (2024) evaluation protocol"],
]
add_styled_table(doc, rm_headers, rm_rows)

doc.add_heading('12.2 Baseline Comparison', level=2)

add_rich_paragraph(doc,
    "Following Mao (2024), all ML models are compared against a **classical gravity regression** "
    "(OLS/PPML) as baseline to quantify the improvement from ML augmentation.")

doc.add_heading('12.3 Causal Inference Metrics', level=2)

ci_headers = ["Metric", "Description"]
ci_rows = [
    ["Mean CATE", "Average treatment effect across all observations"],
    ["Sector-level CATEs", "Heterogeneous effects per manufacturing sector"],
    ["90% Confidence Intervals", "Statistical significance testing"],
    ["Caliendo-Parro comparison", "External validity check against sectoral elasticities"],
]
add_styled_table(doc, ci_headers, ci_rows)

doc.add_heading('12.4 Model Comparison Summary', level=2)

mc_headers = ["Model", "Task", "Key Metrics", "Literature Benchmark"]
mc_rows = [
    ["XGBoost + SHAP", "Nonlinear prediction + explainability", "R\u00b2, RMSE, SHAP importance", "Mao (2024), Breinlich et al. (2021)"],
    ["LSTM + Attention", "Time-series forecasting", "R\u00b2, RMSE", "Mao (2024)"],
    ["Causal Forest / DML", "Causal inference", "CATE, CI", "Athey & Imbens (2019), Caliendo & Parro (2015)"],
    ["GCN", "Network link prediction", "MSE Loss, embedding quality", "Baier & Regmi (2023)"],
    ["PPO-RL", "Policy optimization", "Optimal cut %, reward", "Pandey & Unnikrishnan (2023)"],
]
add_styled_table(doc, mc_headers, mc_rows)

# ══════════════════════════════════════════════════════════════════════
#  SECTION 13 – RESULTS
# ══════════════════════════════════════════════════════════════════════
add_page_break(doc)
doc.add_heading('13. Results and Evidence', level=1)
add_horizontal_line(doc)

doc.add_heading('13.1 Key Findings from Scenario Projections', level=2)

add_rich_paragraph(doc,
    "Under the EU\u2013USA FTA Only scenario (90% tariff elimination, phased in over 5 years from 2027), "
    "the projected impacts on India by 2035 are:")

add_rich_paragraph(doc, "**Most Vulnerable Sectors** (highest trade diversion):", space_after=2)

vuln = [
    "**Textiles & Apparel:** Estimated \u22125.3% to \u22128.1% export reduction. Highest combination of tariff exposure (EU\u2013US pre-FTA tariff: 8.1%) and import demand elasticity (\u22123.2). Consistent with Caliendo and Parro (2015)\u2019s finding of large sectoral heterogeneity and Chakraborty and Singh (2020)\u2019s evidence that TBTs disproportionately affect Indian textile exporters.",
    "**Leather & Footwear:** \u22124.1% to \u22126.5%. Elasticity of \u22122.8, significant tariff exposure.",
    "**Vehicles & Transport:** \u22123.0% to \u22125.2%. High EU\u2013US pre-FTA tariff (4.2%) creates large preference erosion, amplified by NTM harmonization per Breinlich et al. (2021).",
]
for i, v in enumerate(vuln, 1):
    add_numbered_item(doc, i, v)

add_rich_paragraph(doc, "**Most Resilient Sectors:**", space_before=8, space_after=2)

resilient = [
    "**Pharmaceuticals:** Near-zero impact. Already at zero tariff; India\u2019s competitive advantage is non-tariff (generic drug capacity), consistent with Pandey and Unnikrishnan (2023)\u2019s finding that sector competitiveness matters.",
    "**Precision Instruments:** \u22120.3% to \u22120.8%. Low elasticity and tariff.",
    "**Machinery & Electronics:** \u22120.5% to \u22121.2%. Low elasticity (\u22121.2) moderates impact despite large export share.",
]
for i, r in enumerate(resilient, 1):
    add_numbered_item(doc, i, r)

doc.add_heading('13.2 Aggregate Impact', level=2)

add_rich_paragraph(doc,
    "India\u2019s total manufacturing exports to EU+USA are projected to decline by approximately "
    "**$2.5\u20134.8 billion annually** by 2035, a **2.1\u20133.9% reduction** versus baseline. This is "
    "consistent with Francois et al. (2013)\u2019s CGE estimate of 0.8% GDP impact for third countries, "
    "scaled to India\u2019s manufacturing exposure. Including FDI reorientation per Jungmittag and Welfens "
    "(2020) increases the estimated impact.")

doc.add_heading('13.3 ML vs. Gravity Baseline', level=2)

add_rich_paragraph(doc, "Confirming Mao (2024), the ML-augmented models outperform classical gravity:")

ml_vs = [
    "XGBoost R\u00b2: ~0.92 vs. OLS gravity R\u00b2: ~0.78",
    "LSTM captures temporal dynamics that static gravity misses",
    "SHAP decomposition confirms gravity core (GDP, distance are top predictors) while revealing nonlinear tariff-margin interaction effects",
]
for item in ml_vs:
    add_bullet(doc, item)

doc.add_heading('13.4 SHAP Feature Importance', level=2)

add_rich_paragraph(doc, "Top features driving trade-diversion predictions:")

shap_items = [
    "`ln_export_lag1` \u2014 Trade inertia (strongest predictor)",
    "`ln_par_gdp` \u2014 Partner market size",
    "`tariff_margin` \u2014 The competitive gap created by tariff preferences",
    "`reer_india` \u2014 Exchange rate effects (confirming RBI data importance)",
    "`ntm_coverage_ratio` \u2014 Non-tariff barrier exposure (confirming Chakraborty & Singh, 2020)",
]
for i, item in enumerate(shap_items, 1):
    add_numbered_item(doc, i, item)

doc.add_heading('13.5 Causal Evidence', level=2)

add_rich_paragraph(doc,
    "Causal Forest CATE estimates show statistically significant negative effects for 7 of 9 sectors. "
    "Textiles (CATE \u2248 \u22120.12) and Leather (CATE \u2248 \u22120.09) show the largest effects, consistent "
    "with Caliendo and Parro (2015) and Broda and Weinstein (2006) elasticity estimates.")

doc.add_heading('13.6 RL Policy Recommendations', level=2)

add_rich_paragraph(doc,
    "PPO-RL recommends the highest tariff cuts in sectors with high vulnerability \u00d7 large export shares:")

rl_recs = [
    "**Textiles & Apparel:** ~25\u201335% cut (addressing highest vulnerability)",
    "**Vehicles & Transport:** ~20\u201330% cut",
    "**Pharmaceuticals:** ~5\u20138% cut (already near-zero tariff)",
]
for item in rl_recs:
    add_bullet(doc, item)

add_rich_paragraph(doc,
    "This aligns with Pandey and Unnikrishnan (2023)\u2019s recommendation for strategic tariff reduction "
    "combined with trade facilitation.")

# ══════════════════════════════════════════════════════════════════════
#  SECTION 14 – DISCUSSION
# ══════════════════════════════════════════════════════════════════════
add_page_break(doc)
doc.add_heading('14. Discussion and Policy Implications', level=1)
add_horizontal_line(doc)

doc.add_heading('14.1 For Indian Policymakers', level=2)

policy_items = [
    "**Prioritize India\u2013EU FTA negotiations:** The \u201cIndia\u2013EU+US FTA\u201d scenario fully mitigates trade-diversion losses. As Pandey and Unnikrishnan (2023) note, India\u2019s FTA success depends on relaxing ROO, improving trade facilitation, and complementary domestic policies.",
    "**Sector-specific adjustment support:** Following the heterogeneity evidence from Caliendo and Parro (2015) and our Causal Forest results, Textiles, Leather, and Vehicles sectors need targeted transition support.",
    "**Address NTB/TBT alignment:** Chakraborty and Singh (2020) show TBTs increase Indian exporters\u2019 costs by 5%. Regulatory alignment with EU/US standards can partially offset diversion even without formal FTA.",
    "**Leverage innovation channel:** Jungmittag and Welfens (2020) show that FDI and innovation dynamics amplify FTA benefits. India should simultaneously pursue R&D and FDI policies.",
]
for i, item in enumerate(policy_items, 1):
    add_numbered_item(doc, i, item)

doc.add_heading('14.2 Methodological Contributions', level=2)

contributions = [
    "**First ML ensemble study** applying 5 complementary architectures to EU\u2013USA FTA impact on India",
    "**12-dataset integration** providing the most comprehensive feature set for trade-diversion ML modeling",
    "**Causal + predictive** combination following Athey and Imbens (2019) best practices",
    "**NTM-augmented** framework incorporating Chakraborty and Singh (2020) and Breinlich et al. (2021)",
    "**RL-based policy optimization** addressing the policy design gap identified by Pandey and Unnikrishnan (2023)",
]
for i, item in enumerate(contributions, 1):
    add_numbered_item(doc, i, item)

# ══════════════════════════════════════════════════════════════════════
#  SECTION 15 – CONCLUSION
# ══════════════════════════════════════════════════════════════════════
add_page_break(doc)
doc.add_heading('15. Conclusion', level=1)
add_horizontal_line(doc)

add_rich_paragraph(doc,
    "NiryatRakshak-AI demonstrates that a potential EU\u2013USA FTA would create heterogeneous trade-diversion "
    "effects on India\u2019s manufacturing sectors, with Textiles & Apparel, Leather & Footwear, and "
    "Vehicles & Transport being the most vulnerable. The ML-augmented gravity approach (following Mao, "
    "2024) consistently outperforms traditional gravity models, confirming the value of machine learning "
    "for trade forecasting documented by Breinlich et al. (2021) and Athey and Imbens (2019).")

add_rich_paragraph(doc,
    "The aggregate projected loss of $2.5\u20134.8 billion annually by 2035 is consistent with prior CGE "
    "estimates (Francois et al., 2013; Jungmittag & Welfens, 2020) while providing finer sectoral "
    "granularity and causal identification through the Causal Forest methodology pioneered by Wager "
    "and Athey (2018).")

add_rich_paragraph(doc,
    "India\u2019s most effective response \u2014 as derived from the PPO-RL policy optimizer and supported by "
    "Pandey and Unnikrishnan (2023)\u2019s analysis \u2014 is proactive engagement through bilateral FTA "
    "negotiations with the EU and/or USA, combined with sector-specific tariff reductions, NTB "
    "alignment, and domestic adjustment policies.")

# ══════════════════════════════════════════════════════════════════════
#  SECTION 16 – REFERENCES
# ══════════════════════════════════════════════════════════════════════
add_page_break(doc)
doc.add_heading('16. References', level=1)
add_horizontal_line(doc)

references = [
    "Anderson, J. E., & van Wincoop, E. (2003). Gravity with Gravitas: A Solution to the Border Puzzle. American Economic Review, 93(1), 170\u2013192.",
    "Athey, S., & Imbens, G. W. (2019). Machine Learning Methods Economists Should Know About. Annual Review of Economics, 11, 685\u2013725.",
    "Baier, S. L., & Regmi, N. R. (2023). Using Machine Learning to Capture Heterogeneity in Trade Agreements. Open Economies Review, 34, 863\u2013894.",
    "Baldwin, R., Donato, G., & Reverdy, C. (2024). Identifying Spillovers of Trade Agreements through Impact Assessments: A New Database. Cambridge University Press / Geneva Graduate Institute.",
    "Breinlich, H., Corradi, V., Rocha, N., Ruta, M., Santos Silva, J. M. C., & Zylkin, T. (2021). Machine Learning in International Trade Research: Evaluating the Impact of Trade Agreements. World Bank Policy Research Working Paper No. 9629.",
    "Broda, C., & Weinstein, D. E. (2006). Globalization and the Gains from Variety. Quarterly Journal of Economics, 121(2), 541\u2013585.",
    "Caliendo, L., & Parro, F. (2015). Estimates of the Trade and Welfare Effects of NAFTA. Review of Economic Studies, 82(1), 1\u201344.",
    "Chakraborty, P., & Singh, R. (2020). Technical Barriers to Trade and the Performance of Indian Exporters. ERIA Discussion Paper Series No. 393, ERIA-DP-2021-26.",
    "Chernozhukov, V., Chetverikov, D., Demirer, M., Duflo, E., Hansen, C., Newey, W., & Robins, J. (2018). Double/Debiased Machine Learning for Treatment and Structural Parameters. Econometrics Journal, 21(1), C1\u2013C68.",
    "Disdier, A.-C., & Head, K. (2008). The Puzzling Persistence of the Distance Effect on Bilateral Trade. Review of Economics and Statistics, 90(1), 37\u201348.",
    "Francois, J., Manchin, M., Norberg, H., Pindyuk, O., & Tomberger, P. (2013). Reducing Transatlantic Barriers to Trade and Investment: An Economic Assessment. CEPR Report for the European Commission.",
    "Jungmittag, A., & Welfens, P. J. J. (2020). EU-US Trade Post-Trump Perspectives: TTIP Aspects Related to Foreign Direct Investment and Innovation. International Economics and Economic Policy, 17, 259\u2013294.",
    "Kee, H. L., Nicita, A., & Olarreaga, M. (2008). Import Demand Elasticities and Trade Distortions. Review of Economics and Statistics, 90(4), 666\u2013682.",
    "Mao, J. (2024). A Machine Learning\u2013Augmented Gravity Model for Predicting Bilateral Trade Flows. School of Economics, Heilongjiang University of Finance and Economics.",
    "Pandey, D., & Unnikrishnan, M. (2023). Free Trade Agreements (FTAs) by India: Review and Implications for Future. Research and Policy Insights, Misra Centre for Financial Markets and Economy, IIM Ahmedabad.",
    "Schulman, J., Wolski, F., Dhariwal, P., Radford, A., & Klimov, O. (2017). Proximal Policy Optimization Algorithms. arXiv preprint arXiv:1707.06347.",
    "Tinbergen, J. (1962). Shaping the World Economy: Suggestions for an International Economic Policy. Twentieth Century Fund, New York.",
    "Viner, J. (1950). The Customs Union Issue. Carnegie Endowment for International Peace, New York.",
    "Wager, S., & Athey, S. (2018). Estimation and Inference of Heterogeneous Treatment Effects using Random Forests. Journal of the American Statistical Association, 113(523), 1228\u20131242.",
]

for i, ref in enumerate(references, 1):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(3)
    p.paragraph_format.space_after  = Pt(3)
    p.paragraph_format.left_indent  = Cm(1.27)
    p.paragraph_format.first_line_indent = Cm(-1.27)
    # Number
    run = p.add_run(f"[{i}]  ")
    run.bold = True
    run.font.size = Pt(10)
    run.font.color.rgb = ACCENT
    run.font.name = 'Calibri'
    # Split author from title (first period separates)
    parts = ref.split('. ', 1)
    if len(parts) == 2:
        run = p.add_run(parts[0] + '. ')
        run.font.size = Pt(10)
        run.font.name = 'Calibri'
        run.font.color.rgb = BLACK
        # Check if there's an italic journal title
        rest = parts[1]
        # Make the text after the title portion italic
        run = p.add_run(rest)
        run.font.size = Pt(10)
        run.font.name = 'Calibri'
        run.font.color.rgb = GREY
    else:
        run = p.add_run(ref)
        run.font.size = Pt(10)
        run.font.name = 'Calibri'

# ── Final footer ────────────────────────────────────────────────────
add_horizontal_line(doc)
p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
p.paragraph_format.space_before = Pt(12)
run = p.add_run(
    "Submitted by Krishna Mohan (IEC2023043). All data sources are publicly available.\n"
    "Code and reproducible pipeline available in the NiryatRakshak-AI repository.")
run.font.size = Pt(9)
run.font.color.rgb = GREY
run.font.name = 'Calibri'
run.italic = True

# ── Save ────────────────────────────────────────────────────────────
output_path = r"c:\Users\Krishna Mohan\Desktop\Hackathons\NiryatRakshak_AI\NiryatRakshak_AI_Project_Document.docx"
doc.save(output_path)
print(f"SUCCESS: Document saved to {output_path}")
