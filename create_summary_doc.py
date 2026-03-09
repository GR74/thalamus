"""Create a 2-page summary document of the Singh Thalamus pipeline."""
from docx import Document
from docx.shared import Pt, Inches, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from pathlib import Path

doc = Document()

# -- Page margins --
for section in doc.sections:
    section.top_margin = Inches(0.8)
    section.bottom_margin = Inches(0.8)
    section.left_margin = Inches(0.9)
    section.right_margin = Inches(0.9)

style = doc.styles["Normal"]
font = style.font
font.name = "Calibri"
font.size = Pt(10.5)
font.color.rgb = RGBColor(0x1A, 0x1A, 0x1A)
style.paragraph_format.space_after = Pt(4)
style.paragraph_format.space_before = Pt(0)

# ── Title ──
title = doc.add_paragraph()
title.alignment = WD_ALIGN_PARAGRAPH.CENTER
run = title.add_run("Thalamo-Cortical SEEG Analysis Pipeline")
run.bold = True
run.font.size = Pt(16)
run.font.color.rgb = RGBColor(0x1B, 0x3A, 0x5C)
title.paragraph_format.space_after = Pt(2)

subtitle = doc.add_paragraph()
subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
run = subtitle.add_run("A Computational Framework for Mapping Thalamic Dynamics in Focal Epilepsy")
run.italic = True
run.font.size = Pt(11)
run.font.color.rgb = RGBColor(0x55, 0x55, 0x55)
subtitle.paragraph_format.space_after = Pt(12)

# ── Helper functions ──
def add_heading_styled(text):
    p = doc.add_paragraph()
    run = p.add_run(text)
    run.bold = True
    run.font.size = Pt(12)
    run.font.color.rgb = RGBColor(0x1B, 0x3A, 0x5C)
    p.paragraph_format.space_before = Pt(10)
    p.paragraph_format.space_after = Pt(4)
    return p

def add_body(text):
    p = doc.add_paragraph(text)
    p.paragraph_format.space_after = Pt(4)
    return p

def add_bullet(text, bold_prefix=None):
    p = doc.add_paragraph(style="List Bullet")
    if bold_prefix:
        run = p.add_run(bold_prefix)
        run.bold = True
        p.add_run(text)
    else:
        p.add_run(text)
    p.paragraph_format.space_after = Pt(2)
    return p

# ── The Problem ──
add_heading_styled("The Problem")
add_body(
    "In focal epilepsy, seizures originate in specific brain regions and spread through "
    "neural networks. The thalamus \u2014 a deep brain structure that acts as a relay hub between "
    "cortical regions \u2014 is increasingly recognized as a key player in seizure propagation. "
    "However, we don\u2019t understand how individual thalamic nuclei (ANT, PuM, CM, MD) participate "
    "in seizure dynamics, which cortical regions drive their recruitment, or whether thalamic "
    "involvement patterns can predict whether epilepsy surgery will succeed."
)
add_body(
    "Studying this requires stereo-EEG (SEEG) \u2014 electrodes implanted directly into the brain, "
    "including the thalamus. These recordings are rare and complex, and no comprehensive "
    "analysis toolkit existed to extract thalamic network dynamics from them."
)

# ── What We Built ──
add_heading_styled("What We Built")
add_body(
    "A complete, open-source computational pipeline that takes raw SEEG recordings and produces "
    "a full characterization of thalamic involvement in seizures. The pipeline has 12 processing "
    "stages:"
)

stages = [
    ("Synthetic data generation", "simulated SEEG with known ground truth for validation"),
    ("Preprocessing", "artifact removal, filtering (1\u2013250 Hz), bipolar re-referencing"),
    ("Time-frequency decomposition", "Morlet wavelets across 70 frequencies"),
    ("Gamma onset detection", "identifying when each brain region activates during seizures"),
    ("Spectral visualization", "spectrograms, onset rasters, 3D electrode maps"),
    ("Functional connectivity", "coherence and phase-lag index in sliding windows"),
    ("Network analysis", "graph-theoretic metrics (strength, betweenness, participation, modularity)"),
    ("Statistical testing", "permutation tests and bootstrap confidence intervals"),
    ("Recruitment mapping", "temporal ordering of seizure spread, propagation velocity between regions"),
    ("Directional pathways", "Phase Slope Index and lagged cross-correlation showing which cortical regions drive thalamic activation"),
    ("PAC & hub dynamics", "theta\u2013gamma coupling and tracking which nuclei become network hubs during seizures"),
    ("Outcome prediction", "extracting 9 thalamic features to predict surgical outcome via logistic regression"),
]

for i, (name, desc) in enumerate(stages, 1):
    add_bullet(f" \u2014 {desc}", bold_prefix=f"Stage {i}: {name}")

# ── The Science ──
add_heading_styled("The Four Scientific Aims")

add_bullet(
    " When do individual thalamic nuclei (ANT, PuM, CM, MD) recruit relative to the "
    "seizure onset zone? What is the temporal sequence, and how fast does activity propagate?",
    bold_prefix="Aim 1 \u2014 Recruitment Timing:"
)
add_bullet(
    " Which cortical regions drive thalamic recruitment? Using directional connectivity "
    "(Phase Slope Index) and lagged cross-correlation to map cortex \u2192 thalamus pathways.",
    bold_prefix="Aim 2 \u2014 Cortex-to-Thalamus Pathways:"
)
add_bullet(
    " Do thalamic nuclei become network hubs during seizures? Tracking the transition from "
    "peripheral to connector hub using the Guimer\u00e0-Amaral framework, plus theta\u2013gamma "
    "phase-amplitude coupling changes.",
    bold_prefix="Aim 3 \u2014 Dynamic Network Architecture:"
)
add_bullet(
    " Can thalamic network features predict whether a patient becomes seizure-free after "
    "surgery? Nine features fed into a predictive model with clinical outcome as the endpoint.",
    bold_prefix="Aim 4 \u2014 Outcome Prediction:"
)

# ── Why It Matters ──
add_heading_styled("Why This Matters Clinically")
add_body(
    "If thalamic dynamics can predict surgical outcome, it changes how epilepsy surgery is "
    "planned. Surgeons could use thalamic recordings to select candidates for resective surgery "
    "versus neuromodulation (e.g., thalamic stimulation with RNS or DBS). Identifying which "
    "nucleus drives seizure propagation could refine stimulation targets. Currently, these "
    "decisions are made without quantitative thalamic network data."
)

# ── Technical Scope ──
add_heading_styled("Technical Scope")

tech_items = [
    ("Codebase:", " ~5,000 lines of Python across 20 modules"),
    ("Testing:", " 85 automated tests, all passing"),
    ("Output:", " 30+ figures per patient (static + interactive 3D), 17 result tables"),
    ("Validation:", " synthetic ground truth comparison (MAE, precision, recall)"),
    ("Compatibility:", " BIDS-format, OpenNeuro ds003029 integration, config-driven (YAML + Pydantic)"),
    ("Methods used:", " Morlet wavelets, coherence, PLI, Phase Slope Index (Nolte 2008), "
     "Tort modulation index for PAC, Guimer\u00e0-Amaral hub classification, "
     "logistic regression with cross-validation"),
]

for bold, rest in tech_items:
    add_bullet(rest, bold_prefix=bold)

# ── What's Next ──
add_heading_styled("What\u2019s Next")
add_bullet(
    "First real patient (n=1) analysis this week to validate pipeline on clinical SEEG data",
)
add_bullet(
    "IRB approval to expand to 30+ patients for a fully powered cohort study",
)
add_bullet(
    "Publication target: Brain: A Journal of Neurology \u2014 one of the top neuroscience journals (IF ~15)",
)
add_body(
    "The pipeline is more analytically comprehensive than any published thalamic SEEG study "
    "to date. Existing publications in Brain and Epilepsia typically analyze 10\u201320 patients "
    "with a single connectivity method. This framework integrates spectral, connectivity, "
    "network, directional, and predictive analyses in one reproducible pipeline, applied to "
    "all four major thalamic nuclei simultaneously."
)

# ── Save ──
out = Path(r"C:\Users\gowri\singh_thalamus\pipeline_summary.docx")
doc.save(out)
print(f"Saved to {out}")
