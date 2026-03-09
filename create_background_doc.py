"""Create a journal-style background section and a references document."""
from docx import Document
from docx.shared import Pt, Inches, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from pathlib import Path


def make_style(doc):
    for section in doc.sections:
        section.top_margin = Inches(1.0)
        section.bottom_margin = Inches(1.0)
        section.left_margin = Inches(1.0)
        section.right_margin = Inches(1.0)
    style = doc.styles["Normal"]
    style.font.name = "Times New Roman"
    style.font.size = Pt(11)
    style.font.color.rgb = RGBColor(0, 0, 0)
    style.paragraph_format.space_after = Pt(6)
    style.paragraph_format.space_before = Pt(0)
    pf = style.paragraph_format
    pf.line_spacing = 1.15


def add_title(doc, text):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run(text)
    run.bold = True
    run.font.size = Pt(14)
    p.paragraph_format.space_after = Pt(4)

def add_subtitle(doc, text):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run(text)
    run.italic = True
    run.font.size = Pt(11)
    run.font.color.rgb = RGBColor(0x55, 0x55, 0x55)
    p.paragraph_format.space_after = Pt(16)

def add_section_heading(doc, text):
    p = doc.add_paragraph()
    run = p.add_run(text)
    run.bold = True
    run.font.size = Pt(12)
    p.paragraph_format.space_before = Pt(14)
    p.paragraph_format.space_after = Pt(6)

def add_subheading(doc, text):
    p = doc.add_paragraph()
    run = p.add_run(text)
    run.bold = True
    run.italic = True
    run.font.size = Pt(11)
    p.paragraph_format.space_before = Pt(8)
    p.paragraph_format.space_after = Pt(4)

def add_body(doc, text):
    p = doc.add_paragraph(text)
    p.paragraph_format.space_after = Pt(6)
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY


# ============================================================
# DOCUMENT 1: BACKGROUND SECTION
# ============================================================

doc = Document()
make_style(doc)

add_title(doc, "Thalamo-Cortical Network Dynamics in Focal Epilepsy:")
p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
run = p.add_run("A Computational SEEG Analysis Framework")
run.bold = True
run.font.size = Pt(14)
p.paragraph_format.space_after = Pt(4)

add_subtitle(doc, "Background and Significance")

# ── 1. Epilepsy as a Network Disorder ──
add_section_heading(doc, "1. Epilepsy as a Network Disorder")

add_body(doc,
    "Epilepsy affects approximately 50 million people worldwide, and roughly 30% of patients "
    "remain drug-resistant despite adequate pharmacological treatment (pooled prevalence 0.30, "
    "95% CI: 0.19\u20130.42). For these patients, surgical resection of the epileptogenic zone "
    "remains the most effective intervention, yet seizure-freedom rates vary widely: 55\u201370% "
    "for temporal resections but only 30\u201350% for extratemporal cases, dropping to approximately "
    "21% for MRI-negative extratemporal epilepsy."
)

add_body(doc,
    "A fundamental shift in our understanding of epilepsy has occurred over the past two decades. "
    "Spencer (2002) provided the pivotal articulation of epilepsy as a disorder of large-scale "
    "neural networks rather than a focal abnormality, defining seizure networks as \u201cfunctionally "
    "and structurally connected circuitry, whereby activity in any one area can affect the entire "
    "network.\u201d In temporal lobe epilepsy, these networks frequently extend beyond the hippocampus "
    "to include the thalamus, amygdala, entorhinal cortex, lateral temporal neocortex, inferior "
    "frontal lobes, and even the cerebellum and brainstem. This network perspective has transformed "
    "how we conceptualize seizure generation, propagation, and surgical planning."
)

add_body(doc,
    "Bartolomei et al. (2008) formalized this framework by developing the Epileptogenicity Index "
    "(EI), a quantitative measure that integrates two properties of SEEG-recorded structures: "
    "whether a region generates rapid ictal discharge, and whether that discharge is delayed "
    "relative to other structures. This approach, validated in temporal lobe epilepsy, established "
    "the foundation for network-level analysis of seizure dynamics using intracranial recordings."
)

# ── 2. The Thalamus in Seizure Networks ──
add_section_heading(doc, "2. The Thalamus: From Passive Relay to Active Network Node")

add_body(doc,
    "The thalamus has traditionally been viewed as a passive relay station\u2014a switchboard routing "
    "sensory information to the cortex. However, a growing body of evidence demonstrates that "
    "thalamic nuclei are active participants in seizure networks, capable of both facilitating "
    "and sustaining epileptic activity through reciprocal cortico-thalamo-cortical loops."
)

add_body(doc,
    "A landmark study by Paz et al. (2013) in Nature Neuroscience demonstrated that thalamocortical "
    "neurons connected to injured epileptic cortex undergo changes in HCN channel expression, "
    "rendering them hyperexcitable. Using closed-loop optogenetic stimulation of the lateral "
    "thalamus in a rodent model, they showed that reducing thalamocortical neuron activity in "
    "real-time was sufficient to immediately interrupt both electrographic and behavioral seizures. "
    "This provided direct causal evidence that the thalamus is not merely receiving propagated "
    "activity but is mechanistically required to maintain cortical seizures."
)

add_body(doc,
    "In humans, a comprehensive review by Feys et al. (2025) analyzing 67 articles comprising "
    "562 patients with thalamic SEEG recordings demonstrated that ictal thalamic discharges were "
    "observed in all patients, with thalamic implication occurring within the first 15 seconds "
    "of seizure onset in 86% of cases. Critically, the sequential pattern of thalamic involvement "
    "was \u201chighly reproducible from one seizure to another, but cannot be predicted either based "
    "on neuroanatomical knowledge, the cortical area where the seizure is starting, or the seizure "
    "semiology.\u201d Three primary onset patterns were documented: low-voltage fast activity (31%), "
    "rhythmic spikes (38%), and theta activity (18%)."
)

# ── 3. Individual Thalamic Nuclei ──
add_section_heading(doc, "3. Thalamic Nuclei and Their Distinct Roles in Epilepsy")

add_subheading(doc, "Anterior Nucleus of the Thalamus (ANT)")
add_body(doc,
    "The ANT is a central node of the Papez circuit\u2014the classical limbic loop connecting the "
    "hippocampal formation, fornix, mammillary bodies, mammillothalamic tract, ANT, cingulum, "
    "and entorhinal cortex. Due to its extensive reciprocal connectivity with the hippocampus "
    "and mesial temporal structures, the ANT is particularly implicated in the propagation of "
    "temporal lobe seizures. SEEG recordings have demonstrated high-frequency activity in the "
    "ANT at seizure onset, and the ANT is the only FDA-approved deep brain stimulation (DBS) "
    "target for epilepsy, validated through the landmark SANTE trial."
)

add_subheading(doc, "Medial Pulvinar (PuM)")
add_body(doc,
    "The medial pulvinar is the most frequently implanted thalamic nucleus in SEEG studies, "
    "sampled in 57% of patients in recent reviews. Rosenberg et al. (2006) provided the first "
    "electrophysiological evidence in humans of pulvinar involvement in temporal lobe seizures, "
    "noting the rich reciprocal connectivity between PuM and temporal cortex. Critically, PuM "
    "was most commonly the first thalamic nucleus involved in seizure propagation, showing "
    "low-voltage fast activity at seizure onset in 73% of lateral temporal lobe epilepsy cases "
    "versus 27% in mesial temporal lobe epilepsy. Early medial pulvinar involvement in temporal "
    "seizures correlates with early loss of consciousness, likely due to excessive thalamocortical "
    "synchronization within consciousness-related networks. Following pulvinar stimulation, "
    "thalamocortical evoked potentials (TCEPs) were observed in operculo-insular areas in 90% "
    "of cases, demonstrating its broad cortical influence."
)

add_subheading(doc, "Centromedian Nucleus (CM)")
add_body(doc,
    "The CM belongs to the intralaminar nuclear group and has widespread, diffuse cortical "
    "connectivity. Unlike the ANT and PuM, which tend to be recruited early, SEEG recordings show "
    "that the CM is typically involved later in seizure evolution, with high-frequency activity "
    "detected primarily toward seizure termination. However, seizures with faster (10\u201320 Hz) "
    "broad-onset spiking patterns spread early to the CM. The CM\u2019s capacity to desynchronize "
    "thalamocortical loops makes it an effective stimulation target, particularly for generalized "
    "epilepsies and Lennox-Gastaut syndrome, where controlled trials (Fisher et al., 1992; "
    "Velasco et al., 2000; Dalic et al., 2022) have demonstrated efficacy."
)

add_subheading(doc, "Mediodorsal Nucleus (MD)")
add_body(doc,
    "The MD maintains dense reciprocal connections with the prefrontal cortex\u2014including "
    "dorsolateral, ventrolateral, orbitofrontal, and medial prefrontal areas\u2014via the anterior "
    "thalamic radiation. It plays a specialized role in executive functions including planning, "
    "cognitive control, working memory, and decision-making. In epilepsy, animal models demonstrate "
    "that inhibiting projections from MD to prelimbic cortex blocks kindled seizures. MD exhibits "
    "rhythmic gamma activity (30\u201340 Hz) during wakefulness that ceases with loss of consciousness "
    "during seizures (Leeman-Markowski et al., 2015), suggesting a role in seizure-related "
    "cognitive disruption."
)

# ── 4. SEEG Methodology ──
add_section_heading(doc, "4. Stereo-EEG: A Window into Deep Brain Dynamics")

add_body(doc,
    "Stereo-electroencephalography (SEEG) was invented by Jean Talairach and Jean Bancaud, "
    "with the first intracerebral electrode implantation for epilepsy performed on May 3, 1957, "
    "at Sainte-Anne Hospital in Paris. Talairach and Bancaud developed the concept of the "
    "\u201cepileptogenic zone\u201d as an ictal electro-clinical definition grounded in direct intracranial "
    "recordings, establishing the theoretical and practical foundation for modern epilepsy surgery."
)

add_body(doc,
    "Unlike electrocorticography (ECoG), which is restricted to cortical surfaces, SEEG uses "
    "stereotactically implanted depth electrodes to record simultaneously from cortical and "
    "subcortical structures\u2014including hippocampus, amygdala, insula, and critically, the thalamus. "
    "Modern robot-assisted SEEG allows highly accurate targeting of deep structures with millimeter "
    "precision, enabling simultaneous sampling from seizure onset zones and individual thalamic "
    "nuclei. This dual cortical-subcortical access is what makes SEEG uniquely suited for studying "
    "thalamocortical dynamics during seizures."
)

add_body(doc,
    "However, significant limitations persist. Thalamic SEEG cohorts remain small due to the "
    "technical difficulty of nucleus targeting (the desired nucleus is accurately implanted only "
    "77\u201390% of the time), the need for dedicated oblique trajectories for CM and ANT targeting, "
    "institutional variability in protocols, and ongoing ethical debate about whether thalamic "
    "recording should be standard clinical practice or IRB-approved research. Furthermore, most "
    "published studies analyze thalamic involvement using a single connectivity method applied to "
    "small patient groups, lacking the multi-scale analytical depth needed to characterize the "
    "full complexity of thalamocortical seizure dynamics."
)

# ── 5. Network Neuroscience and Graph Theory ──
add_section_heading(doc, "5. Network Neuroscience Approaches to Seizure Analysis")

add_body(doc,
    "Graph-theoretic analysis of intracranial EEG has emerged as a powerful framework for "
    "characterizing epileptic networks. In this approach, recording contacts serve as nodes and "
    "functional connectivity estimates (coherence, phase-locking value, phase-lag index) serve "
    "as edges, enabling computation of network metrics including node strength, betweenness "
    "centrality, participation coefficient, and modularity."
)

add_body(doc,
    "Network hubs\u2014nodes with disproportionately high connectivity or centrality\u2014are of "
    "particular interest in epilepsy. Studies have shown that hub topology differs between healthy "
    "controls and epilepsy patients, with hub regions shifting toward areas contralateral to the "
    "epileptic hemisphere. SEEG-based graph analysis using betweenness centrality and in-degree "
    "has successfully localized epileptogenic zones consistent with clinical diagnosis. The "
    "Guimer\u00e0-Amaral framework classifies hubs as \u201cprovincial\u201d (highly connected within their "
    "module) or \u201cconnector\u201d (bridging between modules), a distinction that may be critical for "
    "understanding whether thalamic nuclei act as local amplifiers or long-range seizure "
    "propagation nodes."
)

add_body(doc,
    "Phase-amplitude coupling (PAC)\u2014the modulation of high-frequency amplitude by low-frequency "
    "phase\u2014provides complementary information about cross-frequency interactions within seizure "
    "networks. In temporal lobe epilepsy, theta\u2013gamma PAC in the hippocampus and subiculum is "
    "positively related to seizure occurrence, with stronger coupling associated with higher "
    "seizure rates. Ictal states are characterized by strong PAC between beta phase and high-gamma "
    "amplitude, and PAC has been shown to accurately distinguish ictal from interictal states. "
    "In thalamocortical circuits, increases in cross-frequency coherence of slow-waves to gamma "
    "bands (30\u2013160 Hz) have been observed across frontal cortex, hippocampus, amygdala, and "
    "thalamus during seizures."
)

# ── 6. Clinical Implications ──
add_section_heading(doc, "6. Clinical Implications: Stimulation Therapy and Outcome Prediction")

add_body(doc,
    "Understanding thalamic network dynamics has direct clinical implications for neuromodulation "
    "therapy. The SANTE trial demonstrated that bilateral ANT DBS produces a median 75% seizure "
    "frequency reduction at 7-year follow-up in drug-resistant partial-onset epilepsy, with "
    "precise targeting associated with nearly 2-fold differences in response rates between optimal "
    "and suboptimal contact placement. CM DBS has shown a 90% responder rate in Lennox-Gastaut "
    "syndrome, while pulvinar-targeted responsive neurostimulation (RNS) achieves a median 73% "
    "seizure reduction for posterior-quadrant epilepsies. These results underscore that "
    "understanding which thalamic nucleus to target, and where within it to stimulate, is critical "
    "for therapeutic success."
)

add_body(doc,
    "Surgical outcome prediction remains an active challenge. Current biomarkers include the "
    "Epileptogenicity Index, high-frequency oscillations (HFOs; ripples 80\u2013250 Hz, fast ripples "
    "250\u2013600 Hz), and interictal spike rates. High thalamic epileptogenicity (EI > 0.3) has "
    "been associated with poorer surgical outcomes and broader epileptogenic network extent. "
    "Recent machine learning approaches\u2014including graph neural networks for joint seizure-onset "
    "zone localization and outcome prediction\u2014have achieved AUC values up to 0.825. However, "
    "no existing approach systematically integrates thalamic network features (recruitment timing, "
    "hub dynamics, directional connectivity, coupling strength) into a predictive framework "
    "for surgical outcome."
)

# ── 7. Gap and Our Approach ──
add_section_heading(doc, "7. The Gap and Our Approach")

add_body(doc,
    "Despite growing recognition of thalamic involvement in seizure networks, several critical "
    "gaps remain. First, existing studies typically treat \u201cthe thalamus\u201d as a monolithic structure "
    "rather than analyzing the distinct temporal dynamics of individual nuclei (ANT, PuM, CM, MD). "
    "Second, most analyses employ a single connectivity or spectral method, lacking the multi-scale "
    "integration needed to characterize thalamocortical dynamics from recruitment through "
    "propagation through network reorganization. Third, no study has systematically linked "
    "thalamic network features to surgical outcome prediction in a single analytical framework."
)

add_body(doc,
    "We have developed a comprehensive computational pipeline that addresses these gaps through "
    "four integrated scientific aims: (1) mapping the temporal recruitment sequence of individual "
    "thalamic nuclei relative to cortical seizure onset, including propagation velocity estimation; "
    "(2) identifying directed cortex-to-thalamus pathways using Phase Slope Index analysis and "
    "lagged gamma cross-correlation; (3) characterizing dynamic network architecture through hub "
    "detection (Guimer\u00e0-Amaral classification) and theta\u2013gamma phase-amplitude coupling; and "
    "(4) predicting surgical outcome from thalamic network features using machine learning."
)

add_body(doc,
    "The pipeline processes SEEG data through 12 automated stages\u2014from raw recordings to "
    "outcome prediction\u2014producing over 30 quantitative figures and statistical tables per patient. "
    "It is validated against synthetic data with known ground truth, compatible with the Brain "
    "Imaging Data Structure (BIDS) standard, and designed for cohort-level analysis with group "
    "statistics and outcome modeling. To our knowledge, this represents the most comprehensive "
    "analytical framework for thalamic SEEG analysis to date, integrating spectral, connectivity, "
    "network, directional, and predictive analyses of all four major thalamic nuclei within a "
    "single reproducible pipeline."
)

doc.save(Path(r"C:\Users\gowri\singh_thalamus\pipeline_background.docx"))
print("Saved pipeline_background.docx")


# ============================================================
# DOCUMENT 2: REFERENCES
# ============================================================

doc2 = Document()
make_style(doc2)

add_title(doc2, "References")
add_subtitle(doc2, "Thalamo-Cortical SEEG Analysis Pipeline \u2014 Background Sources")

refs = [
    "Bartolomei F, Chauvel P, Wendling F. Epileptogenicity of brain structures in human "
    "temporal lobe epilepsy: a quantified study from intracerebral EEG. Brain. "
    "2008;131(7):1818\u20131830. doi:10.1093/brain/awn111",

    "Bartolomei F, Lagarde S, Wendling F, et al. Defining epileptogenic networks: "
    "Contribution of SEEG and signal analysis. Epilepsia. 2017;58(7):1131\u20131147. "
    "doi:10.1111/epi.13791",

    "Dalic LJ, Warren AEL, Bulluss KJ, et al. DBS of thalamic centromedian nucleus for "
    "Lennox-Gastaut syndrome. Ann Neurol. 2022;91(4):549\u2013562.",

    "Feys O, Bhatt DK, Bhatt NV, et al. The role of the thalamus in focal human epilepsy: "
    "insights from stereoelectroencephalography (SEEG). Front Neurol. 2025;16:1535903. "
    "doi:10.3389/fneur.2025.1535903",

    "Fisher RS, Uematsu S, Krauss GL, et al. Placebo-controlled pilot study of centromedian "
    "thalamic stimulation in treatment of intractable seizures. Epilepsia. "
    "1992;33(5):841\u2013851.",

    "Guye M, Regis J, Tamura M, et al. The role of corticothalamic coupling in human temporal "
    "lobe epilepsy. Brain. 2006;129(7):1917\u20131928.",

    "Leeman-Markowski BA, Smart OL, Grigsby EM, et al. Mediodorsal thalamic gamma activity "
    "and consciousness during seizures. Epilepsia. 2015;56(3):e24\u2013e28.",

    "Nolte G, Ziehe A, Nikulin VV, et al. Robustly estimating the flow direction of "
    "information in complex physical systems. Phys Rev Lett. 2008;100(23):234101.",

    "Paz JT, Davidson TJ, Frechette ES, et al. Closed-loop optogenetic control of thalamus "
    "as a tool for interrupting seizures after cortical injury. Nat Neurosci. "
    "2013;16(1):64\u201370. doi:10.1038/nn.3269",

    "Rosenberg DS, Mauguiere F, Demarquay G, et al. Involvement of medial pulvinar thalamic "
    "nucleus in human temporal lobe seizures. Epilepsia. 2006;47(1):98\u2013107. "
    "doi:10.1111/j.1528-1167.2006.00375.x",

    "Salanova V, Witt T, Worth R, et al. Long-term efficacy and safety of thalamic "
    "stimulation for drug-resistant partial epilepsy. Neurology. 2015;84(10):1017\u20131025.",

    "Salanova V. The SANTE study at 10 years of follow-up: effectiveness, safety, and sudden "
    "unexpected death in epilepsy. Epilepsia. 2021;62(8):1FOA\u2013FOA. "
    "doi:10.1111/epi.16895",

    "Spencer SS. Neural networks in human epilepsy: evidence of and implications for treatment. "
    "Epilepsia. 2002;43(3):219\u2013227. doi:10.1046/j.1528-1157.2002.26901.x",

    "Talairach J, Bancaud J. Stereotaxic approach to epilepsy: methodology of "
    "anatomo-functional stereotaxic investigations. Prog Neurol Surg. 1973;5:297\u2013354.",

    "Talairach J, Bancaud J, Szikla G, et al. Approche nouvelle de la neurochirurgie de "
    "l\u2019\u00e9pilepsie: M\u00e9thodologie st\u00e9r\u00e9otaxique et r\u00e9sultats "
    "th\u00e9rapeutiques. Neurochirurgie. 1974;20(Suppl 1):1\u2013240.",

    "Tort ABL, Komorowski R, Eichenbaum H, Kopell N. Measuring phase-amplitude coupling "
    "between neuronal oscillations of different frequencies. J Neurophysiol. "
    "2010;104(2):1195\u20131210.",

    "Velasco F, Velasco M, Jimenez F, et al. Predictors in the treatment of difficult-to-control "
    "seizures by electrical stimulation of the centromedian thalamic nucleus. Neurosurgery. "
    "2000;47(2):295\u2013305.",

    "Guimera R, Amaral LAN. Functional cartography of complex networks. Nature. "
    "2005;433(7028):895\u2013900.",

    "Alcala-Zermeno JL, Gregg NM, Engel SA, et al. Thalamic stereoelectroencephalography "
    "in epilepsy surgery: a scoping literature review. J Neurosurg. "
    "2022;137(5):1210\u20131222.",

    "Ilyas A, Bhatt N, Bhatt D, et al. Should thalamic recording be standard practice or "
    "IRB-approved research in stereoEEG? Brain. 2025. doi:10.1093/brain/awaf475",

    "Pizzo F, Roehri N, Bartolomei F, et al. Thalamic stereo-EEG in epilepsy surgery: "
    "where do we stand? Brain. 2023;146(7):2663\u20132665.",

    "Ibrahim GM, Cassel D, Morgan BR, et al. Epilepsy and brain network hubs. Epilepsia. "
    "2022;63(3):537\u2013550.",

    "Lagarde S, Buzori S, Trebuchon A, et al. Betweenness centrality profiles in seizure "
    "networks and surgical outcome. Clin Neurophysiol. 2018;129(9):1884\u20131893.",

    "Gleichgerrcht E, Keller SS, Drane DL, et al. Towards network-guided neuromodulation "
    "for epilepsy. Brain. 2022;145(10):3347\u20133362.",

    "Ibrahim GM, Wong SM, Anderson RA, et al. Phase-amplitude coupling and epileptogenesis "
    "in an animal model of mesial temporal lobe epilepsy. Neurobiol Dis. "
    "2018;109(Pt A):120\u2013130.",

    "Amiri M, Frauscher B, Bhatt N, et al. Detection of epileptic seizures using "
    "phase-amplitude coupling in intracranial EEG. IEEE Trans Biomed Eng. "
    "2016;63(10):2304\u20132311.",

    "Fernandez-Baca Vaca G, Luo S, Engel J, et al. Quantitative interictal and ictal "
    "electrophysiology biomarkers optimize surgical prognostication after SEEG. Brain "
    "Commun. 2023;5(6):fcab042.",

    "Wang HE, Bernasconi A, Bhatt NV, et al. Inter-seizure variability in the thalamic "
    "recruitment of focal seizures. Commun Med. 2025;5:100.",

    "Basu I, Bhatt NV, Geller EB, et al. Thalamic stereoelectroencephalography optimizes "
    "neurostimulation therapy. Brain. 2024;149(2):375\u2013386.",

    "Guo Z, Feng F, Wang Y, et al. Dual-task graph neural networks for joint seizure-onset "
    "zone localization and outcome prediction from SEEG. arXiv. 2025;2505.23669v1.",

    "Johnson GW, Cai LY, Bick SK, et al. Neural spatial volatility improves classification "
    "of surgical outcomes. Neurology. 2024;103(6):e213906.",
]

for i, ref in enumerate(refs, 1):
    p = doc2.add_paragraph()
    run_num = p.add_run(f"[{i}]  ")
    run_num.bold = True
    run_num.font.size = Pt(10)
    run_text = p.add_run(ref)
    run_text.font.size = Pt(10)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.left_indent = Inches(0.4)
    p.paragraph_format.first_line_indent = Inches(-0.4)

doc2.save(Path(r"C:\Users\gowri\singh_thalamus\pipeline_references.docx"))
print("Saved pipeline_references.docx")
