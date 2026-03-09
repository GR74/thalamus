"""Clinical summary PDF report generator for SEEG thalamo-cortical analysis.

Generates a multi-page PDF report summarizing per-patient pipeline results,
embedding existing figure PNGs alongside tabular summaries and key findings.
Uses the project's standard dark theme (#0a0a23 background, white text).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np


# ---------------------------------------------------------------------------
# Color constants (shared with other viz modules)
# ---------------------------------------------------------------------------

BG_COLOR = "#0a0a23"
TEXT_COLOR = "white"
ACCENT_COLOR = "#3498db"
HIGHLIGHT_COLOR = "#e74c3c"
SUCCESS_COLOR = "#2ecc71"

NUCLEUS_COLORS = {
    "ANT": "#e74c3c",
    "PuM": "#e67e22",
    "CM": "#f1c40f",
    "MD": "#9b59b6",
}

TISSUE_COLORS = {
    "thalamus": "#e74c3c",
    "cortex": "#3498db",
    "hippocampus": "#2ecc71",
    "unknown": "#95a5a6",
}

# Page dimensions (US Letter: 8.5 x 11 inches)
PAGE_WIDTH = 8.5
PAGE_HEIGHT = 11.0


# ---------------------------------------------------------------------------
# Data container
# ---------------------------------------------------------------------------

@dataclass
class ClinicalReportData:
    """Container for all data needed to render a clinical PDF report."""

    patient_id: str
    n_seizures: int
    n_channels: int
    n_channels_after_preproc: int
    bad_channels: list[str]
    recording_duration_sec: float
    # Onset detection
    n_channels_with_onset: int
    thalamic_latencies: dict[str, float]  # nucleus -> median latency (s)
    # Recruitment
    recruitment_sequence: list[str]
    earliest_cortical: str | None
    earliest_thalamic: str | None
    # Connectivity
    n_significant_tests: int
    n_total_tests: int
    # Network
    hub_nuclei: list[str]  # which thalamic nuclei become hubs
    # HFO (optional)
    ripple_rate_soz: float | None = None
    ripple_rate_nonsoz: float | None = None
    # Outcome features
    thalamic_features: dict[str, float] | None = None


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _new_page(title: str | None = None) -> tuple[plt.Figure, plt.Axes]:
    """Create a new letter-sized figure with the dark theme.

    Returns the figure and a single invisible axes that spans the full page.
    The axes uses normalized (0-1) coordinates with (0, 0) at bottom-left.
    """
    fig = plt.figure(figsize=(PAGE_WIDTH, PAGE_HEIGHT))
    fig.set_facecolor(BG_COLOR)
    ax = fig.add_axes([0, 0, 1, 1])  # full-page axes
    ax.set_facecolor(BG_COLOR)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    if title is not None:
        ax.text(
            0.5, 0.96, title,
            ha="center", va="top",
            fontsize=18, fontweight="bold", color=TEXT_COLOR,
            fontfamily="sans-serif",
        )
        # Thin accent line below title
        ax.plot(
            [0.08, 0.92], [0.94, 0.94],
            color=ACCENT_COLOR, linewidth=2, solid_capstyle="round",
        )

    # Page border
    from matplotlib.patches import FancyBboxPatch
    border = FancyBboxPatch(
        (0.02, 0.02), 0.96, 0.96,
        boxstyle="round,pad=0.01",
        linewidth=1.2, edgecolor="#333333", facecolor="none",
    )
    ax.add_patch(border)

    return fig, ax


def _draw_table(
    ax: plt.Axes,
    rows: list[tuple[str, str]],
    x: float,
    y_start: float,
    col_widths: tuple[float, float] = (0.35, 0.50),
    row_height: float = 0.028,
    header: tuple[str, str] | None = None,
    fontsize: float = 10,
) -> float:
    """Draw a simple two-column table on the axes.

    Parameters
    ----------
    ax : Axes
        The page axes (0-1 coordinates).
    rows : list of (label, value) tuples
        Table body rows.
    x : float
        Left edge x-position.
    y_start : float
        Top edge y-position.
    col_widths : tuple
        Width of the label and value columns.
    row_height : float
        Height of each row.
    header : tuple, optional
        If given, renders a header row with bold text.
    fontsize : float
        Font size for table text.

    Returns
    -------
    float
        The y-position just below the last row (useful for chaining).
    """
    y = y_start
    total_width = col_widths[0] + col_widths[1]

    if header is not None:
        # Header background
        from matplotlib.patches import FancyBboxPatch
        hdr_bg = FancyBboxPatch(
            (x, y - row_height), total_width, row_height,
            boxstyle="round,pad=0.003",
            facecolor=ACCENT_COLOR, edgecolor="none", alpha=0.7,
        )
        ax.add_patch(hdr_bg)
        ax.text(
            x + 0.01, y - row_height / 2, header[0],
            ha="left", va="center", fontsize=fontsize,
            fontweight="bold", color=TEXT_COLOR,
        )
        ax.text(
            x + col_widths[0] + 0.01, y - row_height / 2, header[1],
            ha="left", va="center", fontsize=fontsize,
            fontweight="bold", color=TEXT_COLOR,
        )
        y -= row_height

    for idx, (label, value) in enumerate(rows):
        # Alternating row background
        bg_alpha = 0.06 if idx % 2 == 0 else 0.02
        from matplotlib.patches import FancyBboxPatch
        row_bg = FancyBboxPatch(
            (x, y - row_height), total_width, row_height,
            boxstyle="round,pad=0.002",
            facecolor=TEXT_COLOR, edgecolor="none", alpha=bg_alpha,
        )
        ax.add_patch(row_bg)
        ax.text(
            x + 0.01, y - row_height / 2, label,
            ha="left", va="center", fontsize=fontsize,
            color="#cccccc",
        )
        ax.text(
            x + col_widths[0] + 0.01, y - row_height / 2, str(value),
            ha="left", va="center", fontsize=fontsize,
            color=TEXT_COLOR,
        )
        y -= row_height

    return y


def _draw_key_findings_box(
    ax: plt.Axes,
    findings: list[str],
    x: float,
    y_start: float,
    width: float = 0.84,
    fontsize: float = 10,
) -> float:
    """Draw a highlighted box listing key findings.

    Returns
    -------
    float
        The y-position just below the box.
    """
    line_height = 0.026
    box_height = line_height * (len(findings) + 1) + 0.015

    from matplotlib.patches import FancyBboxPatch
    box = FancyBboxPatch(
        (x, y_start - box_height), width, box_height,
        boxstyle="round,pad=0.01",
        facecolor=HIGHLIGHT_COLOR, edgecolor=TEXT_COLOR,
        alpha=0.15, linewidth=1.0,
    )
    ax.add_patch(box)

    # Title inside box
    y = y_start - 0.012
    ax.text(
        x + 0.015, y, "KEY FINDINGS",
        ha="left", va="top", fontsize=fontsize + 1,
        fontweight="bold", color=HIGHLIGHT_COLOR,
    )
    y -= line_height

    for finding in findings:
        ax.text(
            x + 0.025, y, f"\u2022  {finding}",
            ha="left", va="top", fontsize=fontsize,
            color=TEXT_COLOR,
        )
        y -= line_height

    return y_start - box_height - 0.01


def _embed_png(
    ax: plt.Axes,
    png_path: Path,
    x: float,
    y: float,
    width: float,
    height: float,
    label: str = "",
) -> None:
    """Embed a PNG image into the axes, or show a placeholder if missing.

    Parameters
    ----------
    ax : Axes
        The page axes.
    png_path : Path
        Path to the PNG file.
    x, y : float
        Bottom-left corner in axes coordinates (0-1).
    width, height : float
        Size in axes coordinates.
    label : str
        Label to show if the file is missing.
    """
    if png_path.exists():
        try:
            img = plt.imread(str(png_path))
            # Create an inset axes for the image
            fig = ax.get_figure()
            img_ax = fig.add_axes([x, y, width, height])
            img_ax.imshow(img)
            img_ax.axis("off")
        except Exception:
            _draw_placeholder(ax, x, y, width, height, label)
    else:
        _draw_placeholder(ax, x, y, width, height, label)


def _draw_placeholder(
    ax: plt.Axes,
    x: float,
    y: float,
    width: float,
    height: float,
    label: str,
) -> None:
    """Draw a 'Figure not available' placeholder box."""
    from matplotlib.patches import FancyBboxPatch
    fig = ax.get_figure()
    placeholder_ax = fig.add_axes([x, y, width, height])
    placeholder_ax.set_facecolor("#111133")
    placeholder_ax.set_xlim(0, 1)
    placeholder_ax.set_ylim(0, 1)
    placeholder_ax.axis("off")
    display_label = label if label else "Figure"
    placeholder_ax.text(
        0.5, 0.5,
        f"{display_label}\nnot available",
        ha="center", va="center",
        fontsize=10, color="#666666", fontstyle="italic",
    )
    border = FancyBboxPatch(
        (0.02, 0.02), 0.96, 0.96,
        boxstyle="round,pad=0.02",
        linewidth=0.8, edgecolor="#333333", facecolor="none",
    )
    placeholder_ax.add_patch(border)


def _section_heading(
    ax: plt.Axes,
    text: str,
    y: float,
    x: float = 0.08,
    fontsize: float = 13,
) -> float:
    """Draw a section heading with underline. Returns y below heading."""
    ax.text(
        x, y, text,
        ha="left", va="top",
        fontsize=fontsize, fontweight="bold", color=ACCENT_COLOR,
        fontfamily="sans-serif",
    )
    ax.plot(
        [x, x + 0.40], [y - 0.018, y - 0.018],
        color=ACCENT_COLOR, linewidth=0.8, alpha=0.6,
    )
    return y - 0.03


def _format_duration(sec: float) -> str:
    """Format seconds into a human-readable duration string."""
    if sec < 60:
        return f"{sec:.1f} s"
    minutes = int(sec // 60)
    remaining = sec % 60
    return f"{minutes} min {remaining:.0f} s"


def _footer(ax: plt.Axes, page_num: int, patient_id: str) -> None:
    """Add a footer with page number and patient ID."""
    ax.text(
        0.5, 0.025,
        f"Patient {patient_id}  |  Page {page_num}",
        ha="center", va="center",
        fontsize=8, color="#555555",
    )


# ---------------------------------------------------------------------------
# Page renderers
# ---------------------------------------------------------------------------

def _render_page1_summary(
    pdf: PdfPages,
    data: ClinicalReportData,
) -> None:
    """Page 1: Patient summary with recording info, latencies, key findings."""
    fig, ax = _new_page(f"Clinical SEEG Report \u2014 Patient {data.patient_id}")

    # --- Section 1: Recording Information ---
    y = _section_heading(ax, "Recording Information", y=0.90)

    bad_ch_str = ", ".join(data.bad_channels) if data.bad_channels else "None"
    # Truncate if too long
    if len(bad_ch_str) > 70:
        bad_ch_str = bad_ch_str[:67] + "..."

    info_rows = [
        ("Recording Duration", _format_duration(data.recording_duration_sec)),
        ("Total Channels", str(data.n_channels)),
        ("Channels After Preprocessing", str(data.n_channels_after_preproc)),
        ("Channels Rejected", str(data.n_channels - data.n_channels_after_preproc)),
        ("Bad Channels", bad_ch_str),
        ("Number of Seizures", str(data.n_seizures)),
        ("Channels with Gamma Onset", str(data.n_channels_with_onset)),
    ]

    y = _draw_table(
        ax, info_rows,
        x=0.08, y_start=y,
        col_widths=(0.38, 0.46),
        header=("Parameter", "Value"),
    )

    # --- Section 2: Thalamic Nucleus Latencies ---
    y -= 0.02
    y = _section_heading(ax, "Thalamic Nucleus Onset Latencies", y=y)

    latency_rows = []
    for nuc in ["ANT", "PuM", "CM", "MD"]:
        lat = data.thalamic_latencies.get(nuc)
        if lat is not None:
            lat_str = f"{lat:.3f} s"
        else:
            lat_str = "Not detected"
        latency_rows.append((nuc, lat_str))

    y = _draw_table(
        ax, latency_rows,
        x=0.08, y_start=y,
        col_widths=(0.20, 0.30),
        header=("Nucleus", "Median Latency"),
    )

    # Color-coded nucleus indicators
    nuc_y = y + len(latency_rows) * 0.028 + 0.028
    for i, nuc in enumerate(["ANT", "PuM", "CM", "MD"]):
        color = NUCLEUS_COLORS.get(nuc, "#95a5a6")
        ax.plot(
            0.56, nuc_y - i * 0.028,
            marker="s", markersize=8, color=color,
            markeredgecolor=TEXT_COLOR, markeredgewidth=0.5,
        )

    # --- Section 3: Recruitment Sequence ---
    y -= 0.02
    y = _section_heading(ax, "Recruitment Sequence", y=y)

    seq = data.recruitment_sequence
    if seq:
        # Show up to 15 channels, numbered
        display_count = min(15, len(seq))
        seq_text_lines = []
        for i in range(display_count):
            seq_text_lines.append(f"{i + 1}.  {seq[i]}")
        if len(seq) > display_count:
            seq_text_lines.append(f"    ... ({len(seq) - display_count} more channels)")
        seq_text = "\n".join(seq_text_lines)
    else:
        seq_text = "No recruitment data available."

    ax.text(
        0.10, y, seq_text,
        ha="left", va="top",
        fontsize=9, color=TEXT_COLOR,
        fontfamily="monospace",
        linespacing=1.4,
    )
    # Estimate how much vertical space the sequence took
    n_lines = seq_text.count("\n") + 1
    y -= n_lines * 0.022 + 0.01

    # --- Section 4: Key Findings ---
    y -= 0.01
    findings = []
    if data.earliest_cortical:
        findings.append(f"Earliest cortical onset: {data.earliest_cortical}")
    if data.earliest_thalamic:
        findings.append(f"Earliest thalamic onset: {data.earliest_thalamic}")
    if data.hub_nuclei:
        findings.append(f"Hub nuclei during seizure: {', '.join(data.hub_nuclei)}")
    if data.n_total_tests > 0:
        pct = data.n_significant_tests / data.n_total_tests * 100
        findings.append(
            f"Statistical tests: {data.n_significant_tests}/{data.n_total_tests} "
            f"significant ({pct:.0f}%)"
        )
    if data.ripple_rate_soz is not None and data.ripple_rate_nonsoz is not None:
        findings.append(
            f"HFO ripple rate: SOZ={data.ripple_rate_soz:.2f}/min, "
            f"non-SOZ={data.ripple_rate_nonsoz:.2f}/min"
        )
    if not findings:
        findings.append("No additional findings to report.")

    _draw_key_findings_box(ax, findings, x=0.08, y_start=y)

    _footer(ax, page_num=1, patient_id=data.patient_id)
    pdf.savefig(fig, facecolor=fig.get_facecolor())
    plt.close(fig)


def _render_page2_spectral(
    pdf: PdfPages,
    data: ClinicalReportData,
    figures_dir: Path,
) -> None:
    """Page 2: Spectral overview with SOZ spectrogram and onset raster."""
    pid = data.patient_id
    fig, ax = _new_page(f"Spectral Overview \u2014 Patient {pid}")

    # --- SOZ Spectrogram ---
    y = _section_heading(ax, "SOZ Spectrogram", y=0.90)

    spectrogram_path = figures_dir / f"{pid}_spectrogram_SOZ.png"
    _embed_png(ax, spectrogram_path, x=0.06, y=0.56, width=0.88, height=0.32,
               label="SOZ Spectrogram")

    # --- Onset Raster ---
    y_raster = _section_heading(ax, "Gamma Onset Raster", y=0.54)

    raster_path = figures_dir / f"{pid}_onset_raster.png"
    _embed_png(ax, raster_path, x=0.06, y=0.20, width=0.88, height=0.32,
               label="Onset Raster")

    # --- Onset detection summary ---
    y_summary = _section_heading(ax, "Onset Detection Summary", y=0.18)

    det_pct = (
        data.n_channels_with_onset / data.n_channels_after_preproc * 100
        if data.n_channels_after_preproc > 0 else 0.0
    )
    summary_rows = [
        ("Channels with gamma onset", str(data.n_channels_with_onset)),
        ("Detection rate",
         f"{det_pct:.1f}% ({data.n_channels_with_onset}/{data.n_channels_after_preproc})"),
    ]
    # Add thalamic latency range
    valid_lats = [v for v in data.thalamic_latencies.values() if v is not None]
    if valid_lats:
        summary_rows.append((
            "Thalamic latency range",
            f"{min(valid_lats):.3f} \u2013 {max(valid_lats):.3f} s",
        ))

    _draw_table(
        ax, summary_rows,
        x=0.08, y_start=y_summary,
        col_widths=(0.35, 0.45),
        fontsize=9,
    )

    _footer(ax, page_num=2, patient_id=pid)
    pdf.savefig(fig, facecolor=fig.get_facecolor())
    plt.close(fig)


def _render_page3_connectivity(
    pdf: PdfPages,
    data: ClinicalReportData,
    figures_dir: Path,
) -> None:
    """Page 3: Connectivity and network analysis."""
    pid = data.patient_id
    fig, ax = _new_page(f"Connectivity & Network \u2014 Patient {pid}")

    # --- Connectivity Progression ---
    y = _section_heading(ax, "Connectivity Progression", y=0.90)

    conn_path = figures_dir / f"{pid}_connectivity_progression.png"
    _embed_png(ax, conn_path, x=0.06, y=0.58, width=0.88, height=0.30,
               label="Connectivity Progression")

    # --- Hub Comparison ---
    y_hub = _section_heading(ax, "Thalamic Hub Comparison", y=0.56)

    hub_path = figures_dir / f"{pid}_hub_comparison.png"
    _embed_png(ax, hub_path, x=0.06, y=0.24, width=0.88, height=0.30,
               label="Hub Comparison")

    # --- Statistical Tests Summary ---
    y_stats = _section_heading(ax, "Statistical Tests", y=0.22)

    if data.n_total_tests > 0:
        pct = data.n_significant_tests / data.n_total_tests * 100
        sig_color = SUCCESS_COLOR if pct >= 50 else HIGHLIGHT_COLOR
        stats_rows = [
            ("Total permutation tests", str(data.n_total_tests)),
            ("Significant (p < 0.05)", str(data.n_significant_tests)),
            ("Significance rate", f"{pct:.1f}%"),
        ]
    else:
        sig_color = "#95a5a6"
        stats_rows = [
            ("Total permutation tests", "0"),
            ("Significant (p < 0.05)", "N/A"),
        ]

    _draw_table(
        ax, stats_rows,
        x=0.08, y_start=y_stats,
        col_widths=(0.35, 0.25),
        fontsize=9,
    )

    # Hub nuclei indicator
    if data.hub_nuclei:
        hub_text = "Hub nuclei: " + ", ".join(data.hub_nuclei)
    else:
        hub_text = "No thalamic nuclei classified as hubs"
    ax.text(
        0.55, y_stats - 0.015, hub_text,
        ha="left", va="top",
        fontsize=10, color=TEXT_COLOR, fontweight="bold",
    )

    _footer(ax, page_num=3, patient_id=pid)
    pdf.savefig(fig, facecolor=fig.get_facecolor())
    plt.close(fig)


def _render_page4_thalamic(
    pdf: PdfPages,
    data: ClinicalReportData,
    figures_dir: Path,
) -> None:
    """Page 4: Thalamic analysis — waterfall, fingerprint, PSI flow, features."""
    pid = data.patient_id
    fig, ax = _new_page(f"Thalamic Analysis \u2014 Patient {pid}")

    # --- Recruitment Waterfall ---
    y = _section_heading(ax, "Recruitment Waterfall", y=0.90)

    waterfall_path = figures_dir / f"{pid}_recruitment_waterfall.png"
    _embed_png(ax, waterfall_path, x=0.06, y=0.68, width=0.42, height=0.20,
               label="Recruitment Waterfall")

    # --- Thalamic Fingerprint ---
    ax.text(
        0.56, y, "Thalamic Fingerprint",
        ha="left", va="top",
        fontsize=13, fontweight="bold", color=ACCENT_COLOR,
    )
    fingerprint_path = figures_dir / f"{pid}_thalamic_fingerprint.png"
    _embed_png(ax, fingerprint_path, x=0.52, y=0.68, width=0.42, height=0.20,
               label="Thalamic Fingerprint")

    # --- PSI Flow ---
    y_psi = _section_heading(ax, "Directed Connectivity (PSI Flow)", y=0.66)

    psi_path = figures_dir / f"{pid}_psi_flow.png"
    _embed_png(ax, psi_path, x=0.06, y=0.34, width=0.42, height=0.30,
               label="PSI Flow")

    # --- Thalamic Features Table ---
    ax.text(
        0.56, y_psi, "Thalamic Features",
        ha="left", va="top",
        fontsize=13, fontweight="bold", color=ACCENT_COLOR,
    )

    if data.thalamic_features:
        feat_rows = [
            (_format_feature_name(k), f"{v:.4f}")
            for k, v in data.thalamic_features.items()
        ]
        _draw_table(
            ax, feat_rows,
            x=0.52, y_start=y_psi - 0.025,
            col_widths=(0.28, 0.14),
            header=("Feature", "Value"),
            fontsize=9,
        )
    else:
        ax.text(
            0.56, y_psi - 0.04,
            "No thalamic features computed.",
            ha="left", va="top",
            fontsize=10, color="#666666", fontstyle="italic",
        )

    # --- Latency summary bar at bottom ---
    y_lat = _section_heading(ax, "Nucleus Latency Overview", y=0.30)

    bar_y = 0.14
    bar_height = 0.12
    bar_ax = fig.add_axes([0.10, bar_y, 0.80, bar_height])
    bar_ax.set_facecolor(BG_COLOR)

    nuclei = ["ANT", "PuM", "CM", "MD"]
    valid_latencies = {
        nuc: data.thalamic_latencies.get(nuc)
        for nuc in nuclei
        if data.thalamic_latencies.get(nuc) is not None
    }

    if valid_latencies:
        names = list(valid_latencies.keys())
        values = [valid_latencies[n] for n in names]
        colors = [NUCLEUS_COLORS.get(n, "#95a5a6") for n in names]

        bars = bar_ax.barh(
            range(len(names)), values,
            color=colors, edgecolor=TEXT_COLOR, linewidth=0.5,
            height=0.6, alpha=0.9,
        )
        bar_ax.set_yticks(range(len(names)))
        bar_ax.set_yticklabels(names, fontsize=10, color=TEXT_COLOR)
        bar_ax.set_xlabel("Median Onset Latency (s)", fontsize=9, color=TEXT_COLOR)
        bar_ax.invert_yaxis()

        # Value labels on bars
        for bar_obj, val in zip(bars, values):
            bar_ax.text(
                bar_obj.get_width() + max(values) * 0.02,
                bar_obj.get_y() + bar_obj.get_height() / 2,
                f"{val:.3f}s",
                va="center", fontsize=9, color=TEXT_COLOR,
            )
    else:
        bar_ax.text(
            0.5, 0.5, "No thalamic latencies detected",
            ha="center", va="center",
            fontsize=10, color="#666666", fontstyle="italic",
        )

    bar_ax.tick_params(colors=TEXT_COLOR)
    bar_ax.spines["top"].set_visible(False)
    bar_ax.spines["right"].set_visible(False)
    bar_ax.spines["bottom"].set_color(TEXT_COLOR)
    bar_ax.spines["left"].set_color(TEXT_COLOR)

    _footer(ax, page_num=4, patient_id=pid)
    pdf.savefig(fig, facecolor=fig.get_facecolor())
    plt.close(fig)


def _format_feature_name(raw_name: str) -> str:
    """Convert a snake_case feature name to a human-readable label."""
    return raw_name.replace("_", " ").title()


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def generate_clinical_report(
    report_data: ClinicalReportData,
    figures_dir: Path,
    save_path: Path,
) -> Path:
    """Generate a multi-page clinical PDF report for a single patient.

    Parameters
    ----------
    report_data : ClinicalReportData
        All scalar data needed for the report.
    figures_dir : Path
        Directory containing the per-patient PNG figures (e.g., ``figures/``).
        Expected files use the naming convention ``{patient_id}_*.png``.
    save_path : Path
        Output path for the generated PDF file (e.g.,
        ``results/P01_clinical_report.pdf``).

    Returns
    -------
    Path
        The path to the saved PDF file.
    """
    figures_dir = Path(figures_dir)
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    with PdfPages(str(save_path)) as pdf:
        _render_page1_summary(pdf, report_data)
        _render_page2_spectral(pdf, report_data, figures_dir)
        _render_page3_connectivity(pdf, report_data, figures_dir)
        _render_page4_thalamic(pdf, report_data, figures_dir)

    plt.close("all")
    return save_path
