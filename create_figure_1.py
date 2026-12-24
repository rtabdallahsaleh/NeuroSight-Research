"""Generate the manuscript's study-design flowchart using the audited counts.

Run:
    python -m pip install matplotlib
    python create_figure_1.py

Output: manuscript_figures/Figure_01_study_design.{pdf,svg,png,tiff}
No MRI images, model predictions, or private patient data are read.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUTPUT = Path(__file__).resolve().parent / "manuscript_figures"
OUTPUT.mkdir(parents=True, exist_ok=True)

# Counts from the Option B development audit and frozen external protocol.
initial = 7200
train = 5495
val = 1374
retained = train + val
excluded = initial - retained
external_raw = {"Glioma": 495, "Meningioma": 136,
                "Pituitary tumor": 136, "No tumor": 101}
external_removed = 3
external_total = sum(external_raw.values()) - external_removed
assert (retained, excluded, external_total) == (6869, 331, 865)

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9,
    "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
    "savefig.facecolor": "white",
})

fig, ax = plt.subplots(figsize=(7.15, 6.35))
fig.subplots_adjust(left=.028, right=.972, top=.985, bottom=.025)
ax.set_xlim(0, 10)
ax.set_ylim(0, 10)
ax.axis("off")
ink = "#172B39"
blue = "#235578"
teal = "#20776E"
gray = "#54636B"

def box(cx, cy, w, h, title, body, edge=blue, fill="#F2F6F9", body_size=8.1):
    patch = FancyBboxPatch((cx-w/2, cy-h/2), w, h,
                           boxstyle="round,pad=0.035,rounding_size=0.10",
                           facecolor=fill, edgecolor=edge, linewidth=1.05)
    ax.add_patch(patch)
    ax.text(cx, cy+h/2-.19, title, ha="center", va="top", color=ink,
            fontsize=9.0, fontweight="semibold")
    ax.text(cx, cy-.12, body, ha="center", va="center", color=ink,
            fontsize=body_size, linespacing=1.28)
    return (cx, cy, w, h)

def arrow(a, b, color=gray):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=10,
                                 linewidth=1.05, color=color,
                                 shrinkA=3, shrinkB=3))

def link(a, b, color=gray):
    x, y, _, h = a
    x2, y2, _, h2 = b
    arrow((x, y-h/2), (x2, y2+h2/2), color)

L, R, W = 2.48, 7.52, 4.64
ax.text(L, 9.80, "A  Model development", ha="center", va="center",
        fontsize=11, fontweight="bold", color=blue)
ax.text(R, 9.80, "B  External evaluation data", ha="center", va="center",
        fontsize=11, fontweight="bold", color=teal)

a1 = box(L, 8.90, W, 1.15, "Public development dataset",
         f"{initial:,} MRI images\nFour classification categories")
a2 = box(L, 7.45, W, 1.15, "Image-similarity audit",
         f"{excluded:,} images excluded\n{retained:,} images retained")
a3 = box(L, 6.00, W, 1.15, "Similarity-grouped split (80:20)",
         f"Training: {train:,} images\nValidation: {val:,} images")
a4 = box(L, 4.48, W, 1.23, "Two-stage model training",
         "EfficientNetB1 + EfficientNetB2\nSeeds 42, 59 and 76")
a5 = box(L, 2.89, W, 1.28, "Freeze selected model and settings",
         "Seed 76; two inference views\nCalibrated tumor threshold: 0.53")
for a, b in zip([a1,a2,a3,a4], [a2,a3,a4,a5]):
    link(a,b,blue)

external_fill = "#EFF7F5"
b1 = box(R, 8.54, W, 1.87, "Four external cohorts (n = 868)",
         "UCSF-PDGM: 495 glioma\nBraTS 2023 MEN: 136 meningioma\n"
         "UCL pituitary: 136 pituitary tumor\nMindboggle-101: 101 no tumor",
         teal, external_fill, 7.8)
b2 = box(R, 6.60, W, 1.25, "Overlap screening and review",
         "3 records excluded: 2 duplicate or\nnear-duplicate records; 1 template",
         teal, external_fill)
b3 = box(R, 4.91, W, 1.25, "Retained external records",
         f"n = {external_total:,}; representative MRI slices\n98 no-tumor records retained",
         teal, external_fill)
b4 = box(R, 2.89, W, 1.28, "Freeze external evaluation protocol",
         "Verify image and model integrity\nNo external fitting or tuning",
         teal, external_fill)
for a,b in zip([b1,b2,b3],[b2,b3,b4]):
    link(a,b,teal)

# The two lanes converge only after model and evaluation protocol freezing.
final = box(5.00, 1.04, 8.1, 1.32, "Frozen-model external evaluation (n = 865)",
            "Primary endpoint: four-class macro-F1\nSecondary metrics and 95% bootstrap confidence intervals",
            edge="#334852", fill="#F1F3F4", body_size=8.3)
for a,c in [(a5,blue),(b4,teal)]:
    arrow((a[0],a[1]-a[3]/2), (a[0],final[1]+final[3]/2), c)

ax.text(5.0, .12, "Image-similarity screening cannot establish patient-level independence.",
        ha="center", va="center", fontsize=7.5, color=gray)

for ext, kwargs in [("pdf", {}), ("svg", {}), ("png", {"dpi": 300}),
                    ("tiff", {"dpi": 600, "pil_kwargs": {"compression": "tiff_lzw"}})]:
    path = OUTPUT / f"Figure_01_study_design.{ext}"
    fig.savefig(path, **kwargs)
    print(f"Saved: {path}")
plt.close(fig)
