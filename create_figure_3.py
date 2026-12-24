"""Create Figure 3: architecture of the frozen NeuroSight classification pipeline.

Run: python create_figure_3.py
Outputs PDF, SVG, 300-dpi PNG, and 600-dpi TIFF under manuscript_figures/.
The diagram uses the verified final-selected seed-76 configuration. It
checks local pipeline_meta.json if present, and never loads MRI images
or executes model inference.
"""
from pathlib import Path
import json
import math
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "manuscript_figures"
OUTPUT.mkdir(parents=True, exist_ok=True)
META_PATH = ROOT / "option_b_models" / "final_selected_model" / "pipeline_meta.json"

# Values recorded in the frozen seed-76 configuration.
TB, TS, THRESHOLD, VIEWS, SEED = 0.95, 0.80, 0.53, 2, 76
if META_PATH.exists():
    meta = json.loads(META_PATH.read_text(encoding="utf-8"))
    expected = {
        "binary_temperature": TB, "subtype_temperature": TS,
        "tumor_threshold": THRESHOLD, "tta_views": VIEWS,
        "seed": SEED, "pipeline_decision_mode": "hard_gate",
    }
    for key, val in expected.items():
        actual = meta.get(key)
        matches = (isinstance(actual, (int, float)) and
                   math.isclose(actual, val, abs_tol=1e-8)) if isinstance(val, float) else actual == val
        if not matches:
            raise ValueError(f"Unexpected frozen setting {key}: {actual!r}; expected {val!r}")
    print("Verified diagram settings against local pipeline_meta.json.")
else:
    print("Using the verified seed-76 settings embedded in the diagram.")

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9,
    "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
    "savefig.facecolor": "white",
})
fig, ax = plt.subplots(figsize=(7.15, 6.08))
fig.subplots_adjust(left=.027, right=.973, top=.985, bottom=.025)
ax.set_xlim(0, 10)
ax.set_ylim(0, 10)
ax.axis("off")
ink = "#20313B"
gray = "#54636B"
blue = "#235578"
teal = "#20776E"
muted = "#EFF2F4"
blue_fill = "#F2F6F9"
teal_fill = "#EFF7F5"


def box(cx, cy, w, h, title, body, edge=gray, fill=muted,
        title_size=9.3, body_size=8.2):
    ax.add_patch(FancyBboxPatch(
        (cx-w/2, cy-h/2), w, h,
        boxstyle="round,pad=0.028,rounding_size=0.10",
        facecolor=fill, edgecolor=edge, linewidth=1.05))
    ax.text(cx, cy+h/2-.17, title, ha="center", va="top", color=ink,
            fontsize=title_size, fontweight="semibold")
    ax.text(cx, cy-.11, body, ha="center", va="center", color=ink,
            fontsize=body_size, linespacing=1.26)
    return cx, cy, w, h


def top(b): return b[1] + b[3]/2
def bottom(b): return b[1] - b[3]/2


def arrow(a, b, color=gray):
    ax.add_patch(FancyArrowPatch(
        a, b, arrowstyle="-|>", mutation_scale=10.5,
        linewidth=1.1, color=color, shrinkA=2.2, shrinkB=2.2))


def segment(points, color=gray):
    xs, ys = zip(*points)
    ax.plot(xs, ys, color=color, lw=1.1, solid_capstyle="round")


def vertical(a, b, color=gray):
    arrow((a[0], bottom(a)), (b[0], top(b)), color)


L, R, W = 2.49, 7.51, 4.65
inp = box(5, 9.30, 9.65, 1.05,
          "Preprocessed MRI image (224 × 224 × 3)",
          "Two inference views: original image and horizontal flip")
left = box(L, 7.48, W, 1.76,
           "Stage I  •  Tumor detection",
           "EfficientNetB1 backbone\nImageNet initialization\nGlobal average pooling → BN → dropout\nDense (1), sigmoid",
           blue, blue_fill)
right = box(R, 7.48, W, 1.76,
            "Stage II  •  Tumor subtype",
            "EfficientNetB2 backbone\nImageNet initialization\nGlobal average pooling → BN → dropout\nDense (3), softmax",
            teal, teal_fill)
# Fork to both models for every inference view.
fork_y = 8.52
segment([(5, bottom(inp)), (5, fork_y), (L, fork_y)])
segment([(5, fork_y), (R, fork_y)])
arrow((L, fork_y), (L, top(left)), blue)
arrow((R, fork_y), (R, top(right)), teal)

avg_left = box(L, 5.45, W, 1.60,
               "Average views and calibrate",
               f"Binary temperature T = {TB:.2f}\nCalibrated tumor probability p",
               blue, blue_fill)
avg_right = box(R, 5.45, W, 1.60,
                "Average views and calibrate",
                f"Subtype temperature T = {TS:.2f}\nConditional probabilities s\nGlioma • meningioma • pituitary",
                teal, teal_fill)
vertical(left, avg_left, blue)
vertical(right, avg_right, teal)

# Both calibrated model outputs are used by both output pathways.
shared = box(5, 3.55, 9.65, 1.04,
             "Calibrated binary and subtype outputs",
             "Both models are evaluated for every input image")
arrow((L, bottom(avg_left)), (L, top(shared)), blue)
arrow((R, bottom(avg_right)), (R, top(shared)), teal)
score = box(L, 1.48, W, 1.68,
            "Four-class probability scores",
            "No tumor: 1 − p\nEach tumor subtype: p × conditional score\nNormalize the four scores",
            gray, "#F3F5F6", body_size=8.0)
gate = box(R, 1.48, W, 1.68,
           "Final class (hard gate)",
           f"p < {THRESHOLD:.2f}: No tumor\np ≥ {THRESHOLD:.2f}: Highest subtype score\nGlioma • meningioma • pituitary",
           gray, "#F3F5F6", body_size=8.0)
arrow((L, bottom(shared)), (L, top(score)))
arrow((R, bottom(shared)), (R, top(gate)))
ax.text(5, .27,
        "BN, batch normalization. Final label is determined by the gate, not by the maximum four-class score.",
        ha="center", va="center", color=gray, fontsize=7.3)

for ext, kwargs in [
        ("pdf", {}), ("svg", {}), ("png", {"dpi": 300}),
        ("tiff", {"dpi": 600, "pil_kwargs": {"compression": "tiff_lzw"}})]:
    path = OUTPUT / f"Figure_03_model_architecture.{ext}"
    fig.savefig(path, **kwargs)
    print(f"Saved: {path}")
plt.close(fig)
