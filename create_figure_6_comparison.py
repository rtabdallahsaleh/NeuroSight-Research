"""NeuroSight | Section 3.4, Table 7 and Figure 6.

PowerShell: python .\\create_figure_6_comparison.py
Dependencies: NumPy, Matplotlib, Pillow. No training, image upload or network.
The script checks for the two original NPZ prediction files under the project
root. It verifies any file it finds and computes all results from its labels
and scores. For a missing default file it uses the verified aggregate counts
and the recorded AUROCs below. Explicit paths are required to
exist. Exports include a vector PDF, editable SVG, 600 dpi PNG and LZW TIFF.
"""
import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parent
BASE = "Figure_06_performance_comparison"
CLASSES = ("Glioma", "Meningioma", "No tumor", "Pituitary")
COHORTS = ("Internal validation", "External evaluation")
HASHES = ("1c22b1e8cecbd69e92ec6cac0bc5f7d82bd9de167cc2fe9cedc2cb93d10c9969",
          "47a240a31a5b49b76d8c49fd85a818c5ad0df477c1ff23d8720f25af8b31e140")
# Fixed class order, rows are reference labels, columns are model predictions.
MATRICES = np.array([
    [[290, 42, 12, 11], [31, 242, 10, 53], [3, 7, 313, 8], [4, 7, 0, 341]],
    [[84, 133, 278, 0], [14, 94, 28, 0], [8, 32, 51, 7], [49, 29, 11, 47]]
], dtype=int)
# Macro one-vs-rest AUROC and binary AUROC from the two frozen reports.
# AUROC cannot be recovered from a confusion matrix.
AREAS = np.array([[0.9678934844413376, 0.9944964704996336],
                  [0.7154991707226208, 0.5928478301359656]])
METRICS = ("Four-class accuracy", "Macro-F1", "Four-class macro-AUROC",
           "Binary sensitivity", "Binary specificity", "Binary AUROC")
RATES = (True, False, False, True, True, False)
ERRORS = ("Tumor subtype error", "Tumor to no tumor", "No tumor to tumor")

def binary_auc(target, score):
    """Empirical concordance with half credit for ties."""
    pos = score[target]
    neg = np.sort(score[~target])
    lo = np.searchsorted(neg, pos, side="left")
    hi = np.searchsorted(neg, pos, side="right")
    return float(np.mean((lo + hi) / (2.0 * len(neg))))

def source(k, supplied):
    if supplied is None:
        if k == 0:
            options = [ROOT / "option_b_models" / folder / "validation_predictions_2_view.npz"
                       for folder in ("final_selected_model", "seed_76")]
        else:
            options = [ROOT / "external_data" / "external_results_v1" / "external_predictions.npz"]
        supplied = next((p for p in options if p.is_file()), None)
    if supplied is None:
        print(COHORTS[k] + ": using the verified counts and reported AUROCs.")
        return MATRICES[k].copy(), AREAS[k].copy()
    path = Path(supplied).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != HASHES[k]:
        raise ValueError(f"Unexpected prediction archive for {COHORTS[k]}: {path}")
    with np.load(path, allow_pickle=False) as z:
        y = z["y_true"].astype(int)
        pred = z["predictions"].astype(int)
        scores = z["probabilities"]
        raw = np.clip(z["binary_raw"], 1e-6, 1.-1e-6)
        b = 1. / (1. + np.exp(-np.log(raw/(1.-raw)) / 0.95))
        sub = z["subtype_raw"]
        if k == 1:
            np.testing.assert_allclose(b, z["binary_calibrated"], atol=3e-7)
        gate_labels = np.where(b >= 0.53, np.array([0, 1, 3])[sub.argmax(axis=1)], 2)
        np.testing.assert_array_equal(pred, gate_labels)
        np.testing.assert_allclose(scores[:, 2], 1.-b, atol=3e-7)
    cm = np.bincount(4*y+pred, minlength=16).reshape(4, 4)
    np.testing.assert_array_equal(cm, MATRICES[k])
    areas = np.array([np.mean([binary_auc(y == j, scores[:, j]) for j in range(4)]),
                      binary_auc(y != 2, b)])
    np.testing.assert_allclose(areas, AREAS[k], atol=1e-12, rtol=0)
    print(f"{COHORTS[k]}: verified {len(y):,} records, decision rule, counts and AUROCs.")
    return cm, areas

def calculate(cm, areas):
    support = cm.sum(axis=1)
    assigned = cm.sum(axis=0)
    hit = np.diag(cm)
    row = cm / support[:, None]
    f1 = 2 * hit / (support + assigned)
    fn = assigned[2] - hit[2]
    fp = support[2] - hit[2]
    error_n = int(cm.sum() - hit.sum())
    subtype = cm[np.ix_([0,1,3],[0,1,3])]
    types = np.array([subtype.sum() - np.trace(subtype), fn, fp])
    if types.sum() != error_n:
        raise ValueError("Error partition is incomplete.")
    result = np.array([hit.sum()/cm.sum(), f1.mean(), areas[0],
                       1. - fn/(cm.sum()-support[2]), hit[2]/support[2], areas[1]])
    return dict(overall=result, row=row, recall=np.diag(row),
                counts=types, shares=types/error_n, errors=error_n)

def export_tables(out, data):
    internal, external = data
    def save(name, rows):
        with (out/name).open("w", newline="", encoding="utf-8-sig") as dest:
            csv.writer(dest).writerows(rows)
    summary = [["Metric", "Internal", "External", "External minus internal", "Unit of change"]]
    for label,rate,a,b in zip(METRICS,RATES,internal["overall"],external["overall"]):
        if rate:
            summary.append([label+" (%)",f"{100*a:.2f}",f"{100*b:.2f}",
                            f"{100*(b-a):+.2f}","percentage points"])
        else:
            summary.append([label,f"{a:.4f}",f"{b:.4f}",f"{b-a:+.4f}","score units"])
    save("Table_07_performance_comparison.csv", summary)
    matrix = [["Reference class","Predicted class","Internal row (%)","External row (%)",
               "External minus internal (percentage points)"]]
    for i, true in enumerate(CLASSES):
        for j, pred in enumerate(CLASSES):
            a,b = (d["row"][i,j] for d in data)
            matrix.append([true,pred,f"{100*a:.4f}",f"{100*b:.4f}",f"{100*(b-a):+.4f}"])
    save(BASE+"_class_changes.csv",matrix)
    types = [["Type of error","Internal n","Internal error share (%)","External n",
              "External error share (%)","External minus internal (percentage points)"]]
    for k, name in enumerate(ERRORS):
        a,b = (d["shares"][k] for d in data)
        types.append([name,internal["counts"][k],f"{100*a:.2f}",external["counts"][k],
                      f"{100*b:.2f}",f"{100*(b-a):+.2f}"])
    save(BASE+"_error_types.csv",types)

INK, SLATE = "#142E41", "#425B6B"
NAVY, ORANGE = "#164C73", "#A84412"
LINE, GRID = "#BFCFD8", "#DDE5EA"
COLORS = (NAVY, ORANGE)
# Use independent hues for the sign of differences in panel C.
DIVERGE = LinearSegmentedColormap.from_list("pp_change",
    ["#553477","#A09AC8","#F8F8F7","#6DB7AC","#005B56"],N=1025)
W,H = 540,397

def signed(v, nd=1):
    return f"{v:+.{nd}f}".replace("-", "−")

def plot(data,out):
    plt.rcParams.update({"font.family":"DejaVu Sans","svg.fonttype":"none",
                         "pdf.fonttype":42, "ps.fonttype":42,
                         "svg.hashsalt":"NeuroSightFig6","savefig.facecolor":"white"})
    fig=plt.figure(figsize=(W/72,H/72),facecolor="white")
    ax=fig.add_axes([0,0,1,1])
    ax.set(xlim=(0,W),ylim=(H,0))
    ax.axis("off")
    def text(x,y,label,size=8,color=INK,weight="normal",align="left",**kwargs):
        return ax.text(x,y,str(label),fontsize=size,color=color,fontweight=weight,
                       ha=align,va="center",**kwargs)
    def line(x1,y1,x2,y2,color=LINE,lw=.65,zorder=1):
        ax.plot([x1,x2],[y1,y2],color=color,lw=lw,solid_capstyle="butt",zorder=zorder)
    def rect(x,y,w,h,fill,**kwargs):
        ax.add_patch(Rectangle((x,y),w,h,fc=fill,ec='none',**kwargs))
    def marker(x,y,k):
        ax.plot(x,y,marker=("o","D")[k],ms=(6.1,5.65)[k],ls="none",
                color=COLORS[k],mec="white",mew=.63,zorder=6)
    def title(x,y,letter,label):
        text(x,y,letter,12,NAVY,"bold")
        text(x+17,y,label,10.2,INK,"bold")
    # One legend applies to A, B and D.
    for k,x in enumerate([104,297]):
        marker(x,10,k)
        text(x+9,10,f"{COHORTS[k]} (n = {MATRICES[k].sum():,})",8.5,COLORS[k],"bold")
    line(4,23,W-4,23)
    line(270,31,270,177)
    line(4,185,W-4,185)
    line(270,194,270,H-6)
    title(4,37,"A","Overall performance")
    title(280,37,"B","Recall by reference class")
    # All pairs use the full 0–1 range, formatted as percentages for recall.
    def pairs(xlabel, left, right, names, values, is_rate=False):
        for k in range(5):
            x=left+(right-left)*k/4
            line(x,52,x,155,GRID,.6)
            tick=f"{k*25}%" if is_rate else ("0","0.25","0.50","0.75","1.00")[k]
            text(x,166,tick,7.45,SLATE,"normal","center")
        for i,name in enumerate(names):
            y=64+26*i
            text(xlabel,y,name,7.85)
            line(left,y,right,y,GRID,.55)
            loc=left+(right-left)*values[:,i]
            line(loc[0],y,loc[1],y,"#94A6B1",1.55,2)
            for k in (0,1):
                # Separate the meningioma markers slightly so both remain visible.
                offset=(-1.35 if k==0 else 1.35) if abs(loc[1]-loc[0])<6 else 0
                marker(loc[k],y+offset,k)
                label=f"{values[k,i]:.1%}" if is_rate else f"{values[k,i]:.4f}"
                text(loc[k],y+(-8.4 if k==0 else 8.4),label,7.5,COLORS[k],"bold","center",
                     bbox={"fc":"white","ec":"none","pad":.25})
        line(left,156,right,156,SLATE,.55)
    pairs(4,87,249,("Accuracy","Macro-F1","Macro-AUROC","Binary AUROC"),
          np.array([d["overall"][[0,1,2,5]] for d in data]))
    pairs(280,352,518,CLASSES,np.stack([d["recall"] for d in data]),True)

    # Each signed cell compares two conditional percentages, not raw counts.
    title(4,201,"C","Change in predictions")
    text(4,218,"External minus internal, in percentage points",7.75,SLATE)
    x0, cw, y0, rh=65,49.6,254,24
    text(x0+2*cw,232,"Predicted class",7.8,SLATE,"bold","center")
    line(x0,238,x0+4*cw,238)
    text(4,246,"Reference",7.7,SLATE,"bold")
    delta=(data[1]["row"]-data[0]["row"])*100
    for i,c in enumerate(CLASSES):
        text(x0+(i+.5)*cw,246,c,7.12,INK,"normal","center")
        text(4,y0+(i+.5)*rh,c,7.85)
        for j in range(4):
            v=delta[i,j]
            rgb=np.asarray(DIVERGE((v+70.)/140.)[:3])
            lum=np.dot(np.where(rgb<.04045,rgb/12.92,((rgb+.055)/1.055)**2.4),
                       [.2126,.7152,.0722])
            fg="white" if lum<.18 else ("#02090D" if lum<.32 else INK)
            rect(x0+j*cw+.7,y0+i*rh+.7,cw-1.4,rh-1.4,rgb)
            text(x0+(j+.5)*cw,y0+(i+.5)*rh,signed(v),8.7,fg,
                 "bold" if i==j else "normal","center")
    start,length=20,227
    for k in range(200):
        rect(start+length*k/200,363,length/200+.1,5.8,DIVERGE(k/199))
    for k,v in enumerate([-70,-35,0,35,70]):
        x=start+k*length/4
        line(x,369,x,371,SLATE,.45)
        text(x,378,signed(v,0) if v else "0",7.6,SLATE,"normal","center")

    # Three mutually exclusive categories. Denominator = all errors per cohort.
    title(280,201,"D","Composition of errors")
    text(280,218,f"All errors: {data[0]['errors']} internal and {data[1]['errors']} external",7.75,SLATE)
    start,span=282,171
    for k in range(5):
        x=start+span*k/4
        line(x,237,x,365,GRID,.55)
        text(x,378,f"{k*25}%",7.3,SLATE,"normal","center")
    text(534,235,"Errors, n (%)",7.45,SLATE,"bold","right")
    for i,label in enumerate(["Tumor subtype error","Tumor → no tumor","No tumor → tumor"]):
        y=236+45*i
        text(start,y,label,8.15,INK,"bold",bbox=dict(fc="white",ec="none",pad=.7))
        for k,d in enumerate(data):
            yy=y+13+12*k
            share=d["shares"][i]
            count=d["counts"][i]
            rect(start,yy-3.7,span,7.4,"#F0F4F6",zorder=.35)
            rect(start,yy-3.7,span*share,7.4,COLORS[k],zorder=2)
            text(534,yy,f"{count} ({share:.1%})",8.0,COLORS[k],"bold","right")
    line(start,365,start+span,365,SLATE,.55)
    for ext,kw in [("pdf",{"metadata":{"Title":"Internal and external MRI classification performance",
                                       "Subject":"NeuroSight, frozen seed 76, two-view model"}}),
                   ("svg",{}),("png",{"dpi":600}),
                   ("tiff",{"dpi":600,"pil_kwargs":{"compression":"tiff_lzw"}})]:
        fig.savefig(out/f"{BASE}.{ext}",**kw)
    plt.close(fig)

def main():
    ap=argparse.ArgumentParser(description="Reproduce NeuroSight Figure 6 and Table 7.")
    ap.add_argument("--internal",type=Path,help="Frozen two-view development validation NPZ")
    ap.add_argument("--external",type=Path,help="Frozen external prediction NPZ")
    ap.add_argument("--out",type=Path,default=ROOT/"manuscript_figures")
    args=ap.parse_args()
    data=[calculate(*source(k,supplied)) for k,supplied in enumerate([args.internal,args.external])]
    out=args.out.expanduser().resolve()
    out.mkdir(exist_ok=True,parents=True)
    export_tables(out,data)
    plot(data,out)
    print(f"Saved Figure 6, Table 7 and supporting CSVs to {out}")

if __name__=="__main__":
    main()
