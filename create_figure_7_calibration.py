"""NeuroSight: reproduce Section 3.5, Table 8 and Figure 7.

In PowerShell run: python .\\create_figure_7_calibration.py
Requires NumPy, Matplotlib and Pillow. No network or model inference.
Defaults to the frozen NPZ archives if found beside this script in the
project folders. Otherwise uses the verified aggregate summaries below.
Explicit --internal and --external paths must match the study archives.
The figure and CSV files go in manuscript_figures unless --out is given.
"""
import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parent
NAME = "Figure_07_calibration_and_errors"
COHORTS = ("Internal validation", "External evaluation")
HASHES = ("1c22b1e8cecbd69e92ec6cac0bc5f7d82bd9de167cc2fe9cedc2cb93d10c9969",
          "47a240a31a5b49b76d8c49fd85a818c5ad0df477c1ff23d8720f25af8b31e140")
LABELS = ("Adaptive ECE", "Multiclass Brier score", "Negative log-likelihood")
BINS = 15
CUTOFF = 0.53

def path_for(k, custom):
    if custom is not None:
        path = Path(custom).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(path)
        return path
    if k == 0:
        candidates = [ROOT/"option_b_models"/sub/"validation_predictions_2_view.npz"
                      for sub in ("final_selected_model", "seed_76")]
    else:
        candidates = [ROOT/"external_data"/"external_results_v1"/"external_predictions.npz"]
    return next((path for path in candidates if path.is_file()), None)

def roc_counts(target, score):
    """Collapse identical scores first, then remove only collinear vertices."""
    unique, inv = np.unique(score, return_inverse=True)
    inv = inv.ravel()
    def cumulative(ix):
        return np.cumsum(np.bincount(inv[ix], minlength=len(unique))[::-1])
    fp = np.r_[0, cumulative(~target)]
    tp = np.r_[0, cumulative(target)]
    dx, dy = np.diff(fp), np.diff(tp)
    keep = np.r_[True, dx[:-1]*dy[1:] != dy[:-1]*dx[1:], True]
    xy = np.column_stack([fp[keep], tp[keep]])
    auc = np.sum(np.diff(fp)*(tp[1:]+tp[:-1]))/(2*fp[-1]*tp[-1])
    return xy.tolist(), float(auc)

def bins_and_metrics(conf, ok, sq, nll):
    # Keep the original float32 confidence reduction for parity with the study.
    chunks = np.array_split(np.argsort(conf), BINS)
    points = [[len(ix), float(conf[ix].mean()), int(ok[ix].sum())] for ix in chunks]
    ece = sum(n/len(ok) * abs(c-hits/n) for n, c, hits in points)
    return points, [float(ece), float(sq.mean()), float(nll.mean())]

def calculate(path,k):
    if hashlib.sha256(path.read_bytes()).hexdigest() != HASHES[k]:
        raise ValueError(f"Unexpected archive for {COHORTS[k]}: {path}")
    with np.load(path,allow_pickle=False) as z:
        y, pred = z["y_true"].astype(int), z["predictions"].astype(int)
        q = z["probabilities"]
        raw = np.clip(z["binary_raw"],1.e-6,1.-1.e-6)
        binary = 1./(1.+np.exp(-np.log(raw/(1.-raw))/.95))
        if k == 1:
            np.testing.assert_allclose(binary,z["binary_calibrated"],atol=3.e-7)
            binary = z["binary_calibrated"]
        subtype = np.array([0,1,3])[z["subtype_raw"].argmax(1)]
        np.testing.assert_array_equal(pred, np.where(binary>=CUTOFF,subtype,2))
        np.testing.assert_allclose(q.sum(axis=1),1.,atol=3.e-7)
    n = len(y)
    # The hard decision rule may select a label other than argmax(q).
    conf = q[np.arange(n),pred]
    ok = (pred == y)
    sq = np.sum((q - np.eye(4)[y])**2,axis=1)
    nll = -np.log(np.clip(q[np.arange(n),y].astype('float64'),1.e-12,1.))
    groups, metrics = bins_and_metrics(conf,ok,sq,nll)
    hist = np.histogram(conf,bins=np.linspace(0,1,11))[0].tolist()
    quants = [[int(ix.sum()), *np.percentile(conf[ix].astype(float),[10,25,50,75,90]).tolist()]
              for ix in (ok,~ok)]
    target = (y != 2)
    roc, auc = roc_counts(target,binary)
    called = (binary >= CUTOFF)
    operating = [int(np.sum(called & ~target)), int(np.sum(called & target))]
    results = dict(n=n,correct=int(ok.sum()),mean=float(conf.astype(float).mean()),
                   metrics=metrics,bins=groups,hist=hist,quantiles=quants,
                   roc=roc,auc=auc,operating=operating)
    if k == 1:
        # Same resampling order and settings as the frozen external protocol.
        rng = np.random.default_rng(2026)
        classes = [np.flatnonzero(y==j) for j in range(4)]
        samples = np.empty((2000,3))
        for rep in range(2000):
            ix = np.concatenate([rng.choice(g,size=len(g),replace=True) for g in classes])
            samples[rep] = bins_and_metrics(conf[ix],ok[ix],sq[ix],nll[ix])[1]
        results["bounds"] = np.percentile(samples,[2.5,97.5],axis=0).T.tolist()
    return results

def inputs(k,custom):
    initial = ARCHIVE[k]
    path = path_for(k,custom)
    if path is None:
        print(f"{COHORTS[k]}: using verified aggregate summaries.")
        return initial
    d = calculate(path,k)
    for key in ("n","correct","hist","operating"):
        np.testing.assert_array_equal(d[key],initial[key])
    for key in ("metrics","auc","mean","bins","quantiles","bounds"):
        if key in d:
            np.testing.assert_allclose(d[key],initial[key],atol=5e-7,rtol=0)
    print(f"{COHORTS[k]}: verified {d['n']:,} predictions and reproduced the metrics.")
    return d

def export(out, data):
    def writer(filename, rows):
        with (out/filename).open('w',newline='',encoding='utf-8-sig') as f:
            csv.writer(f).writerows(rows)
    summary = [["Metric","Internal","External","External CI lower","External CI upper","External minus internal"]]
    for label,a,b,(lo,hi) in zip(LABELS,data[0]["metrics"],data[1]["metrics"],data[1]["bounds"]):
        summary.append([label, *(f"{x:.4f}" for x in (a,b,lo,hi)),f"{b-a:+.4f}"])
    writer("Table_08_calibration.csv",summary)
    rel = [["Cohort","Group","Images","Correct","Mean label score","Observed accuracy"]]
    h = [["Cohort","Lower bound","Upper bound","Images","Proportion"]]
    stats = [["Cohort","Outcome","Images","P10","P25","Median","P75","P90"]]
    rc = [["Cohort","False positive rate","True positive rate"]]
    overall = [["Cohort","Mean confidence","Accuracy","Binary AUROC","Threshold","FPR","TPR"]]
    for cohort,d in zip(COHORTS,data):
        for i,(n,score,correct) in enumerate(d["bins"]):
            rel.append([cohort,i+1,n,correct,score,correct/n])
        for i,n in enumerate(d["hist"]):
            h.append([cohort,i/10,(i+1)/10,n,n/d['n']])
        for outcome,row in zip(("Correct","Incorrect"),d["quantiles"]):
            stats.append([cohort,outcome,*row])
        scale=np.asarray(d["roc"][-1],dtype=float)
        for row in np.asarray(d["roc"])/scale:
            rc.append([cohort,*row])
        overall.append([cohort,d["mean"],d["correct"]/d["n"],d["auc"],CUTOFF,
                        *(np.asarray(d["operating"])/scale)])
    for suffix,rows in (("reliability",rel),("histogram",h),("quantiles",stats),
                        ("roc",rc),("summary",overall)):
        writer(NAME+"_"+suffix+".csv",rows)

INK, SLATE, GRID, RULE = "#142E41", "#425B6B", "#DDE5EA", "#BFCFD8"
NAVY, RUST = "#164C73", "#A84412"
COLORS=(NAVY,RUST)
W,H=540,431

def draw(out,data):
    plt.rcParams.update({"font.family":"DejaVu Sans","svg.fonttype":"none",
                         "pdf.fonttype":42, "ps.fonttype":42,
                         "path.simplify":False,"svg.hashsalt":"NeuroSightFig7","savefig.facecolor":"white"})
    fig=plt.figure(figsize=(W/72,H/72),facecolor="white")
    page=fig.add_axes([0,0,1,1])
    page.set(xlim=(0,W),ylim=(H,0))
    page.set_axis_off()
    def text(x,y,msg,size=8,color=INK,weight="normal",align="left",**kw):
        return page.text(x,y,str(msg),fontsize=size,color=color,fontweight=weight,
                         ha=align,va="center",**kw)
    def line(x1,y1,x2,y2,color=RULE,lw=.65):
        page.plot([x1,x2],[y1,y2],color=color,lw=lw,solid_capstyle='butt')
    def heading(x,y,lbl,title):
        text(x,y,lbl,12,NAVY,'bold')
        text(x+17,y,title,10.25,INK,'bold')
    def point(ax,x,y,k,size):
        ax.plot(x,y,ls="none",color=COLORS[k],marker=("o","D")[k],
                ms=size,mec="white",mew=.52,clip_on=False,zorder=6)
    def plane(x1,y1,x2,y2,limit=1.0,horizontal=False):
        ax=fig.add_axes([x1/W,(H-y2)/H,(x2-x1)/W,(y2-y1)/H])
        ax.set_xlim(0,1)
        ax.set_ylim(0,limit)
        for name,sp in ax.spines.items():
            sp.set_visible(name in ("left","bottom"))
            sp.set_color(SLATE)
            sp.set_linewidth(.6)
        ticks=np.linspace(0,1,6)
        ax.set_xticks(ticks,[f"{t:.0%}" for t in ticks])
        yticks=np.linspace(0,.60,7) if limit==.60 else ticks
        ax.set_yticks(yticks,[f"{t:.0%}" for t in yticks])
        ax.tick_params(length=0,pad=3.8,colors=SLATE,labelsize=7.3)
        ax.set_axisbelow(True)
        ax.grid(True,axis="y" if horizontal else "both",color=GRID,lw=.55)
        return ax
    def axis_labels(ax,x,y):
        ax.set_xlabel(x,fontsize=8.1,color=INK,labelpad=4.4)
        ax.set_ylabel(y,fontsize=8.1,color=INK,labelpad=4.1)
    for k,x in enumerate([105,299]):
        point(page,x,10,k,6.4)
        text(x+9,10,f"{COHORTS[k]} (n = {data[k]['n']:,})",8.5,COLORS[k],"bold")
    line(4,23,W-4,23)
    line(270,30,270,218)
    line(4,225,W-4,225)
    line(270,232,270,H-6)
    heading(4,37,"A","Reliability of final predictions")
    heading(280,37,"B","Distribution of confidence")
    heading(4,240,"C","Confidence by prediction outcome")
    heading(280,240,"D","Tumor detection ROC curves")

    # A: groups are independently defined within each dataset.
    a=plane(48,56,251,188)
    axis_labels(a,"Mean confidence in each group","Observed accuracy")
    a.plot([0,1],[0,1],ls=(0,(4,3)),lw=.9,color="#758693",zorder=2)
    for k,d in enumerate(data):
        xx=[score for _,score,_ in d["bins"]]
        yy=[hits/n for n,_,hits in d["bins"]]
        a.plot(xx,yy,color=COLORS[k],lw=1.15,ls="-" if not k else (0,(3,1.5)),zorder=3)
        point(a,xx,yy,k,4.4 if k==0 else 4.15)
        a.text(.038,.946-k*.096,f"ECE  {d['metrics'][0]:.4f}",color=COLORS[k],
               fontsize=7.7,fontweight="bold",ha="left",va="top",
               bbox=dict(fc="white",ec="none",pad=.6))
    top_n, top_mean, top_correct=data[1]['bins'][-1]
    a.annotate(f"Top external group\n{top_correct} of {top_n} correct",
               xy=(top_mean,top_correct/top_n),xycoords='data',
               xytext=(.435,.098),textcoords='data',fontsize=7.05,
               color=RUST,va="center",ha="left",linespacing=1.13,
               bbox=dict(fc="white",ec="none",pad=.8),
               arrowprops=dict(arrowstyle="-",lw=.75,shrinkA=3,shrinkB=3,color=RUST,
                               connectionstyle="angle,angleA=0,angleB=65"))

    # B: paired bars use the same ten equal-width intervals, with separate denominators.
    b=plane(323,56,519,188,.60,True)
    axis_labels(b,"Confidence assigned to the final label","Share of images")
    centers=(np.arange(10)+.5)/10
    for k,d in enumerate(data):
        h=np.array(d['hist'])/d['n']
        b.bar(centers+(-.021 if k==0 else .021),h,width=.039,
              color=COLORS[k],lw=0,hatch=None if k==0 else '////',
              edgecolor="white",zorder=3)
        b.text(.048,.91-k*.105,f"Mean  {d['mean']:.1%}",color=COLORS[k],fontsize=7.7,
               fontweight="bold",va='center',transform=b.transAxes,bbox=dict(fc='white',ec='none',pad=.5))

    # C: horizontal boxes are the central 50%, whiskers the 10th and 90th percentiles.
    text(4,258,"Outcome",7.55,SLATE,"bold")
    text(63,258,"n",7.55,SLATE,"bold","right")
    text(257,258,"Median",7.55,SLATE,"bold","right")
    left,right=74,216
    for j in range(6):
        x=left+(right-left)*j/5
        line(x,268,x,391,GRID,.55)
        text(x,402,f"{j*20}%",7.1,SLATE,"normal","center")
    for status,base in enumerate([284,349]):
        text(4,base+11,("Correct","Incorrect")[status],7.85,INK,"normal")
        for k,d in enumerate(data):
            count,*quant=d['quantiles'][status]
            y=base+22*k
            c=COLORS[k]
            l,q1,med,q3,r=left+np.array(quant)*(right-left)
            text(63,y,f"{count:,}",7.65,c,"normal","right")
            line(l,y,r,y,c,1.05)
            for t in (l,r):
                line(t,y-3.2,t,y+3.2,c,1.05)
            page.add_patch(Rectangle((q1,y-5.6),q3-q1,11.2,fc=("#DCE9F2","#F8E3D9")[k],
                                     ec=c,lw=.9,zorder=3))
            page.plot([med,med],[y-5.6,y+5.6],color=c,lw=1.1,zorder=4)
            point(page,med,y,k,5.0)
            text(257,y,f"{quant[2]:.1%}",7.9,c,"bold","right")
    line(4,327,261,327,RULE,.6)
    line(left,391,right,391,SLATE,.6)
    text((left+right)/2,417,"Confidence assigned to the final label",7.9,INK,"normal","center")

    # D: calibrated binary score, frozen threshold, both cohorts on identical axes.
    roc=plane(323,259,519,391)
    axis_labels(roc,"False-positive rate","True-positive rate")
    roc.plot([0,1],[0,1],ls=(0,(4,3)),lw=.9,color="#758693",zorder=2)
    for k,d in enumerate(data):
        coords=np.array(d['roc'],dtype=float)
        x,y=(coords/coords[-1]).T
        # Stroke the empirical path (including ties), without smoothing.
        roc.plot(x,y,color=COLORS[k],lw=1.35,ls="-",zorder=3+k,clip_on=False,
                 solid_capstyle="butt")
        px,py=np.asarray(d['operating'])/coords[-1]
        point(roc,px,py,k,5.9)
        roc.text(.962,.228-.094*k,f"AUROC  {d['auc']:.4f}",fontsize=7.65,
                 color=COLORS[k],ha="right",va="center",fontweight="bold",
                 bbox=dict(fc="white",ec="none",pad=.6))
    roc.text(.963,.047,"Markers at threshold 0.53",fontsize=7.0,color=SLATE,
             ha="right",va="center",bbox=dict(fc="white",ec="none",pad=.6))

    for ext,kw in [("pdf",{"metadata":{"Title":"NeuroSight classification confidence and calibration",
                                      "Subject":"Internal and external predictions, frozen seed 76"}}),
                   ("svg",{}),("png",{"dpi":600}),("tiff",{"dpi":600,"pil_kwargs":{"compression":"tiff_lzw"}})]:
        fig.savefig(out/f"{NAME}.{ext}",**kw)
    plt.close(fig)

def main():
    parser=argparse.ArgumentParser(description="Generate NeuroSight Figure 7 and Table 8")
    parser.add_argument("--internal",type=Path,help="Seed 76 two-view validation NPZ")
    parser.add_argument("--external",type=Path,help="Frozen external NPZ")
    parser.add_argument("--out",type=Path,default=ROOT/"manuscript_figures")
    args=parser.parse_args()
    data=[inputs(0,args.internal),inputs(1,args.external)]
    out=args.out.expanduser().resolve()
    out.mkdir(parents=True,exist_ok=True)
    export(out,data)
    draw(out,data)
    print(f"Saved Figure 7, Table 8 and aggregate CSV files to {out}")


# Only aggregate plot summaries, ROC vertices and table statistics follow.
ARCHIVE = [{'n': 1374,
  'correct': 1186,
  'mean': 0.8463644938654601,
  'metrics': [0.03029915959380426, 0.21204550650486434, 0.39877869496918816],
  'bins': [[92, 0.44884204864501953, 48], [92, 0.5492663383483887, 61], [92, 0.6369569897651672, 63],
           [92, 0.7177931666374207, 69], [92, 0.8025401830673218, 78], [92, 0.8593841791152954, 77],
           [92, 0.8992751836776733, 84], [92, 0.9287118315696716, 85], [92, 0.9490249752998352, 89],
           [91, 0.9633949398994446, 86], [91, 0.974791407585144, 86], [91, 0.9850059747695923, 89],
           [91, 0.9927014112472534, 91], [91, 0.9972811937332153, 89], [91, 0.9995687007904053, 91]],
  'hist': [0, 0, 0, 19, 63, 106, 115, 106, 189, 776],
  'quantiles': [[1186, 0.6167173683643341, 0.8164870291948318, 0.9461418390274048, 0.9870496541261673,
                 0.9980899393558502],
                [188, 0.4375195264816284, 0.5131096094846725, 0.6388607621192932, 0.8282775729894638,
                 0.9282814621925355]],
  'roc': [[0, 0], [0, 812], [1, 812], [1, 939], [2, 939], [2, 957], [3, 957], [3, 958], [4, 958], [4, 962],
          [6, 962], [6, 963], [7, 963], [7, 967], [8, 967], [8, 990], [9, 990], [9, 996], [10, 996],
          [10, 997], [12, 997], [12, 1001], [13, 1001], [13, 1003], [14, 1003], [14, 1008], [15, 1008],
          [15, 1010], [17, 1010], [17, 1020], [18, 1020], [18, 1021], [19, 1021], [19, 1022], [23, 1022],
          [23, 1024], [24, 1024], [24, 1025], [26, 1025], [26, 1027], [30, 1027], [30, 1028], [31, 1028],
          [31, 1032], [32, 1032], [32, 1033], [34, 1033], [34, 1034], [39, 1034], [39, 1035], [47, 1035],
          [47, 1036], [48, 1036], [48, 1037], [57, 1037], [57, 1038], [63, 1038], [63, 1039], [66, 1039],
          [66, 1040], [80, 1040], [80, 1041], [120, 1041], [120, 1042], [193, 1042], [193, 1043],
          [331, 1043]],
  'auc': 0.9944964704996336,
  'operating': [18, 1021]},
 {'n': 865,
  'correct': 276,
  'mean': 0.678483032939062,
  'metrics': [0.3607756133713474, 0.9589034704672197, 1.953849554499282],
  'bins': [[58, 0.3518699109554291, 21], [58, 0.44269248843193054, 17], [58, 0.49236711859703064, 21],
           [58, 0.5267366766929626, 17], [58, 0.5550729036331177, 14], [58, 0.5903229713439941, 17],
           [58, 0.6280410885810852, 22], [58, 0.666602611541748, 24], [58, 0.7125951647758484, 21],
           [58, 0.7628759741783142, 14], [57, 0.8122729659080505, 25], [57, 0.8585135340690613, 13],
           [57, 0.8915134072303772, 15], [57, 0.9283589720726013, 20], [57, 0.9759297966957092, 15]],
  'hist': [0, 0, 7, 50, 105, 175, 139, 118, 146, 125],
  'quantiles': [[276, 0.4267304539680481, 0.531486451625824, 0.6604058742523193, 0.8144238740205765,
                 0.9210750758647919],
                [589, 0.44457784891128543, 0.5359174013137817, 0.6641383171081543, 0.8561238050460815,
                 0.9326184391975404]],
  'roc': [[0, 0], [0, 48], [1, 48], [1, 69], [2, 69], [2, 77], [3, 77], [3, 98], [4, 98], [4, 131],
          [5, 131], [5, 138], [6, 138], [6, 157], [7, 157], [7, 172], [8, 172], [8, 180], [10, 180],
          [10, 212], [11, 212], [11, 214], [12, 214], [12, 216], [13, 216], [13, 220], [14, 220], [14, 232],
          [15, 232], [15, 238], [16, 238], [16, 242], [17, 242], [17, 243], [18, 243], [18, 253], [19, 253],
          [19, 256], [20, 256], [20, 259], [21, 259], [21, 261], [22, 261], [22, 264], [23, 264], [23, 287],
          [24, 287], [24, 293], [25, 293], [25, 306], [26, 306], [26, 315], [27, 315], [27, 350], [29, 350],
          [29, 355], [30, 355], [30, 364], [31, 364], [31, 366], [32, 366], [32, 368], [33, 368], [33, 371],
          [34, 371], [34, 372], [35, 372], [35, 378], [36, 378], [36, 390], [37, 390], [37, 394], [38, 394],
          [38, 402], [40, 402], [40, 403], [41, 403], [41, 408], [42, 408], [42, 413], [43, 413], [43, 418],
          [44, 418], [44, 422], [46, 422], [46, 446], [47, 446], [47, 462], [48, 462], [48, 467], [49, 467],
          [49, 472], [50, 472], [50, 473], [51, 473], [51, 480], [53, 480], [53, 486], [54, 486], [54, 487],
          [55, 487], [55, 488], [56, 488], [56, 496], [57, 496], [57, 509], [58, 509], [58, 518], [59, 518],
          [59, 529], [61, 529], [61, 539], [63, 539], [63, 553], [65, 553], [65, 554], [66, 554], [66, 560],
          [67, 560], [67, 562], [69, 562], [69, 567], [70, 567], [70, 577], [71, 577], [71, 585], [72, 585],
          [72, 595], [73, 595], [73, 599], [74, 599], [74, 602], [75, 602], [75, 643], [76, 643], [76, 656],
          [77, 656], [77, 662], [78, 662], [78, 671], [79, 671], [79, 674], [80, 674], [80, 676], [81, 676],
          [81, 678], [82, 678], [82, 695], [83, 695], [83, 698], [84, 698], [84, 707], [85, 707], [85, 710],
          [86, 710], [86, 711], [87, 711], [87, 725], [88, 725], [88, 731], [90, 731], [90, 732], [91, 732],
          [91, 738], [92, 738], [92, 739], [93, 739], [93, 757], [94, 757], [94, 759], [95, 759], [95, 762],
          [97, 762], [97, 767], [98, 767]],
  'auc': 0.5928478301359658,
  'operating': [47, 450],
  'bounds': [[0.3331084925728726, 0.39463455334047354], [0.9242591623539345, 0.9946711868749193],
             [1.858767855578981, 2.0552561055214116]]}]

if __name__ == "__main__":
    main()
