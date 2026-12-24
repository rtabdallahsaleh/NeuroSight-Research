"""NeuroSight | Results 3.2, internal validation (seed 76, two views).

Run in PowerShell:  python .\\create_figure_4_validation.py
Requires Python, NumPy, Matplotlib and Pillow. No TensorFlow, network or MRI files.
Default input: the frozen two-view NPZ in option_b_models/final_selected_model,
or the seed_76 folder. With no local file, the verified aggregate matrix below
reproduces the same figure. Use --predictions PATH to require a specific file.
The original archive is checked against the SHA-256 recorded in the study.
All metrics use the saved threshold-based labels, never the four-score argmax.

PDF and SVG preserve vector shapes and text. PNG and LZW TIFF use 600 dpi.
SVG text is editable with DejaVu Sans installed. Use the PDF for embedded fonts.
Output goes to manuscript_figures beside this file, or a folder set with --out.
The script leaves the earlier application screenshot and all study files intact.
"""
from pathlib import Path
import argparse
import csv
import hashlib
from itertools import combinations

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.patches import Rectangle, Polygon

ROOT = Path(__file__).resolve().parent
BASENAME = 'Figure_04_internal_validation'
NPZ_NAME = 'validation_predictions_2_view.npz'
EXPECTED_SHA256 = '1c22b1e8cecbd69e92ec6cac0bc5f7d82bd9de167cc2fe9cedc2cb93d10c9969'
CLASSES = ('Glioma', 'Meningioma', 'No tumor', 'Pituitary')
# Row = reference, column = prediction. Order matches the frozen class list.
REFERENCE = np.array([[290, 42, 12, 11],
                      [31, 242, 10, 53],
                      [3, 7, 313, 8],
                      [4, 7, 0, 341]], dtype=int)

def load_matrix(requested):
    if requested is None:
        base = ROOT / 'option_b_models'
        requested = next((base / sub / NPZ_NAME for sub in ('final_selected_model', 'seed_76')
                          if (base / sub / NPZ_NAME).is_file()), None)
    if requested is None:
        print('No local archive found. Using the verified seed-76 aggregate matrix.')
        return REFERENCE.copy()
    src = Path(requested).expanduser().resolve()
    if not src.is_file():
        raise FileNotFoundError(src)
    if hashlib.sha256(src.read_bytes()).hexdigest() != EXPECTED_SHA256:
        raise ValueError('This archive does not match the frozen two-view file for seed 76.')
    with np.load(src, allow_pickle=False) as z:
        y, pred = z['y_true'], z['predictions']
        if (y.shape != (1374,) or pred.shape != y.shape or
            not np.isin(y, range(4)).all() or not np.isin(pred, range(4)).all()):
            raise ValueError('Unexpected reference or prediction array.')
        cm = np.zeros((4, 4), int)
        np.add.at(cm, (y.astype(int), pred.astype(int)), 1)
    if not np.array_equal(cm, REFERENCE):
        raise ValueError('Saved predictions disagree with the reported matrix.')
    print('Verified prediction hash, labels and all 16 confusion-matrix cells.')
    return cm

def measures(cm):
    support, assigned = cm.sum(axis=1), cm.sum(axis=0)
    tp = np.diag(cm)
    metrics = np.column_stack((tp/assigned, tp/support, 2*tp/(support + assigned)))
    # Assign each error to its unordered pair, retaining both directions.
    pairs = []
    for i, j in combinations(range(4), 2):
        # Use tumor before no tumor for all comparisons with the negative class.
        if i == 2:
            i, j = j, i
        pairs.append((i, j, int(cm[j, i]), int(cm[i, j])))
    pairs.sort(key=lambda t: (-(t[2]+t[3]), t[0], t[1]))
    total_errors = int(cm.sum()-np.trace(cm))
    if sum(a+b for _,_,a,b in pairs) != total_errors:
        raise ValueError('Error totals disagree.')
    return support, metrics, pairs, total_errors

def export_tables(cm, out):
    support, metrics, pairs, errors = measures(cm)
    avg = np.vstack([metrics, metrics.mean(0), np.average(metrics, axis=0, weights=support)])
    with (out/'Table_05_internal_validation.csv').open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.writer(f)
        w.writerow(['Reference class','Precision (%)','Recall (%)','F1 score','Support (images)'])
        for i, name in enumerate(CLASSES + ('Macro average','Weighted average')):
            w.writerow([name, f'{100*avg[i,0]:.2f}', f'{100*avg[i,1]:.2f}', f'{avg[i,2]:.4f}',
                        int(support[i]) if i < 4 else int(support.sum())])
    with (out/(BASENAME+'_pairs.csv')).open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.writer(f)
        w.writerow(['Left class','Right class','Right to left','Left to right',
                    'Errors in both directions','Share of all errors (%)'])
        for i, j, a, b in pairs:
            w.writerow([CLASSES[i],CLASSES[j],a,b,a+b,f'{100*(a+b)/errors:.2f}'])

# Editorial design: use point coordinates at approximately 182 mm print width.
W, H = 516, 411
INK = '#142E41'
SLATE = '#43596A'
RULE = '#CBD6DD'
GRID = '#DCE4E8'
NAVY = '#164C73'
TEAL = '#087469'
RUST = '#AA4310'
SCALE = LinearSegmentedColormap.from_list('row_share', [
    (0.00,'#F6F9FB'), (0.08,'#D1E8E9'), (0.18,'#94CBCD'),
    (0.50,'#44899B'), (0.75,'#215D7D'), (1.00,'#0B3656')], N=1024)

def render(cm, out):
    support, metrics, pairs, errors = measures(cm)
    plt.rcParams.update({'font.family':'DejaVu Sans', 'font.size':8,
        'pdf.fonttype':42, 'ps.fonttype':42, 'svg.fonttype':'none',
        'svg.hashsalt':'NeuroSight-Fig4-validation', 'savefig.facecolor':'white',
        'axes.unicode_minus':True})
    fig = plt.figure(figsize=(W/72, H/72), facecolor='white')
    ax = fig.add_axes([0,0,1,1])
    ax.set(xlim=(0,W),ylim=(H,0))
    ax.set_axis_off()
    def text(x, y, value, size=8.0, color=INK, weight='normal', ha='left', **kw):
        return ax.text(x, y, str(value), fontsize=size, color=color, fontweight=weight,
                       ha=ha, va='center', **kw)
    def line(x1,y1,x2,y2,color=RULE,lw=.6,**kw):
        ax.plot([x1,x2],[y1,y2],lw=lw,color=color,solid_capstyle='butt',zorder=0.7,**kw)
    def rect(x,y,w,h,fill):
        ax.add_patch(Rectangle((x,y),w,h,fc=fill,ec='none'))
    def heading(x,y,letter,title):
        text(x,y,letter,12,NAVY,'bold')
        text(x+17,y,title,10.4,INK,'bold')
    def marker(x,y,which):
        ax.plot(x,y,marker='D' if which=='p' else 'o',ms=5.0 if which=='p' else 5.8,
                mfc=RUST if which=='p' else NAVY,mec='white',mew=.55,ls='none',zorder=6)
    def cell_color(value):
        rgb=np.array(to_rgb(SCALE(float(value))))
        lum=np.dot(np.where(rgb<=.04045,rgb/12.92,((rgb+.055)/1.055)**2.4),
                   [.2126,.7152,.0722])
        return rgb, 'white' if lum<.173 else INK

    # A. The cell areas and class ordering remain fixed. Every denominator is visible.
    heading(4,10,'A','Confusion matrix')
    text(302,10,f'{cm.sum():,} images',8.0,SLATE,'normal','right')
    x0, cw, y0, rh = 67, 59, 56, 36
    text(x0+2*cw,30,'Predicted class',8.0,SLATE,'bold','center')
    line(68,37,302,37)
    text(4,46,'Reference',7.7,SLATE,'bold')
    for j,name in enumerate(CLASSES):
        text(x0+(j+.5)*cw,46,name,7.55,INK,'normal','center')
    for i,name in enumerate(CLASSES):
        mid = y0 + (i+.5)*rh
        text(4,mid-5,name,7.85,INK,'normal')
        text(4,mid+5.6,f'n = {support[i]}',7.3,SLATE)
        for j in range(4):
            share = cm[i,j]/support[i]
            rgb,fg=cell_color(share)
            rect(x0+j*cw+.75,y0+i*rh+.75,cw-1.5,rh-1.5,rgb)
            xc=x0+(j+.5)*cw
            text(xc,mid-5.0,cm[i,j],10.4,fg,'bold','center')
            text(xc,mid+6.0,f'{share:.1%}',7.7,fg,'normal','center')
    # The vector color key remains crisp when the PDF is magnified.
    text(4,215,'Row share',7.5,SLATE,'normal')
    gx,gwidth=68,234
    for k in range(144):
        rect(gx+gwidth*k/144,207,gwidth/144+.08,5.0,SCALE(k/143.0))
    for k in range(5):
        xx=gx+k*gwidth/4
        line(xx,212,xx,214,SLATE,.45)
        text(xx,220,f'{25*k}%',7.0,SLATE,'normal','center')
    # B. Same four rows as A. Labels and shapes retain meaning in greyscale.
    line(318,2,318,224,RULE,.8)
    heading(330,10,'B','Precision and recall')
    marker(345,33,'p')
    text(353,33,'Precision',7.9,RUST,'bold')
    marker(438,33,'r')
    text(446,33,'Recall',7.9,NAVY,'bold')
    lo,hi=336,501
    def dotx(v): return lo+(v-.70)/.30*(hi-lo)
    for tick in [70,80,90,100]:
        xx=dotx(tick/100)
        line(xx,y0,xx,y0+4*rh,GRID,.6)
        text(xx,214,f'{tick}%',7.3,SLATE,'normal','center')
    for i,(pv,rv,_) in enumerate(metrics):
        mid=y0+(i+.5)*rh
        xp,xr=dotx(pv),dotx(rv)
        line(lo,mid,hi,mid,GRID,.55)
        line(xp,mid,xr,mid,'#91A3AD',1.65)
        marker(xp,mid,'p')
        marker(xr,mid,'r')
        text(xp,mid-9,f'{pv:.1%}',7.6,RUST,'bold','center',bbox=dict(fc='white',ec='none',pad=.45))
        text(xr,mid+9,f'{rv:.1%}',7.6,NAVY,'bold','center',bbox=dict(fc='white',ec='none',pad=.45))
    line(lo,y0+4*rh,hi,y0+4*rh,SLATE,.55)

    # C. Counts are directional. The two sides have the same linear scale.
    line(4,231,W-4,231,'#A6BAC6',.8)
    heading(4,246,'C','Misclassifications by class pair and direction')
    text(W-5,246,f'{errors} errors',8.2,SLATE,'normal','right')
    center,scale=224,2.25
    text(4,268,'Left class',7.7,SLATE,'bold')
    text(370,268,'Right class',7.7,SLATE,'bold')
    text(W-5,268,'Errors, n (%)',7.55,SLATE,'bold','right')
    text(center-69,268,'←  Right to left',8.05,TEAL,'bold','center')
    text(center+69,268,'Left to right  →',8.05,NAVY,'bold','center')
    line(4,276,W-4,276,RULE,.7)
    top,dh=279,18.5
    bottom=top+6*dh
    for t in [-60,-40,-20,0,20,40,60]:
        xx=center+t*scale
        line(xx,top,xx,bottom,'#8498A6' if t==0 else GRID,.85 if t==0 else .48)
        text(xx,bottom+9,abs(t),7.2,SLATE,'normal','center')
    for k,(a,b,back,fwd) in enumerate(pairs):
        mid=top+dh*(k+.5)
        text(4,mid,CLASSES[a],7.85)
        text(370,mid,CLASSES[b],7.85)
        for count,sgn,col in [(back,-1,TEAL),(fwd,1,NAVY)]:
            origin=center+sgn*.45
            tip=origin+sgn*count*scale
            if count:
                # Tip-to-origin distance encodes the count.
                neck=tip-sgn*min(3.4,count*scale*.35)
                pts=[(origin,mid-4.2),(neck,mid-4.2),(tip,mid),
                     (neck,mid+4.2),(origin,mid+4.2)]
                ax.add_patch(Polygon(pts,closed=True,ec='none',fc=col))
            text(tip+sgn*3,mid,count,7.9,col,'bold','right' if sgn<0 else 'left',
                 bbox=dict(fc='white',ec='none',pad=.45))
        text(W-5,mid,f'{back+fwd} ({100*(back+fwd)/errors:.1f})',7.85,INK,
             'normal','right')
    line(center-60*scale,bottom,center+60*scale,bottom,SLATE,.55)
    for suffix, settings in [('pdf',{'metadata':{'Title':'NeuroSight internal validation',
                'Subject':'Four-class classification of 1,374 development validation images'}}),
                ('svg',{}),('png',{'dpi':600}),
                ('tiff',{'dpi':600,'pil_kwargs':{'compression':'tiff_lzw'}})]:
        fig.savefig(out/(BASENAME+'.'+suffix),**settings)
    plt.close(fig)

def main():
    parser=argparse.ArgumentParser(description='Reproduce NeuroSight Figure 4 and Table 5.')
    parser.add_argument('--predictions',type=Path,help='Original seed 76 two-view validation NPZ')
    parser.add_argument('--out',type=Path,default=ROOT/'manuscript_figures',help='Output folder')
    opts=parser.parse_args()
    cm=load_matrix(opts.predictions)
    out=opts.out.expanduser().resolve()
    out.mkdir(exist_ok=True,parents=True)
    render(cm,out)
    export_tables(cm,out)
    print(f'Correct: {np.trace(cm):,}/{cm.sum():,} ({np.trace(cm)/cm.sum():.2%})')
    print(f'Saved Figure 4, Table 5 and pairwise error counts to {out}')

if __name__=='__main__':
    main()
