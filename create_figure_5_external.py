"""NeuroSight | Results 3.3, external evaluation (seed 76, two views).

Run in PowerShell: python .\\create_figure_5_external.py
Dependencies: NumPy, Matplotlib, Pillow. No training or MRI data required.
If present, the script verifies external_data/external_results_v1/external_predictions.npz
and reproduces the class-stratified percentile bootstrap from the original labels.
Otherwise it uses the verified, embedded confusion matrix and interval endpoints.
Use --predictions PATH to require the original prediction archive explicitly.
All class assignments follow the saved hard decision rule, not a score argmax.

PDF and SVG are vector files. PNG and TIFF are exported at 600 dpi.
Results go to manuscript_figures beside this script, or a folder set with --out.
The input predictions, external report and previous figures are left intact.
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
BASENAME = 'Figure_05_external_evaluation'
NPZ_NAME = 'external_predictions.npz'
EXPECTED_SHA256 = '47a240a31a5b49b76d8c49fd85a818c5ad0df477c1ff23d8720f25af8b31e140'
CLASSES = ('Glioma', 'Meningioma', 'No tumor', 'Pituitary')
# Rows are reference classes and columns are predictions in CLASSES order.
REFERENCE = np.array([[84, 133, 278, 0],
                      [14, 94, 28, 0],
                      [8, 32, 51, 7],
                      [49, 29, 11, 47]], dtype=int)
# Frozen external report, 2,000 within-class bootstrap resamples (seed 2026).
# Per class: [precision, recall, F1], each as [2.5th and 97.5th percentiles].
INTERVALS = np.array([
    [  # glioma
        [0.4709582542694497, 0.6087380011293053],
        [0.13737373737373737, 0.20202020202020202],
        [0.21283255086071987, 0.3017765009380863],
    ],
    [  # meningioma
        [0.2887058653289601, 0.3623779011397862],
        [0.6102941176470589, 0.7647058823529411],
        [0.39447284445657427, 0.4867562992014897],
    ],
    [  # notumor
        [0.11405589940072698, 0.16430693538077917],
        [0.41836734693877553, 0.6224489795918368],
        [0.17896723253059615, 0.25862168511587164],
    ],
    [  # pituitary
        [0.7796139359698682, 0.9555555555555556],
        [0.2647058823529412, 0.4338235294117647],
        [0.4042064074345806, 0.5829145728643216],
    ],
])

def class_metrics(cm):
    tp=np.diag(cm)
    support, assigned=cm.sum(axis=1), cm.sum(axis=0)
    precision=np.divide(tp,assigned,out=np.zeros(4),where=assigned!=0)
    return np.column_stack([precision,tp/support,2*tp/(support+assigned)])

def load_matrix(requested):
    if requested is None:
        src=ROOT / 'external_data' / 'external_results_v1' / NPZ_NAME
        if not src.exists():
            print('Using the verified aggregate matrix and archived bootstrap limits.')
            return REFERENCE.copy()
    else:
        src=Path(requested).expanduser().resolve()
    if not src.is_file():
        raise FileNotFoundError(src)
    if hashlib.sha256(src.read_bytes()).hexdigest() != EXPECTED_SHA256:
        raise ValueError('Archive differs from the frozen external predictions. Check the path.')
    with np.load(src,allow_pickle=False) as z:
        y,pred=z['y_true'].astype(int),z['predictions'].astype(int)
        binary,subtype=z['binary_calibrated'],z['subtype_calibrated']
        gate=np.where(binary>=0.53,np.array([0,1,3])[subtype.argmax(axis=1)],2)
        if y.shape!=(865,) or pred.shape!=y.shape or not np.array_equal(gate,pred):
            raise ValueError('The predicted labels do not match the frozen decision rule.')
    cells=4*y+pred
    cm=np.bincount(cells,minlength=16).reshape(4,4)
    if not np.array_equal(cm,REFERENCE):
        raise ValueError('The confusion matrix differs from the archived report.')
    rng=np.random.default_rng(2026)
    groups=[np.flatnonzero(y==i) for i in range(4)]
    values=np.empty((2000,4,3))
    for i in range(len(values)):
        ix=np.concatenate([rng.choice(g,size=len(g),replace=True) for g in groups])
        values[i]=class_metrics(np.bincount(cells[ix],minlength=16).reshape(4,4))
    limits=np.percentile(values,[2.5,97.5],axis=0).transpose(1,2,0)
    if not np.allclose(limits,INTERVALS,atol=1e-12,rtol=0):
        raise ValueError('Bootstrap results differ from the saved confidence intervals.')
    print('Verified 865 labels, all counts and 12 class-specific confidence intervals.')
    return cm

def measures(cm):
    support,metrics=cm.sum(axis=1),class_metrics(cm)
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
    with (out/'Table_06_external_evaluation.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        columns=['Reference class','Correct','Total']
        for label in ('Precision (%)','Recall (%)','F1 score'):
            columns.extend([label,label+' lower 95% CI',label+' upper 95% CI'])
        w.writerow(columns)
        for i, name in enumerate(CLASSES):
            row=[name,int(cm[i,i]),int(support[i])]
            for j in range(3):
                for val in (metrics[i,j], *INTERVALS[i,j]):
                    row.append(f'{val*100:.2f}' if j<2 else f'{val:.4f}')
            w.writerow(row)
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
        'svg.hashsalt':'NeuroSight-Fig5-external', 'savefig.facecolor':'white',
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
        return rgb, 'white' if lum<=.183 else ('#041019' if lum<.28 else INK)

    # A. The cell areas and class ordering remain fixed. Every denominator is visible.
    heading(4,10,'A','External confusion matrix')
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
    # B. Match A's class rows. Whiskers are class-stratified 95% bootstrap CIs.
    line(318,2,318,224,RULE,.8)
    heading(330,10,'B','Precision and recall')
    marker(345,28,'p')
    text(353,28,'Precision',7.9,RUST,'bold')
    marker(438,28,'r')
    text(446,28,'Recall',7.9,NAVY,'bold')
    text(419,44,'Whiskers show 95% confidence intervals',7.0,SLATE,'normal','center')
    lo,hi=336,501
    def dotx(v): return lo+v*(hi-lo)
    for tick in (0,25,50,75,100):
        xx=dotx(tick/100)
        line(xx,y0,xx,y0+4*rh,GRID,.6)
        text(xx,214,f'{tick}%',7.3,SLATE,'normal','center')
    for i,(pv,rv,_) in enumerate(metrics):
        mid=y0+(i+.5)*rh
        if i%2==0:
            ax.add_patch(Rectangle((lo,y0+i*rh),hi-lo,rh,
                         facecolor='#F5F8FA',edgecolor='none',zorder=.1))
        if i>0:
            line(lo,mid-rh/2,hi,mid-rh/2,RULE,.38)
        for j,(value,which,col,offset) in enumerate(((pv,'p',RUST,-6),(rv,'r',NAVY,6))):
            cy=mid+offset
            x=dotx(value)
            a,b=[dotx(v) for v in INTERVALS[i,j]]
            line(a,cy,b,cy,col,1.1)
            for end in (a,b):
                line(end,cy-2.1,end,cy+2.1,col,.88)
            marker(x,cy,which)
            right=(b+32<hi)
            text(b+4 if right else a-4,cy,f'{value:.1%}',7.75,col,'bold',
                 'left' if right else 'right',
                 bbox=dict(fc='#F5F8FA' if i%2==0 else 'white',ec='none',pad=.4))
    line(lo,y0+4*rh,hi,y0+4*rh,SLATE,.55)
    # C. Counts are directional. The two sides have the same linear scale.
    line(4,231,W-4,231,'#A6BAC6',.8)
    heading(4,246,'C','Misclassifications by class pair and direction')
    text(W-5,246,f'{errors} errors',8.2,SLATE,'normal','right')
    center,scale=224,0.42
    text(4,268,'Left class',7.7,SLATE,'bold')
    text(370,268,'Right class',7.7,SLATE,'bold')
    text(W-5,268,'Errors, n (%)',7.55,SLATE,'bold','right')
    text(center-69,268,'←  Right to left',8.05,TEAL,'bold','center')
    text(center+69,268,'Left to right  →',8.05,NAVY,'bold','center')
    line(4,276,W-4,276,RULE,.7)
    top,dh=279,18.5
    bottom=top+6*dh
    for t in [-300,-200,-100,0,100,200,300]:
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
    line(center-300*scale,bottom,center+300*scale,bottom,SLATE,.55)
    for suffix, settings in [('pdf',{'metadata':{'Title':'NeuroSight external evaluation',
                'Subject':'Four-class classification of 865 external MRI slices'}}),
                ('svg',{}),('png',{'dpi':600}),
                ('tiff',{'dpi':600,'pil_kwargs':{'compression':'tiff_lzw'}})]:
        fig.savefig(out/(BASENAME+'.'+suffix),**settings)
    plt.close(fig)

def main():
    parser=argparse.ArgumentParser(description='Reproduce NeuroSight Figure 5 and Table 6.')
    parser.add_argument('--predictions',type=Path,help='Frozen seed 76 external prediction NPZ')
    parser.add_argument('--out',type=Path,default=ROOT/'manuscript_figures',help='Output folder')
    opts=parser.parse_args()
    cm=load_matrix(opts.predictions)
    out=opts.out.expanduser().resolve()
    out.mkdir(exist_ok=True,parents=True)
    render(cm,out)
    export_tables(cm,out)
    print(f'Correct: {np.trace(cm):,}/{cm.sum():,} ({np.trace(cm)/cm.sum():.2%})')
    print(f'Saved Figure 5, Table 6 and pairwise error counts to {out}')

if __name__=='__main__':
    main()
