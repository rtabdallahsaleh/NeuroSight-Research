"""Evaluate the already frozen external protocol. No training, tuning, or exclusions."""
import collections
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import numpy as np
from sklearn.metrics import roc_auc_score

CLASSES = ['glioma', 'meningioma', 'notumor', 'pituitary']
COUNTS = {'glioma': 495, 'meningioma': 136, 'notumor': 98, 'pituitary': 136}
PROTOCOL_SHA = '5e09cb7f8f5e03c10930ab0e724eee0efc21d46da4192d6fdf0c97b2b57a651b'
MANIFEST_SHA = '3a4b3f32cc1ceaca8c60b701d5d97e7b10a562cd3dc901d8bc0c9e9acc6a2b10'

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')

def write_csv(path, rows):
    with path.open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def divide(a, b):
    return np.divide(a, b, out=np.zeros_like(a, dtype=float), where=b != 0)

def metrics(y, pred, q, b, threshold):
    cm = np.bincount(4*y+pred, minlength=16).reshape(4,4)
    tp = cm.diagonal(); support = cm.sum(1); predicted = cm.sum(0)
    fp = predicted-tp; fn = support-tp; tn = len(y)-tp-fp-fn
    precision = divide(tp,predicted); recall = divide(tp,support)
    specificity = divide(tn,tn+fp); f1 = divide(2*tp,support+predicted)
    yb = y != 2; pb = b >= threshold
    btp = np.sum(yb & pb); btn = np.sum(~yb & ~pb)
    bfp = np.sum(~yb & pb); bfn = np.sum(yb & ~pb)
    conf = q[np.arange(len(y)),pred]; ok = y == pred
    ece = sum(len(ix)/len(y)*abs(conf[ix].mean()-ok[ix].mean()) for ix in np.array_split(np.argsort(conf),15))
    out = {'accuracy': float(ok.mean()), 'macro_f1': float(f1.mean()),
           'binary_sensitivity': float(btp/(btp+bfn)), 'binary_specificity': float(btn/(btn+bfp)),
           'binary_auc': float(roc_auc_score(yb,b)),
           'auc_ovr_macro': float(np.mean([roc_auc_score(y==j,q[:,j]) for j in range(4)])),
           'nll': float(-np.log(np.clip(q[np.arange(len(y)),y].astype('float64'),1e-12,1)).mean()),
           'brier': float(np.mean(np.sum((q-np.eye(4)[y])**2,axis=1))), 'adaptive_gate_ece': float(ece)}
    for j,c in enumerate(CLASSES):
        for name, arr in [('precision',precision),('recall',recall),('specificity',specificity),('f1',f1)]:
            out[f'{c}_{name}'] = float(arr[j])
    return out, cm.tolist(), [[int(btn),int(bfp)],[int(bfn),int(btp)]]

def bootstrap(y,pred,q,b,threshold,point):
    rng=np.random.default_rng(2026)
    groups=[np.flatnonzero(y==j) for j in range(4)]
    samples={k:[] for k in point}
    for rep in range(2000):
        ix=np.concatenate([rng.choice(g,size=len(g),replace=True) for g in groups])
        m,_,_=metrics(y[ix],pred[ix],q[ix],b[ix],threshold)
        for k,v in m.items(): samples[k].append(v)
        if (rep+1)%500==0: print(f'Bootstrap: {rep+1}/2000',flush=True)
    return {k:{'estimate':v,'ci95_lower':float(np.percentile(samples[k],2.5)),
               'ci95_upper':float(np.percentile(samples[k],97.5))} for k,v in point.items()}

def main():
    root=Path.cwd().resolve(); ext=root/'external_data'; frozen=ext/'frozen_evaluation_v1'
    out=ext/'external_results_v1'; pending=ext/'external_results_v1_pending'
    if out.exists() or pending.exists():
        raise SystemExit('Results or an incomplete run already exist. Preserve them and investigate before rerunning.')
    protocol_path=frozen/'evaluation_protocol.json'; manifest=frozen/'evaluation_manifest.csv'
    if sha(protocol_path)!=PROTOCOL_SHA or sha(manifest)!=MANIFEST_SHA:
        raise ValueError('Frozen protocol or manifest digest mismatch.')
    protocol=json.loads(protocol_path.read_text(encoding='utf-8'))
    if protocol['counts']!=COUNTS or protocol['total']!=865 or protocol['manifest_sha256']!=MANIFEST_SHA or protocol['model_inference_performed'] is not False:
        raise ValueError('Unexpected protocol.')
    for rel,h in protocol['model_hashes'].items():
        if sha(root/rel)!=h: raise ValueError(f'Frozen model/code changed: {rel}')
    from release_integrity import verify_release
    verify_release(root, protocol)
    model_dir=root/'option_b_models'/'final_selected_model'
    meta=json.loads((model_dir/'pipeline_meta.json').read_text(encoding='utf-8'))
    if meta!=protocol['model_settings'] or meta['class_names']!=CLASSES or meta['seed']!=76:
        raise ValueError('Unexpected model settings.')
    with manifest.open(encoding='utf-8-sig',newline='') as f: rows=list(csv.DictReader(f))
    if collections.Counter(r['label'] for r in rows)!=COUNTS or len({(r['label'],r['patient_id']) for r in rows})!=865:
        raise ValueError('Unexpected cohort.')
    paths=[]
    for i,r in enumerate(rows,1):
        p=(ext/r['relative_path']).resolve()
        if not p.is_relative_to(ext.resolve()) or sha(p)!=r['sha256']: raise ValueError(f'Image hash/path mismatch: {p}')
        paths.append(p)
        if i%100==0 or i==865: print(f'Integrity verified: {i}/865',flush=True)
    sys.path.insert(0,str(root/'option_b_training'))
    import tensorflow as tf
    import shared_inference as shared
    if Path(shared.__file__).resolve()!=root/'option_b_training'/'shared_inference.py': raise ValueError('Wrong inference module imported.')
    tf.keras.utils.set_random_seed(76); tf.config.experimental.enable_op_determinism()
    binary=tf.keras.models.load_model(model_dir/'tumor_binary_model.keras',compile=False)
    subtype=tf.keras.models.load_model(model_dir/'tumor_subtype_model.keras',compile=False)
    pending.mkdir(exist_ok=False)
    br=[]; sr=[]; start=time.perf_counter()
    for i in range(0,len(rows),32):
        data=[]
        for r,p in zip(rows[i:i+32],paths[i:i+32]):
            raw=p.read_bytes()
            if hashlib.sha256(raw).hexdigest()!=r['sha256']: raise ValueError(f'Image changed during run: {p}')
            data.append(shared.resize_bytes(raw))
        z=shared.normalize_batch(np.stack(data),mode=meta['norm_mode'],percentiles=meta['robust_percentiles']).numpy()
        rb,rs,_,_=shared.raw_predictions(binary,[subtype],z,meta['tta_views'],meta['subtype_model_weights'])
        br.append(rb); sr.append(rs)
        print(f'External inference: {min(i+32,len(rows))}/{len(rows)}',flush=True)
    elapsed=time.perf_counter()-start
    rb=np.concatenate(br); rs=np.concatenate(sr)
    b,s,q,pred=shared.calibrated(rb,rs,meta)
    y=np.array([CLASSES.index(r['label']) for r in rows],dtype=int)
    for arr,shape in [(rb,(865,)),(rs,(865,3)),(b,(865,)),(s,(865,3)),(q,(865,4)),(pred,(865,))]:
        if arr.shape!=shape or not np.all(np.isfinite(arr)): raise ValueError('Invalid model output.')
    if np.any(q<0) or np.any(q>1) or np.any(b<0) or np.any(b>1) or not np.allclose(q.sum(1),1,atol=1e-6): raise ValueError('Invalid probabilities.')
    if not np.array_equal(pred,np.where(b>=meta['tumor_threshold'],np.array([0,1,3])[s.argmax(1)],2)): raise ValueError('Hard gate parity failed.')
    np.savez_compressed(pending/'external_predictions.npz',y_true=y,binary_raw=rb,subtype_raw=rs,binary_calibrated=b,subtype_calibrated=s,probabilities=q,predictions=pred)
    records=[]
    for i,r in enumerate(rows):
        records.append(dict(**r,predicted_label=CLASSES[pred[i]],binary_raw=float(rb[i]),binary_calibrated=float(b[i]),**{f'p_{c}':float(q[i,j]) for j,c in enumerate(CLASSES)},**{f'raw_subtype_{c}':float(rs[i,j]) for j,c in enumerate(meta['subtype_class_names'])}))
    write_csv(pending/'external_predictions.csv',records)
    point,cm,bcm=metrics(y,pred,q,b,meta['tumor_threshold'])
    ci=bootstrap(y,pred,q,b,meta['tumor_threshold'],point)
    source={'glioma':'UCSF-PDGM','meningioma':'BraTS 2023 MEN','pituitary':'UCL Pituitary Tumor','notumor':'Mindboggle-101'}
    perclass={c:dict(source=source[c],support=COUNTS[c],correct=cm[j][j],**{m:ci[f'{c}_{m}'] for m in ('precision','recall','specificity','f1')}) for j,c in enumerate(CLASSES)}
    summary=dict(scope=protocol['scope'],total=865,counts=COUNTS,seed=76,protocol_sha256=PROTOCOL_SHA,manifest_sha256=MANIFEST_SHA,model_hashes=protocol['model_hashes'],model_settings=meta,model_inference_performed=True,training_or_tuning_performed=False,correct=int((y==pred).sum()),primary_macro_f1=ci['macro_f1'],accuracy=ci['accuracy'],metrics=ci,per_class=perclass,confusion_matrix=cm,confusion_matrix_order=CLASSES,binary_confusion_matrix=bcm,binary_order=['notumor','tumor'],bootstrap_repetitions=2000,bootstrap_seed=2026,uncertainty=protocol['uncertainty'],limitations=protocol['limitations'],inference_seconds=elapsed,tensorflow=tf.__version__,python=sys.version)
    write_json(pending/'external_results.json',summary)
    write_csv(pending/'metrics_with_ci.csv',[dict(metric=k,**v) for k,v in ci.items()])
    pending.rename(out)
    print(json.dumps({k:summary[k] for k in ('total','counts','correct','primary_macro_f1','accuracy','confusion_matrix','binary_confusion_matrix')},indent=2))
    print('Saved:',out)

if __name__=='__main__': main()
