"""Verify extracted external MRI manifests, record prespecified exclusions, and screen across cohorts. No model inference."""
import argparse
import collections
import csv
import json
from pathlib import Path
import numpy as np
import cv2
from audit_notumor_external import features, phash, similarity, sha, write_csv

EXPECTED = {'glioma':495,'meningioma':136,'pituitary':136,'notumor':101}
EXCLUDE = {
    'notumor_048.png': ('NKI-TRT-20-5','Duplicate source subject 1427581; retain NKI-RS-22-3 / notumor_003.png'),
    'notumor_057.png': ('NKI-TRT-20-14','Duplicate source subject 3808535; retain NKI-RS-22-14 / notumor_014.png'),
    'notumor_085.png': ('Colin27-1','Template, not an individual examination'),
}
RETAIN = {'notumor_003.png':'NKI-RS-22-3','notumor_014.png':'NKI-RS-22-14'}

def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',type=Path,default=Path('external_data'))
    ap.add_argument('--output',type=Path,default=Path('external_data/combined_audit_v1'))
    a=ap.parse_args()
    if a.output.exists(): raise SystemExit('Output already exists; specify a new --output directory.')
    cv2.setNumThreads(1)
    records=[]; excluded=[]; retained=[]; hashes={}
    for cls, expected in EXPECTED.items():
        folder=a.root/cls/'audit_v1'; manifest=folder/'image_manifest.csv'
        rows=read_csv(manifest); report=json.loads((folder/'audit_report.json').read_text(encoding='utf-8'))
        if len(rows)!=expected or report['external_images_extracted']!=expected or report['flagged_overlap_images']!=0 or report['original_images_verified']!=7200 or report['model_inference_performed'] is not False:
            raise ValueError(f'{cls}: unexpected audit result')
        if len({r['image'] for r in rows})!=expected or len({r['patient_id'] for r in rows if r['patient_id'].strip()})!=expected:
            raise ValueError(f'{cls}: invalid image or patient IDs')
        hashes[cls]=sha(manifest.read_bytes())
        names={r['image']:r['patient_id'] for r in rows}
        if cls=='notumor':
            for n,p in RETAIN.items():
                if names.get(n)!=p: raise ValueError(f'Unexpected retained record {n}')
            for n,(p,_) in EXCLUDE.items():
                if names.get(n)!=p: raise ValueError(f'Unexpected excluded record {n}')
            if {r['image'] for r in rows if r['is_template'].lower()=='true'}!={'notumor_085.png'}: raise ValueError('Unexpected template record')
        for r in rows:
            path=folder/'images'/r['image']; s,p,g,_,_=features(path.read_bytes())
            if s!=r['sha256'].lower() or r['flagged_against_original'].lower() not in ('false','0'): raise ValueError(f'Hash or audit mismatch: {path}')
            row=dict(label=cls,image=r['image'],relative_path=path.relative_to(a.root).as_posix(),patient_id=r['patient_id'],case_id=r['case_id'],slice_selection=r['slice_selection'],sha256=s,decoded_rgb_sha256=p)
            if cls=='notumor' and r['image'] in EXCLUDE:
                excluded.append(dict(row,reason=EXCLUDE[r['image']][1])); continue
            flip=np.ascontiguousarray(g[:,::-1]); records.append((row,g,flip,phash(g),phash(flip))); retained.append(row)
        print(f'{cls}: {expected} verified',flush=True)
    if len(retained)!=865 or len(excluded)!=3: raise ValueError('Unexpected cohort count')
    flags=[]; candidates=0; comparisons=0
    for i,(r,g,f,h,hf) in enumerate(records):
        for r2,g2,_,h2,_ in records[:i]:
            if r['label']==r2['label']: continue
            comparisons+=1
            for orientation,d,img in [('original',(h^h2).bit_count(),g),('horizontal_flip',(hf^h2).bit_count(),f)]:
                eb=orientation=='original' and r['sha256']==r2['sha256']; ep=orientation=='original' and r['decoded_rgb_sha256']==r2['decoded_rgb_sha256']
                if d>6 and not (eb or ep): continue
                candidates+=1; v=similarity(img,g2)
                if eb or ep or d<=3 or (d<=6 and v>=.95):
                    flags.append(dict(label=r['label'],image=r['image'],reference_label=r2['label'],reference_image=r2['image'],comparison=orientation,phash_hamming=d,ssim=round(v,6),exact_file=int(eb),exact_pixels=int(ep)))
    a.output.mkdir(parents=True,exist_ok=False)
    write_csv(a.output/'provisional_manifest.csv',list(retained[0]),retained)
    write_csv(a.output/'exclusions.csv',list(excluded[0]),excluded)
    write_csv(a.output/'cross_cohort_flags.csv',['label','image','reference_label','reference_image','comparison','phash_hamming','ssim','exact_file','exact_pixels'],flags)
    result=dict(status='provisional; review flags and provenance before final evaluation',counts=dict(collections.Counter(r['label'] for r in retained)),total=len(retained),excluded=len(excluded),cross_cohort_image_pairs=comparisons,candidate_orientation_comparisons=candidates,cross_cohort_flagged_comparisons=len(flags),input_manifest_sha256=hashes,provisional_manifest_sha256=sha((a.output/'provisional_manifest.csv').read_bytes()),model_inference_performed=False,limitations='pHash-screened SSIM and exact hashes cannot prove absence of transformed duplicates or patient overlap; cohort/class and acquisition confounding remain; glioma internal low-SSIM flags still need visual review')
    (a.output/'audit_report.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2)); print('Saved:',a.output.resolve())
if __name__=='__main__': main()
