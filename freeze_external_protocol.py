"""Freeze the prespecified external representative-slice evaluation. No inference or retraining."""
import collections
import csv
import hashlib
import json
from pathlib import Path
import re
import shutil

EXPECTED = {'glioma': 495, 'meningioma': 136, 'notumor': 98, 'pituitary': 136}
MANIFEST_SHA = '3a4b3f32cc1ceaca8c60b701d5d97e7b10a562cd3dc901d8bc0c9e9acc6a2b10'
META = {'seed': 76, 'class_names': ['glioma','meningioma','notumor','pituitary'],
        'subtype_class_names': ['glioma','meningioma','pituitary'], 'binary_temperature': .95,
        'subtype_temperature': .8, 'tumor_threshold': .53, 'tta_views': 2,
        'pipeline_decision_mode': 'hard_gate', 'norm_mode': 'robust',
        'robust_percentiles': [.5,99.5], 'subtype_ensemble_size': 1, 'subtype_model_weights': [1.]}

def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()

def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))

def main():
    root = Path.cwd()
    ext = root/'external_data'
    audit = ext/'combined_audit_v1'
    manifest = audit/'provisional_manifest.csv'
    out = ext/'frozen_evaluation_v1'
    if out.exists():
        raise SystemExit(f'{out} already exists; preserve the frozen protocol; do not overwrite it.')
    if sha(manifest) != MANIFEST_SHA:
        raise ValueError('Manifest differs from the previously reported audit SHA-256. Stop and investigate.')
    report = json.loads((audit/'audit_report.json').read_text(encoding='utf-8-sig'))
    if report['total'] != 865 or report['counts'] != EXPECTED or report['cross_cohort_flagged_comparisons'] != 0 or report['model_inference_performed'] is not False:
        raise ValueError('Unexpected combined audit report')
    rows = read_csv(manifest)
    if collections.Counter(r['label'] for r in rows) != EXPECTED:
        raise ValueError('Unexpected class counts')
    if len({(r['label'],r['patient_id']) for r in rows}) != 865 or any(not r['patient_id'].strip() for r in rows):
        raise ValueError('Missing or duplicate within-class patient identifier')
    if len({r['relative_path'] for r in rows}) != 865 or len({r['sha256'] for r in rows}) != 865:
        raise ValueError('Duplicate paths or file hashes')
    for i,r in enumerate(rows,1):
        p=(ext/r['relative_path']).resolve()
        if not p.is_relative_to(ext.resolve()) or sha(p) != r['sha256'].lower():
            raise ValueError(f'Image path/hash mismatch: {p}')
        if i%100==0 or i==len(rows): print(f'External image hashes verified: {i}/{len(rows)}',flush=True)
    exclusions=read_csv(audit/'exclusions.csv')
    if {r['image'] for r in exclusions} != {'notumor_048.png','notumor_057.png','notumor_085.png'} or len(exclusions)!=3:
        raise ValueError('Unexpected exclusions')
    models=root/'option_b_models'/'final_selected_model'
    meta=json.loads((models/'pipeline_meta.json').read_text(encoding='utf-8-sig'))
    for k,v in META.items():
        if meta.get(k)!=v: raise ValueError(f'Frozen model setting differs: {k}={meta.get(k)!r}; expected {v!r}')
    # Compare the actual inference artifacts against the earlier recorded digest ledger.
    ledger=root/'option_b_models'/'final_model_sha256.csv'
    prior=set(re.findall(r'\b[0-9a-fA-F]{64}\b',ledger.read_text(encoding='utf-8-sig').lower()))
    files=[models/'tumor_binary_model.keras',models/'tumor_subtype_model.keras',models/'pipeline_meta.json',models/'class_names.json',root/'option_b_training'/'shared_inference.py',root/'option_b_training'/'train_development.py']
    model_hashes={p.relative_to(root).as_posix():sha(p) for p in files}
    for p,h in model_hashes.items():
        if h not in prior: raise ValueError(f'Artifact digest not found in the prior freezing ledger: {p}')
    if json.loads((models/'class_names.json').read_text(encoding='utf-8-sig'))!=META['class_names']:
        raise ValueError('Class order mismatch')
    protocol={
        'version':'1.0', 'scope':'Retrospective multi-source external representative-slice evaluation; not whole-volume detection or definitive patient-independent clinical validation.',
        'counts':EXPECTED,'total':865,'primary_population':'All 865 retained records; no balancing, downsampling or post-prediction exclusion. If an integrity or inference error occurs, stop and document it before proceeding.',
        'manifest_sha256':MANIFEST_SHA,'model_hashes':model_hashes,'prior_model_ledger_sha256':sha(ledger),
        'model_settings':meta,'input':'Use exact audited PNG bytes; RGB decoding, bilinear 224x224 resize, frozen robust normalization (0.5/99.5 percentiles); shared_inference.py; original and horizontal-flip views averaged before calibration.',
        'decision':'Apply frozen temperature scaling and hard tumor gate; tumor if calibrated binary probability >= 0.53, then highest calibrated subtype probability. No external fitting or threshold tuning.',
        'primary_endpoint':'Four-class macro F1 using hard-gate predictions on all retained records.',
        'secondary_endpoints':['Accuracy','Per-class precision, recall, specificity and F1 with support','Four-class confusion matrix','Binary tumor sensitivity, specificity, ROC AUC and confusion matrix','Macro one-vs-rest multiclass ROC AUC using combined probabilities','Multiclass NLL and Brier score','15-bin equal-count adaptive ECE using hard-gate predicted-class probability','Per-source/class recall and counts'],
        'uncertainty':'95% percentile bootstrap intervals, 2000 replicates, RNG seed 2026, resample records with replacement within each class at fixed class counts; report as conditional on these cohorts and recorded identifiers, not independent sites or proven unique patients across development and evaluation.',
        'exclusions':exclusions,
        'glioma_flag_review':'Four flagged pairs reviewed visually; distinct image anatomy and lesion appearance; retain all. Not a proof of distinct patients.',
        'limitations':['One source per diagnostic class: diagnosis is confounded with source, acquisition and preprocessing; cannot separate these effects.','Tumor cohorts contain selected tumor-bearing slices (including annotation-guided selection); healthy cohort uses middle axial noncontrast T1; not a screening or whole-volume detection study.','Original Kaggle dataset lacks reliable patient identifiers and has unresolved exact version/7200 vs published inventory; image-level screening cannot establish patient independence or rule out transformed duplicates.','Unequal class counts; overall accuracy and calibration depend on cohort composition; no estimate of clinical prevalence or deployment performance.','Clinical provenance and licensing must be cited from source repositories; image review does not verify clinical diagnosis independently.'],
        'model_inference_performed':False
    }
    out.mkdir(parents=True,exist_ok=False)
    shutil.copyfile(manifest,out/'evaluation_manifest.csv')
    shutil.copyfile(audit/'exclusions.csv',out/'exclusions.csv')
    shutil.copyfile(audit/'audit_report.json',out/'combined_audit_report.json')
    (out/'evaluation_protocol.json').write_text(json.dumps(protocol,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps({'status':'protocol frozen; no inference performed','counts':EXPECTED,'total':865,'manifest_sha256':sha(out/'evaluation_manifest.csv'),'protocol_sha256':sha(out/'evaluation_protocol.json'),'model_artifacts_verified_against_prior_ledger':len(model_hashes),'model_inference_performed':False},indent=2))
    print('Saved:',out)

if __name__=='__main__': main()
