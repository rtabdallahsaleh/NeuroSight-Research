"""Research-only Streamlit entry point for the frozen Seed 76 model.
Run `python app/streamlit_research_app.py --verify` before opening the UI.
No training, tuning, or modifications to the original application or evaluation.
"""
import csv
import hashlib
import importlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EXTERNAL = ROOT / 'external_data'
FROZEN = EXTERNAL / 'frozen_evaluation_v1'
RESULTS = EXTERNAL / 'external_results_v1'
MODEL_DIR = ROOT / 'option_b_models' / 'final_selected_model'
CLASSES = ['glioma', 'meningioma', 'notumor', 'pituitary']
DISPLAY = {'glioma': 'Glioma', 'meningioma': 'Meningioma', 'notumor': 'No tumor', 'pituitary': 'Pituitary tumor'}
PROTOCOL_SHA = '5e09cb7f8f5e03c10930ab0e724eee0efc21d46da4192d6fdf0c97b2b57a651b'
MANIFEST_SHA = '3a4b3f32cc1ceaca8c60b701d5d97e7b10a562cd3dc901d8bc0c9e9acc6a2b10'
REFERENCE_SHA = '47a240a31a5b49b76d8c49fd85a818c5ad0df477c1ff23d8720f25af8b31e140'
REPORT_SHA = 'b4c02e9910cde72059916fb0699ebd494358c8456167f8372221a91206b71266'
TOL = 1e-5


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def check(path, digest):
    if sha(path) != digest:
        raise ValueError(f'Integrity check failed: {path}')


def load_runtime():
    check(FROZEN / 'evaluation_protocol.json', PROTOCOL_SHA)
    protocol = json.loads((FROZEN / 'evaluation_protocol.json').read_text(encoding='utf-8'))
    for rel, digest in protocol['model_hashes'].items():
        check(ROOT / rel, digest)
    sys.path.insert(0, str(ROOT))
    from release_integrity import verify_release
    verify_release(ROOT, protocol)
    meta = json.loads((MODEL_DIR / 'pipeline_meta.json').read_text(encoding='utf-8'))
    if meta != protocol['model_settings'] or meta['seed'] != 76 or meta['class_names'] != CLASSES:
        raise ValueError('Unexpected model settings')
    check(RESULTS / 'external_results.json', REPORT_SHA)
    report = json.loads((RESULTS / 'external_results.json').read_text(encoding='utf-8'))
    if report['model_hashes'] != protocol['model_hashes'] or report['protocol_sha256'] != PROTOCOL_SHA:
        raise ValueError('Evaluation report does not match model')
    module_dir = ROOT / 'option_b_training'
    sys.path.insert(0, str(module_dir))
    shared = importlib.import_module('shared_inference')
    if Path(shared.__file__).resolve() != (module_dir / 'shared_inference.py').resolve():
        raise ValueError('Wrong shared inference module')
    import tensorflow as tf
    tf.keras.utils.set_random_seed(76)
    tf.config.experimental.enable_op_determinism()
    binary = tf.keras.models.load_model(MODEL_DIR / 'tumor_binary_model.keras', compile=False)
    subtype = tf.keras.models.load_model(MODEL_DIR / 'tumor_subtype_model.keras', compile=False)
    return shared, binary, subtype, meta, report


def predict_bytes(runtime, data):
    """Identical raw-byte input and shared inference sequence to frozen evaluation."""
    shared, binary, subtype, meta, _ = runtime
    resized = shared.resize_bytes(data)
    z = shared.normalize_batch(np.stack([resized]), mode=meta['norm_mode'], percentiles=meta['robust_percentiles']).numpy()
    rb, rs, _, _ = shared.raw_predictions(binary, [subtype], z, meta['tta_views'], meta['subtype_model_weights'])
    b, s, q, pred = shared.calibrated(rb, rs, meta)
    arrays = {'binary_raw': rb, 'subtype_raw': rs, 'binary_calibrated': b, 'subtype_calibrated': s, 'probabilities': q, 'predictions': pred}
    shapes = {'binary_raw': (1,), 'subtype_raw': (1,3), 'binary_calibrated': (1,), 'subtype_calibrated': (1,3), 'probabilities': (1,4), 'predictions': (1,)}
    if any(np.asarray(a).shape != shapes[k] or not np.all(np.isfinite(a)) for k,a in arrays.items()):
        raise ValueError('Unexpected model output')
    if np.any(q < 0) or np.any(q > 1) or not np.allclose(q.sum(axis=1), 1, atol=1e-6):
        raise ValueError('Invalid class probabilities')
    return {k: a[0] for k,a in arrays.items()}


def verify():
    """Replay 8 records per class using exactly the single-image UI function."""
    check(FROZEN / 'evaluation_manifest.csv', MANIFEST_SHA)
    check(RESULTS / 'external_predictions.npz', REFERENCE_SHA)
    with (FROZEN / 'evaluation_manifest.csv').open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    y = np.array([CLASSES.index(r['label']) for r in rows])
    runtime = load_runtime()
    rng = np.random.default_rng(2026)
    idx = sorted(int(i) for j in range(4) for i in rng.choice(np.flatnonzero(y == j), 8, replace=False))
    keys = ['binary_raw', 'subtype_raw', 'binary_calibrated', 'subtype_calibrated', 'probabilities']
    max_diff = {k: 0.0 for k in keys}
    mismatches = 0
    with np.load(RESULTS / 'external_predictions.npz', allow_pickle=False) as ref:
        if len(rows) != 865 or not np.array_equal(ref['y_true'], y):
            raise ValueError('Reference labels/manifest mismatch')
        for n,i in enumerate(idx, 1):
            r = rows[i]
            path = (EXTERNAL / r['relative_path']).resolve()
            if not path.is_relative_to(EXTERNAL.resolve()):
                raise ValueError('Image outside external data directory')
            data = path.read_bytes()
            if hashlib.sha256(data).hexdigest() != r['sha256']:
                raise ValueError(f'Image hash mismatch: {path}')
            result = predict_bytes(runtime, data)
            for k in keys:
                d = float(np.max(np.abs(np.asarray(result[k], dtype=np.float64) - ref[k][i])))
                max_diff[k] = max(max_diff[k], d)
            mismatches += int(result['predictions'] != ref['predictions'][i])
            print(f'App parity: {n}/{len(idx)}', flush=True)
    passed = mismatches == 0 and max(max_diff.values()) <= TOL
    print(json.dumps({'status': 'PASS' if passed else 'FAIL', 'scope': 'Single-image app inference replay on 32 previously evaluated records; not a new external test', 'records': len(idx), 'records_per_class': 8, 'sampling_seed': 2026, 'absolute_tolerance': TOL, 'max_absolute_differences': max_diff, 'label_disagreements': mismatches, 'training_or_tuning_performed': False, 'original_results_modified': False}, indent=2))
    if not passed:
        raise SystemExit(1)


def ui():
    import streamlit as st
    st.set_page_config(page_title='NeuroSight | Research prototype', layout='wide')
    st.title('NeuroSight | MRI classification research prototype')
    st.caption('Frozen Seed 76 · EfficientNetB1 + EfficientNetB2 · representative 2D slices')
    st.error('Research demonstration only. Not for diagnosis, clinical decision support, screening, or ruling out tumors. External performance was poor, including frequent false-negative tumor predictions. Do not use this output for patient care.')
    cached_load = st.cache_resource(show_spinner='Verifying frozen artifacts and loading models…')(load_runtime)
    try:
        runtime = cached_load()
    except Exception as exc:
        st.error(f'Model initialization stopped: {exc}')
        st.stop()
    report = runtime[4]
    a, b, c = st.columns(3)
    a.metric('Development validation accuracy', '86.32%', help='1,374 development validation images; model selection used this partition.')
    b.metric('External slice accuracy', f"{report['accuracy']['estimate']:.2%}", help='865 previously evaluated slices; not clinical validation.')
    c.metric('External macro F1', f"{report['primary_macro_f1']['estimate']:.2%}")
    st.caption('External sources differ by class, MRI acquisition, preprocessing and slice selection. Patient independence is not definitively established. Scores are model outputs, not reliable clinical probabilities.')
    st.divider()
    uploaded = st.file_uploader('Upload a de-identified research MRI slice (PNG or JPEG)', type=['png','jpg','jpeg'])
    if uploaded is None:
        return
    data = uploaded.getvalue()
    if not data or len(data) > 20*1024*1024:
        st.error('Use a nonempty file of at most 20 MB.')
        return
    left,right = st.columns([1,1])
    with left:
        st.image(data, caption='Uploaded research slice', width=360)
    with right:
        if st.button('Run frozen research inference', type='primary'):
            try:
                with st.spinner('Running inference…'):
                    result = predict_bytes(runtime, data)
            except Exception as exc:
                st.error(f'Inference stopped: {exc}')
                return
            label = CLASSES[int(result['predictions'])]
            st.subheader(f'Model output: {DISPLAY[label]}')
            st.warning('This label is not a diagnosis. A no-tumor output does not rule out a tumor.')
            st.write(f"Binary tumor score: {float(result['binary_calibrated']):.4f} (fixed gate: 0.53)")
            st.table([{'Class': DISPLAY[k], 'Combined model score': round(float(v), 6)} for k,v in zip(CLASSES, result['probabilities'])])
            st.caption('The hard-gate output may differ from the largest combined score. No thresholds or calibration parameters were changed.')


if __name__ == '__main__':
    if '--verify' in sys.argv:
        verify()
    else:
        ui()
