"""Read-only replay on development validation data using frozen external inference code.
Does not touch external predictions or train/tune any model.
Run from the brain_tumor_app project directory.
"""
import hashlib
import json
import sys
from pathlib import Path
import numpy as np

ROOT = Path.cwd().resolve()
MODEL = ROOT / "option_b_models" / "final_selected_model"
DATA = ROOT / "data_development_v2"
PROTOCOL = ROOT / "external_data" / "frozen_evaluation_v1" / "evaluation_protocol.json"

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    if sha(PROTOCOL) != "5e09cb7f8f5e03c10930ab0e724eee0efc21d46da4192d6fdf0c97b2b57a651b":
        raise ValueError("Frozen protocol digest mismatch")
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    for rel, digest in protocol["model_hashes"].items():
        if sha(ROOT / rel) != digest:
            raise ValueError("Frozen artifact changed: " + rel)
    meta = json.loads((MODEL / "pipeline_meta.json").read_text(encoding="utf-8"))
    if meta != protocol["model_settings"]:
        raise ValueError("Model settings mismatch")
    sys.path.insert(0, str(ROOT / "option_b_training"))
    import shared_inference as shared
    import train_development as train
    verified = train.verify(DATA)
    if verified["manifest_sha256"] != "2fcadde7d122d94ffb82dc4ff2c0ecb3a80a70572f68469a1a7c2645e014621a":
        raise ValueError("Development manifest changed")
    import tensorflow as tf
    from sklearn.metrics import f1_score
    tf.keras.utils.set_random_seed(76)
    tf.config.experimental.enable_op_determinism()
    refpath = MODEL / "validation_predictions_2_view.npz"
    if not refpath.exists():
        refpath = ROOT / "option_b_models" / "seed_76" / refpath.name
    with np.load(refpath, allow_pickle=False) as ref:
        baseline = {k:ref[k] for k in ("y_true","binary_raw","subtype_raw","probabilities","predictions")}
    if len(baseline["y_true"]) != 1374 or int(np.sum(baseline["y_true"] == baseline["predictions"])) != 1186:
        raise ValueError("Unexpected seed-76 validation reference")
    ds = tf.keras.utils.image_dataset_from_directory(
        DATA / "val", class_names=meta["class_names"], image_size=(224,224),
        batch_size=32, shuffle=False, seed=76, interpolation="bilinear")
    paths = [Path(x) for x in ds.file_paths]
    if len(paths) != 1374:
        raise ValueError("Unexpected validation inventory")
    binary = tf.keras.models.load_model(MODEL / "tumor_binary_model.keras", compile=False)
    subtype = tf.keras.models.load_model(MODEL / "tumor_subtype_model.keras", compile=False)
    bs, ss, ys = [], [], []
    max_resize_diff = 0.0
    pos = 0
    for x, y in ds:
        n = len(y)
        batch = np.stack([shared.resize_bytes(f.read_bytes()) for f in paths[pos:pos+n]])
        max_resize_diff = max(max_resize_diff, float(np.max(np.abs(batch-x.numpy()))))
        batch = shared.normalize_batch(batch, mode=meta["norm_mode"], percentiles=meta["robust_percentiles"]).numpy()
        b,s,_,_ = shared.raw_predictions(binary,[subtype],batch,meta["tta_views"],meta["subtype_model_weights"])
        bs.append(b); ss.append(s); ys.append(y.numpy())
        pos += n
        if pos % 128 == 0 or pos == len(paths):
            print(f"Validation replay: {pos}/{len(paths)}", flush=True)
    y = np.concatenate(ys)
    b = np.concatenate(bs)
    s = np.concatenate(ss)
    _,_,q,pred = shared.calibrated(b,s,meta)
    if not np.array_equal(y,baseline["y_true"]):
        raise ValueError("Validation label order differs")
    report = {
        "scope":"development validation replay only; no external inference or tuning",
        "validation_records":len(y),
        "reference_accuracy":float(np.mean(y==baseline["predictions"])),
        "replayed_accuracy":float(np.mean(y==pred)),
        "reference_macro_f1":float(f1_score(y,baseline["predictions"],average="macro")),
        "replayed_macro_f1":float(f1_score(y,pred,average="macro")),
        "max_resize_difference_vs_training_loader":max_resize_diff,
        "max_raw_binary_difference":float(np.max(np.abs(b-baseline["binary_raw"]))),
        "max_raw_subtype_difference":float(np.max(np.abs(s-baseline["subtype_raw"]))),
        "max_combined_probability_difference":float(np.max(np.abs(q-baseline["probabilities"]))),
        "label_disagreements":int(np.sum(pred!=baseline["predictions"])),
        "reference_npz_sha256":sha(refpath),
        "tensorflow":tf.__version__,
    }
    print(json.dumps(report,indent=2))
    print("No files modified. No training or external inference performed.")
if __name__ == "__main__":
    main()
