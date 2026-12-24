"""Development-only EfficientNet B1/B2 training. No test data is read."""
import argparse, csv, hashlib, json, math, os, platform, sys, time
from pathlib import Path
import numpy as np

CLASSES=['glioma','meningioma','notumor','pituitary']
SUB=['glioma','meningioma','pituitary']
EXPECTED={'train':[1421,1342,1326,1406],'val':[355,336,331,352]}
EXT={'.jpg','.jpeg','.png','.bmp','.webp'}

def verify(root):
    manifest=root/'development_manifest.csv'
    report=json.loads((root/'development_creation_report.json').read_text(encoding='utf-8'))
    if report['retained_images']!=6869 or report['cross_component_overlap']!=0: raise ValueError('Unexpected creation report')
    rows=list(csv.DictReader(manifest.open(encoding='utf-8',newline='')))
    if len(rows)!=7200: raise ValueError('Unexpected source count')
    files=set(); hashes=set(); pixel=set(); components={}; counts={s:[0]*4 for s in EXPECTED}
    for r in rows:
        if r['disposition']!='retain': continue
        s,c,n=r['development_split'],r['class_name'],r['destination_filename']
        if s not in EXPECTED or c not in CLASSES or Path(n).name!=n: raise ValueError('Invalid manifest row')
        f=root/s/c/n
        if f in files or r['sha256'] in hashes or r['decoded_rgb_sha256'] in pixel: raise ValueError('Duplicate retained entry')
        if components.setdefault(r['similarity_component'],s)!=s: raise ValueError('Cross-component overlap')
        if hashlib.sha256(f.read_bytes()).hexdigest()!=r['sha256']: raise ValueError(f'Hash mismatch: {f}')
        files.add(f); hashes.add(r['sha256']);pixel.add(r['decoded_rgb_sha256']);counts[s][CLASSES.index(c)]+=1
    actual={f for s in EXPECTED for f in (root/s).rglob('*') if f.is_file() and f.suffix.lower() in EXT}
    if actual!=files or counts!=EXPECTED: raise ValueError('Unexpected image inventory')
    return {'counts':counts,'class_order':CLASSES,'manifest_sha256':hashlib.sha256(manifest.read_bytes()).hexdigest(),'cross_component_overlap':0,'patient_independence_verified':False}

def main():
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,choices=[42,59,76],default=42);p.add_argument('--project',type=Path,default=Path.cwd());p.add_argument('--verify-only',action='store_true');p.add_argument('--recover-binary',action='store_true',help='Recover seed 42 binary checkpoint from the documented export failure, then train subtype only.');a=p.parse_args()
    project=a.project.resolve(); data=project/'data_development_v2'; audit=verify(data); print(json.dumps(audit,indent=2),flush=True)
    if a.verify_only:return
    out=project/'option_b_models'/f'seed_{a.seed}'
    if a.recover_binary:
        if a.seed!=42:raise SystemExit('This recovery is specific to the recorded seed-42 run.')
        if not (out/'binary.best.weights.h5').is_file():raise SystemExit(f'Binary checkpoint not found: {out/"binary.best.weights.h5"}. Do not delete the directory.')
        old_settings=json.loads((out/'run_settings.json').read_text(encoding='utf-8'))
        if old_settings['seed']!=a.seed or old_settings['audit']['manifest_sha256']!=audit['manifest_sha256']:raise SystemExit('Checkpoint run settings do not match the audited data and seed.')
        terminal=json.loads(Path(__file__).with_name('seed42_binary_terminal_history.json').read_text(encoding='utf-8'))
        if terminal['manifest_sha256']!=audit['manifest_sha256']:raise SystemExit('Terminal history is for a different manifest.')
        for name in ('tumor_binary_model.keras','binary_history.json','subtype.best.weights.h5','tumor_subtype_model.keras','subtype_history.json','development_results.json','binary_recovery.json','tumor_binary_model.pending.keras'):
            if (out/name).exists():raise SystemExit(f'{name} already exists; preserve the files and review before retrying recovery.')
    elif out.exists():raise SystemExit(f'{out} already exists; preserve it or rename the incomplete folder before retrying.')
    import tensorflow as tf
    from sklearn.metrics import f1_score, roc_auc_score, confusion_matrix, classification_report
    import shared_inference as shared
    tf.keras.utils.set_random_seed(a.seed);tf.config.experimental.enable_op_determinism()
    if not a.recover_binary:out.mkdir(parents=True,exist_ok=False)
    def write(name,obj): (out/name).write_text(json.dumps(obj,indent=2,allow_nan=False),encoding='utf-8')
    if not a.recover_binary:write('run_settings.json',dict(seed=a.seed,audit=audit,python=sys.version,tensorflow=tf.__version__,platform=platform.platform(),devices=[d.name for d in tf.config.list_physical_devices()],image_size=224,batch_size=32,epochs_per_phase=5,stage_seed_policy='Global seed set at start; reset to the same run seed before subtype stage for reproducible stage-level initialization.',optimizer='AdamW without EMA',scope='development only; no test set accessed'))
    def raw(split,classes):
        return tf.keras.utils.image_dataset_from_directory(data/split,class_names=classes,image_size=(224,224),batch_size=32,shuffle=split=='train',seed=a.seed,interpolation='bilinear')
    def augment():return tf.keras.Sequential([tf.keras.layers.RandomFlip('horizontal'),tf.keras.layers.RandomRotation(.04),tf.keras.layers.RandomZoom(.10),tf.keras.layers.RandomTranslation(.04,.04),tf.keras.layers.RandomContrast(.12)])
    def make_ds(raw_ds,sub,training):
        aug=augment() if training else None
        def prep(x,y):
            x=shared.normalize_batch(x);x=tf.ensure_shape(x,[None,224,224,3])
            y=tf.one_hot(y,3) if sub else tf.cast(y!=CLASSES.index('notumor'),tf.float32)
            if training:
                x=aug(x,training=True); gamma=tf.random.uniform([tf.shape(x)[0],1,1,1],.92,1.08)
                x=tf.clip_by_value(tf.pow(tf.clip_by_value(x/255.,0.,1.),gamma)*255.+tf.random.normal(tf.shape(x),stddev=3.),0.,255.)
                if sub:
                    n=tf.shape(x)[0]; u=tf.random.gamma([n],.2);v=tf.random.gamma([n],.2);lam=u/tf.maximum(u+v,1e-12); perm=tf.random.shuffle(tf.range(n));w=lam[:,None,None,None];x=w*x+(1-w)*tf.gather(x,perm);y=lam[:,None]*y+(1-lam[:,None])*tf.gather(y,perm)
            return x,y
        return raw_ds.map(prep,num_parallel_calls=1).prefetch(1)
    class Schedule(tf.keras.optimizers.schedules.LearningRateSchedule):
        def __init__(self,peak,minimum,total,warm):self.peak=peak;self.minimum=minimum;self.total=total;self.warm=warm
        def __call__(self,step):
            s=tf.cast(step,tf.float32);w=tf.cast(self.warm,tf.float32);r=tf.clip_by_value((s-w)/max(1,self.total-self.warm),0.,1.)
            return tf.where(s<w,self.minimum+(self.peak-self.minimum)*s/tf.maximum(w,1.),self.minimum+(self.peak-self.minimum)*.5*(1+tf.cos(math.pi*r)))
        def get_config(self):
            return dict(peak=self.peak,minimum=self.minimum,total=self.total,warm=self.warm)
    def build_model(sub,weights):
        backbone=(tf.keras.applications.EfficientNetB2 if sub else tf.keras.applications.EfficientNetB1)(include_top=False,weights=weights,input_shape=(224,224,3));backbone.trainable=False
        inp=tf.keras.Input((224,224,3));x=backbone(inp,training=False);x=tf.keras.layers.GlobalAveragePooling2D()(x);x=tf.keras.layers.BatchNormalization()(x);x=tf.keras.layers.Dropout(.35)(x);model=tf.keras.Model(inp,tf.keras.layers.Dense(3 if sub else 1,activation='softmax' if sub else 'sigmoid')(x))
        return model,backbone
    def export_inference(model,name):
        # An uncompiled functional wrapper shares the graph/weights, without copying
        # the training optimizer or its learning-rate schedule.
        exported=tf.keras.Model(inputs=model.inputs,outputs=model.outputs,name=f'tumor_{name}_inference')
        path=out/f'tumor_{name}_model.keras';tmp=out/f'tumor_{name}_model.pending.keras'
        if path.exists() or tmp.exists():raise FileExistsError(path)
        exported.save(tmp)
        loaded=tf.keras.models.load_model(tmp,compile=False)
        sample=tf.zeros((1,224,224,3),dtype=tf.float32)
        np.testing.assert_allclose(np.asarray(model(sample,training=False)),np.asarray(loaded(sample,training=False)),rtol=1e-5,atol=1e-6)
        tmp.rename(path)
        return loaded
    def train_stage(sub):
        name='subtype' if sub else 'binary'; classes=SUB if sub else CLASSES
        tr=make_ds(raw('train',classes),sub,True);va=make_ds(raw('val',classes),sub,False)
        model,backbone=build_model(sub,weights='imagenet')
        monitor='val_accuracy' if sub else 'val_auc'; path=out/f'{name}.best.weights.h5';best=-float('inf');best_epoch=None;history=[]
        class SaveBest(tf.keras.callbacks.Callback):
            def on_epoch_end(self,epoch,logs=None):
                nonlocal best,best_epoch
                score=float(logs[monitor]);history.append(dict(epoch=epoch+1,**{k:float(v) for k,v in logs.items()}))
                if np.isfinite(score) and score>best:best=score;best_epoch=epoch+1;self.model.save_weights(path)
        steps=int(tf.data.experimental.cardinality(tr).numpy());cb=SaveBest();start=time.perf_counter()
        for phase in (0,1):
            if phase:
                model.load_weights(path);backbone.trainable=True
                for layer in backbone.layers[:-(100 if sub else 80)]:layer.trainable=False
            peak,minimum,decay= ((8e-4,2e-5,6e-5) if sub else (1e-3,3e-5,3e-5)) if phase==0 else ((1e-5,1e-7,1e-4) if sub else (1.2e-5,1e-7,1e-4))
            lr=Schedule(peak,minimum,5*steps,max(10 if phase==0 else 5,steps//(2 if phase==0 else 4)))
            model.compile(optimizer=tf.keras.optimizers.AdamW(learning_rate=lr,weight_decay=decay),loss=tf.keras.losses.CategoricalCrossentropy() if sub else tf.keras.losses.BinaryCrossentropy(),metrics=['accuracy'] if sub else ['accuracy',tf.keras.metrics.AUC(name='auc')])
            model.fit(tr,validation_data=va,initial_epoch=phase*5,epochs=(phase+1)*5,callbacks=[cb])
        model.load_weights(path)
        write(f'{name}_history.json',dict(best_epoch=best_epoch,monitor=monitor,best_score=best,seconds=time.perf_counter()-start,epochs=history))
        return export_inference(model,name)
    def recover_binary():
        checkpoint=out/'binary.best.weights.h5'
        print('Recovering saved binary weights; no binary retraining.',flush=True)
        # Match the ImageNet topology, including its extra input rescaling layer.
        model,_=build_model(False,weights='imagenet')
        model.load_weights(checkpoint)
        # Verify against the terminal's rounded validation metrics before using the checkpoint.
        auc=tf.keras.metrics.AUC(name='auc');accuracy=tf.keras.metrics.BinaryAccuracy()
        for x,y in make_ds(raw('val',CLASSES),False,False):
            pred=model(x,training=False);auc.update_state(y,pred);accuracy.update_state(y,pred)
        score=float(auc.result().numpy()); acc=float(accuracy.result().numpy())
        print(json.dumps({'recovered_validation_auc':score,'recovered_validation_accuracy':acc},indent=2),flush=True)
        best_row=terminal['epochs'][terminal['best_epoch']-1]
        if abs(score-best_row['val_auc'])>0.0002 or abs(acc-best_row['val_accuracy'])>0.0002:
            raise RuntimeError('Recovered checkpoint validation metrics differ from the recorded best epoch. Original weights preserved; investigate before continuing.')
        loaded=export_inference(model,'binary')
        write('binary_history.json',dict(best_epoch=terminal['best_epoch'],monitor='val_auc',best_score=score,seconds=None,reported_epoch_seconds_sum=terminal['reported_epoch_seconds_sum'],epochs=terminal['epochs'],source=terminal['source'],checkpoint_revalidated=True))
        write('binary_recovery.json',dict(seed=a.seed,checkpoint=checkpoint.name,checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),manifest_sha256=audit['manifest_sha256'],recovered_validation_auc=score,recovered_validation_accuracy=acc,export_parity='passed on zero-input smoke test',binary_retrained=False,subtype_seed=a.seed,subtype_rng_policy='reset global seed before subtype stage; original process RNG state not available',source=terminal['source']))
        print('Binary checkpoint recovered and exported successfully.',flush=True)
        return loaded
    binary=recover_binary() if a.recover_binary else train_stage(False)
    # Same stage-specific reset for recovered and subsequent fresh runs.
    tf.keras.utils.set_random_seed(a.seed)
    print('Starting subtype training.',flush=True)
    subtype=train_stage(True)
    def nll(y,q):return float(-np.log(np.clip(q[np.arange(len(y)),y].astype('float64'),1e-12,1)).mean())
    def ece(y,q,pred):
        conf=q[np.arange(len(y)),pred];ok=pred==y
        return float(sum(len(ix)/len(y)*abs(conf[ix].mean()-ok[ix].mean()) for ix in np.array_split(np.argsort(conf),15)))
    ys=[];bs={1:[],2:[]};ss={1:[],2:[]};start=time.perf_counter()
    for x,y in raw('val',CLASSES):
        z=shared.normalize_batch(x).numpy();b0=binary.predict(z,verbose=0).reshape(-1);s0=subtype.predict(z,verbose=0);flip=np.flip(z,axis=2).copy();b1=binary.predict(flip,verbose=0).reshape(-1);s1=subtype.predict(flip,verbose=0)
        ys.extend(y.numpy());bs[1].extend(b0);ss[1].extend(s0);bs[2].extend((b0+b1)/2);ss[2].extend((s0+s1)/2)
    y=np.asarray(ys);yb=(y!=CLASSES.index('notumor')).astype(int);results={}; metas={}
    for v in (1,2):
        b=np.asarray(bs[v]);s=np.asarray(ss[v]);bt=min(np.linspace(.7,1.8,23),key=lambda t:shared.binary_nll(yb,shared.binary_temperature(b,t)));bc=shared.binary_temperature(b,bt)
        st=min(np.linspace(.75,1.35,13),key=lambda t:nll(y,shared.combine(bc,shared.subtype_temperature(s,t),CLASSES,SUB)));sc=shared.subtype_temperature(s,st)
        threshold=max(np.linspace(.30,.90,61),key=lambda t:f1_score(yb,bc>=t,zero_division=0));q=shared.combine(bc,sc,CLASSES,SUB);pred=shared.labels(bc,sc,q,CLASSES,SUB,threshold)
        q0=shared.combine(b,s,CLASSES,SUB);p0=shared.labels(b,s,q0,CLASSES,SUB,threshold)
        def metrics(q,p):return dict(accuracy=float(np.mean(y==p)),macro_f1=float(f1_score(y,p,average='macro',zero_division=0)),nll=nll(y,q),brier=float(np.mean(np.sum((q-np.eye(4)[y])**2,axis=1))),adaptive_gate_ece=ece(y,q,p),adaptive_argmax_ece=ece(y,q,q.argmax(axis=1)),auc_ovr_macro=float(roc_auc_score(y,q,multi_class='ovr',average='macro')),confusion_matrix=confusion_matrix(y,p,labels=range(4)).tolist(),classification_report=classification_report(y,p,labels=range(4),target_names=CLASSES,output_dict=True,zero_division=0))
        results[str(v)]={'tuned':metrics(q,pred),'uncalibrated_same_numeric_threshold':metrics(q0,p0),'binary_auc':float(roc_auc_score(yb,b)),'binary_confusion_matrix':confusion_matrix(yb,bc>=threshold,labels=[0,1]).tolist(),'binary_temperature':float(bt),'subtype_temperature':float(st),'tumor_threshold':float(threshold)}
        metas[v]=dict(class_names=CLASSES,subtype_class_names=SUB,binary_temperature=float(bt),subtype_temperature=float(st),tumor_threshold=float(threshold),tta_views=v,pipeline_decision_mode='hard_gate',norm_mode='robust',robust_percentiles=[.5,99.5],subtype_ensemble_size=1,subtype_model_weights=[1.],seed=a.seed)
        np.savez_compressed(out/f'validation_predictions_{v}_view.npz',y_true=y,binary_raw=b,subtype_raw=s,probabilities=q,predictions=pred)
    # Predeclared: max validation macro-F1; ties prefer one view.
    best=max((1,2),key=lambda v:results[str(v)]['tuned']['macro_f1'])
    write('pipeline_meta.json',metas[best]);write('class_names.json',CLASSES)
    write('development_results.json',dict(seed=a.seed,scope='tuned development validation only; not independent',selected_views=best,selection_rule='maximum validation macro F1; ties prefer one view',validation_inference_seconds=time.perf_counter()-start,results=results))
    print('Completed development training:',out,flush=True)

if __name__=='__main__':main()
