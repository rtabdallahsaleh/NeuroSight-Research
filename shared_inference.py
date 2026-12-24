"""Shared inference primitives for the uploaded EfficientNet pipeline.
TensorFlow is imported lazily; probability utilities are usable without it.
"""
import numpy as np

def resize_bytes(data, hw=(224,224)):
    import tensorflow as tf
    x=tf.io.decode_image(data, channels=3, expand_animations=False)
    return tf.image.resize(x, hw, method="bilinear").numpy().astype("float32")

def normalize_batch(x, mode="robust", percentiles=(0.5,99.5)):
    import tensorflow as tf
    x=tf.convert_to_tensor(x,dtype=tf.float32)
    def one(im):
        if mode=="standardize":
            mean=tf.reduce_mean(im,axis=[0,1],keepdims=True)
            std=tf.math.reduce_std(im,axis=[0,1],keepdims=True)
            return (tf.clip_by_value((im-mean)/tf.maximum(std,1.),-3.,3.)+3.)*(255./6.)
        if mode!="robust":
            raise ValueError("Unknown normalization mode")
        flat=tf.sort(tf.reshape(tf.image.resize(im[...,:1],[96,96],method="area"),[-1]))
        n=tf.cast(tf.maximum(tf.shape(flat)[0]-1,1),tf.float32)
        lo=tf.gather(flat,tf.cast(tf.round(np.clip(percentiles[0]/100,0,.49)*n),tf.int32))
        hi=tf.gather(flat,tf.cast(tf.round(np.clip(percentiles[1]/100,.51,1)*n),tf.int32))
        valid=hi>lo+1e-3
        lo=tf.where(valid,lo,0.); hi=tf.where(valid,hi,255.)
        return tf.clip_by_value((tf.clip_by_value(im,lo,hi)-lo)/tf.maximum(hi-lo,1e-3),0.,1.)*255.
    return tf.map_fn(one,x,fn_output_signature=tf.float32)

def views(x,n):
    if n not in (1,2,4): raise ValueError("TTA views must be 1, 2 or 4")
    v=[x]
    if n>=2: v.append(np.flip(x,axis=2).copy())
    if n==4: v.extend([np.flip(x,axis=1).copy(),np.flip(x,axis=(1,2)).copy()])
    return v

def binary_temperature(p,t):
    # Match original float32 inference clipping. NLL is separately evaluated in float64.
    p=np.clip(np.asarray(p,dtype=np.float32),1e-6,1.-1e-6)
    z=np.log(p/(1.-p))/float(np.clip(t,.5,3.))
    return 1./(1.+np.exp(-z))

def subtype_temperature(p,t):
    p=np.asarray(p,dtype=np.float32)
    t=float(np.clip(t,.5,2.))
    if abs(t-1.)<1e-6: return p
    z=np.log(np.clip(p,1e-8,1.))/t
    e=np.exp(z-z.max(axis=-1,keepdims=True))
    return e/e.sum(axis=-1,keepdims=True)

def raw_predictions(binary, subtypes, x, n, weights):
    v=views(x,n)
    b=np.stack([binary.predict(y,verbose=0).reshape(-1) for y in v])
    stacks=np.stack([[m.predict(y,verbose=0) for y in v] for m in subtypes])
    # Training normalizes each model's averaged subtype outputs before ensembling.
    avg=stacks.mean(axis=1)
    avg=avg/np.clip(avg.sum(axis=-1,keepdims=True),1e-8,None)
    w=np.asarray(weights,dtype=np.float32)
    if len(w)!=len(subtypes): raise ValueError("Ensemble weight mismatch")
    w=np.clip(w,1e-6,None); w=w/w.sum()
    sub=np.tensordot(w,avg,axes=(0,0))
    sub=sub/np.clip(sub.sum(axis=-1,keepdims=True),1e-8,None)
    sv=np.tensordot(w,stacks,axes=(0,0))
    sv=sv/np.clip(sv.sum(axis=-1,keepdims=True),1e-8,None)
    return b.mean(axis=0),sub,b,sv

def combine(b,s,classes,subclasses):
    b=np.asarray(b); s=np.asarray(s)
    q=np.zeros((len(b),len(classes)),dtype=np.float32)
    q[:,classes.index("notumor")]=1-b
    for i,c in enumerate(subclasses): q[:,classes.index(c)]=b*s[:,i]
    return q/np.clip(q.sum(axis=1,keepdims=True),1e-8,None)

def labels(b,s,q,classes,subclasses,threshold,mode="hard_gate"):
    if mode!="hard_gate": return q.argmax(axis=1)
    subids=np.asarray([classes.index(c) for c in subclasses])
    return np.where(b>=threshold,subids[s.argmax(axis=1)],classes.index("notumor"))

def calibrated(b,s,meta):
    bc=binary_temperature(b,meta["binary_temperature"])
    sc=subtype_temperature(s,meta["subtype_temperature"])
    q=combine(bc,sc,meta["class_names"],meta["subtype_class_names"])
    y=labels(bc,sc,q,meta["class_names"],meta["subtype_class_names"],meta["tumor_threshold"],meta["pipeline_decision_mode"])
    return bc,sc,q,y

def binary_nll(y,p):
    p=np.clip(np.asarray(p,dtype=np.float64),1e-12,1-1e-12)
    y=np.asarray(y,dtype=np.float64)
    return float(-np.mean(y*np.log(p)+(1-y)*np.log1p(-p)))
