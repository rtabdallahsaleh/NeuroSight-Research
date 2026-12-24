"""Extract one axial T1c slice per selected BraTS meningioma exam and screen for image overlap. No model inference."""
import argparse, collections, csv, hashlib, io, json
from pathlib import Path
import numpy as np
from PIL import Image
import cv2
from scipy.fft import dctn


def sha(b):
    return hashlib.sha256(b).hexdigest()


def features(b):
    with Image.open(io.BytesIO(b)) as im:
        fmt = im.format
        rgb = np.asarray(im.convert('RGB'))
        gray = np.asarray(im.convert('L').resize((128,128), Image.Resampling.BILINEAR), dtype=np.uint8)
    return sha(b), sha(str(rgb.shape).encode()+rgb.tobytes()), gray, fmt, list(rgb.shape[:2])


def phash(g):
    d = dctn(cv2.resize(g.astype(np.float32)/255, (32,32), interpolation=cv2.INTER_AREA), norm='ortho')[:8,:8].ravel()
    return int.from_bytes(np.packbits(d>np.median(d[1:])).tobytes(), 'big')


def similarity(x,y):
    x=x.astype(np.float32)/255; y=y.astype(np.float32)/255
    blur=lambda a: cv2.GaussianBlur(a,(11,11),1.5)
    a,b=blur(x),blur(y)
    v1,v2=blur(x*x)-a*a,blur(y*y)-b*b
    cov=blur(x*y)-a*b
    z=((2*a*b+.01**2)*(2*cov+.03**2))/((a*a+b*b+.01**2)*(v1+v2+.03**2))
    return float(z[5:-5,5:-5].mean())


def write_csv(path, fields, rows):
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)


def extract_slice(image_path, mask_path):
    import nibabel as nib
    image = nib.as_closest_canonical(nib.load(str(image_path)))
    mask = nib.as_closest_canonical(nib.load(str(mask_path)))
    if len(image.shape)!=3 or image.shape!=mask.shape or not np.allclose(image.affine,mask.affine,atol=1e-4,rtol=0):
        raise ValueError(f'Image/mask grid mismatch: {image_path}')
    if nib.aff2axcodes(image.affine)!=('R','A','S') or not np.allclose(image.affine[:3,:3], np.diag(np.diag(image.affine[:3,:3])),atol=1e-4,rtol=0):
        raise ValueError(f'Expected axis-aligned RAS volume: {image_path}')
    v=image.get_fdata(dtype=np.float32); m=mask.get_fdata(dtype=np.float32)
    if not np.isfinite(v).all() or not np.isfinite(m).all(): raise ValueError(f'Nonfinite voxels: {image_path}')
    labels=set(np.unique(m).tolist())
    if not labels.issubset({0,1,2,3}): raise ValueError(f'Unexpected mask labels {labels}: {mask_path}')
    areas=np.count_nonzero((m==1)|(m==3),axis=(0,1))
    if areas.max()==0: raise ValueError(f'No annotated tumor core: {mask_path}')
    z=int(np.argmax(areas)) # ties: lowest RAS axial index
    sl=v[:,:,z]
    fg=sl[sl!=0]
    if fg.size==0: raise ValueError(f'Empty T1c slice: {image_path}')
    lo,hi=np.percentile(fg,[1,99])
    if hi<=lo: raise ValueError(f'Invalid intensity range: {image_path}')
    gray=np.rint(np.clip((sl-lo)/(hi-lo),0,1)*255).astype(np.uint8)
    gray[sl==0]=0
    # RAS: left-to-right increasing X; superior-in-plane (anterior) at top.
    gray=np.ascontiguousarray(gray.T[::-1,:])
    stream=io.BytesIO(); Image.fromarray(gray).save(stream,format='PNG')
    return stream.getvalue(), z, int(areas[z]), float(lo), float(hi), list(image.shape)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',type=Path,default=Path('external_data/meningioma'))
    ap.add_argument('--source',type=Path,default=Path('data_final'))
    ap.add_argument('--manifest',type=Path,default=Path('option_b_audit/development_manifest.csv'))
    ap.add_argument('--output',type=Path,default=Path('external_data/meningioma/audit_v1'))
    a=ap.parse_args(); cv2.setNumThreads(1)
    if a.output.exists(): raise SystemExit('Output already exists. Use --output with a new folder name; no existing files changed.')
    with a.manifest.open(encoding='utf-8-sig',newline='') as f: src=list(csv.DictReader(f))
    paths=[r['source_relative_path'] for r in src]
    if len(paths)!=7200 or len(set(paths))!=7200: raise ValueError('Expected 7200 distinct original manifest paths')
    actual={p.relative_to(a.source).as_posix() for p in a.source.rglob('*') if p.is_file() and p.suffix.lower() in ('.jpg','.jpeg','.png','.bmp','.webp')}
    if actual!=set(paths): raise ValueError('Original dataset file list differs from the audited manifest')
    selection=a.root/'selection_manifest.csv'
    with selection.open(encoding='utf-8-sig',newline='') as f: selected=list(csv.DictReader(f))
    if len(selected)!=136 or len({r['patient_id'] for r in selected})!=136 or len({r['exam_id'] for r in selected})!=136:
        raise ValueError('Expected 136 selected unique patient IDs and examination IDs')
    if any(r['exam_id'].rsplit('-',1)[0]!=r['patient_id'] for r in selected): raise ValueError('Patient/exam ID inconsistency')
    rows=[]
    for r in selected:
        cid=r['exam_id']; folder=a.root/'volumes'/cid
        ip=folder/(cid+'-t1c.nii.gz'); mp=folder/(cid+'-seg.nii.gz')
        b,z,area,lo,hi,shape=extract_slice(ip,mp)
        rows.append(dict(image={'bytes':b},patient_id=r['patient_id'],case_id=cid,slice_index=z,slice_selection='max_axial_tumor_core_area',core_area_pixels=area,intensity_p01=lo,intensity_p99=hi,volume_shape=str(shape),t1c_sha256=sha(ip.read_bytes()),mask_sha256=sha(mp.read_bytes())))
        if len(rows)%20==0 or len(rows)==136: print(f'Volumes extracted: {len(rows)}/136',flush=True)
    # Verify each original file against the earlier audit before comparing.
    originals=[]; byte_index=collections.defaultdict(list); pixel_index=collections.defaultdict(list)
    for i,r in enumerate(src):
        s,p,g,_,_=features((a.source/r['source_relative_path']).read_bytes())
        if s!=r['sha256'].lower() or p!=r['decoded_rgb_sha256'].lower(): raise ValueError(f'Original hash mismatch: {paths[i]}')
        originals.append((g,phash(g))); byte_index[s].append(i); pixel_index[p].append(i)
        if (i+1)%1000==0: print(f'Original images verified: {i+1}/7200',flush=True)
    print('Original images verified: 7200/7200',flush=True)
    a.output.mkdir(parents=True,exist_ok=False); (a.output/'images').mkdir()
    meta=[]; pairs=[]; external=[]; counts=collections.Counter(); ids=collections.Counter(); cases=collections.Counter(); selections=collections.Counter(); dims=collections.Counter()
    suffix={'PNG':'.png','JPEG':'.jpg','BMP':'.bmp','WEBP':'.webp','TIFF':'.tiff'}
    fields=['external_image','reference_image','comparison','phash_hamming','ssim','exact_file','exact_pixels','flagged']
    for k,r in enumerate(rows,1):
        pid=str(r['patient_id'] or '').strip(); cid=str(r['case_id'] or '').strip()
        if pid: ids[pid]+=1
        if cid: cases[cid]+=1
        selections[str(r['slice_selection'])]+=1
        b=(r['image'] or {}).get('bytes')
        if not b: raise ValueError(f'Row {k}: no embedded original image bytes')
        s,p,g,fmt,shape=features(b); dims[str(shape)]+=1
        if fmt not in suffix: raise ValueError(f'Unsupported image format {fmt}')
        name=f'meningioma_{k:03d}'+suffix[fmt]; (a.output/'images'/name).write_bytes(b)
        h=phash(g); flip=np.ascontiguousarray(g[:,::-1]); hf=phash(flip)
        exact_b=set(byte_index[s]); exact_p=set(pixel_index[p]); flagged=False; high=False
        for i,(og,oh) in enumerate(originals):
            d=(h^oh).bit_count(); df=(hf^oh).bit_count()
            for typ,dist,img in [('original',d,g),('horizontal_flip',df,flip)]:
                eb=typ=='original' and i in exact_b; ep=typ=='original' and i in exact_p
                if dist>6 and not (eb or ep): continue
                v=similarity(img,og); flag=eb or ep or dist<=3 or (dist<=6 and v>=.95)
                flagged|=flag; high|=v>=.98
                pairs.append(dict(zip(fields,[name,paths[i],typ,dist,round(v,6),int(eb),int(ep),int(flag)])))
        counts['exact_file_overlap_images']+=bool(exact_b); counts['exact_pixel_overlap_images']+=bool(exact_p); counts['ssim_ge_098_candidate_images']+=high; counts['flagged_overlap_images']+=flagged
        external.append((name,s,p,g,h,hf))
        meta.append(dict(image=name,patient_id=pid,case_id=cid,slice_index=r['slice_index'],slice_selection=r['slice_selection'],height=shape[0],width=shape[1],sha256=s,core_area_pixels=r['core_area_pixels'],intensity_p01=r['intensity_p01'],intensity_p99=r['intensity_p99'],volume_shape=r['volume_shape'],t1c_sha256=r['t1c_sha256'],mask_sha256=r['mask_sha256'],flagged_against_original=flagged))
        if k%20==0 or k==len(rows): print(f'External images audited: {k}/{len(rows)}',flush=True)
    internal=[]
    for i,(n,s,p,g,h,hf) in enumerate(external):
        for n2,s2,p2,g2,h2,_ in external[:i]:
            for typ,dist,img in [('original',(h^h2).bit_count(),g),('horizontal_flip',(hf^h2).bit_count(),np.ascontiguousarray(g[:,::-1]))]:
                eb=typ=='original' and s==s2; ep=typ=='original' and p==p2
                if dist>6 and not (eb or ep): continue
                v=similarity(img,g2); flag=eb or ep or dist<=3 or (dist<=6 and v>=.95)
                if flag: internal.append(dict(zip(fields,[n,n2,typ,dist,round(v,6),int(eb),int(ep),1])))
    write_csv(a.output/'image_manifest.csv',list(meta[0]),meta)
    write_csv(a.output/'overlap_candidates.csv',fields,pairs)
    write_csv(a.output/'within_cohort_flags.csv',fields,internal)
    report=dict(image_field='T1c',selection_manifest_sha256=sha(selection.read_bytes()),slice_protocol='RAS axial; labels 1 and 3; maximum area, lowest index on ties; nonzero slice intensity percentiles 1 and 99; zero background; PNG, no mask overlay',scope='screening of derived 2D images only; not proof of patient independence or absence of transformed duplicates',model_inference_performed=False,original_images_verified=len(originals),external_images_extracted=len(meta),unique_nonempty_patient_ids=len(ids),missing_patient_ids=sum(not r['patient_id'] for r in meta),repeated_patient_id_groups=sum(v>1 for v in ids.values()),unique_nonempty_case_ids=len(cases),missing_case_ids=sum(not r['case_id'] for r in meta),slice_selection_counts=dict(selections),image_dimensions=dict(dims),candidate_comparisons=len(pairs),within_cohort_flagged_comparisons=len(internal),**dict(counts))
    (a.output/'audit_report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2),flush=True)
    print('Audit reports saved to:',a.output.resolve(),flush=True)

if __name__=='__main__': main()
