"""Create a separate, hash-verified development dataset; never change source images."""
import argparse, csv, hashlib, json, shutil, pathlib, collections
p=argparse.ArgumentParser();p.add_argument('--source',type=pathlib.Path,required=True);p.add_argument('--manifest',type=pathlib.Path,default=pathlib.Path(__file__).with_name('development_manifest.csv'));p.add_argument('--output',type=pathlib.Path,required=True);a=p.parse_args()
src=a.source.resolve();out=a.output.resolve()
if out.exists():raise SystemExit(f'Output already exists: {out}. Choose a new output directory.')
if out.is_relative_to(src) or src.is_relative_to(out):raise SystemExit('Source and output must be separate directories.')
rows=list(csv.DictReader(a.manifest.open(newline='',encoding='utf-8')));assert len(rows)==7200
seen=set(); retained=[]; counts=collections.Counter();components={};hashes=set();pixel_hashes=set()
for r in rows:
 rel=pathlib.PurePosixPath(r['source_relative_path']);f=(src/pathlib.Path(*rel.parts)).resolve()
 if not f.is_relative_to(src) or not f.is_file() or f in seen:raise SystemExit(f'Invalid or missing source: {f}')
 seen.add(f)
 if hashlib.sha256(f.read_bytes()).hexdigest()!=r['sha256']:raise SystemExit(f'Hash mismatch: {f}. No changes made.')
 if r['disposition']!='retain':continue
 s,c,n=r['development_split'],r['class_name'],r['destination_filename']
 if s not in ('train','val') or c not in ('glioma','meningioma','notumor','pituitary') or pathlib.Path(n).name!=n:raise SystemExit('Invalid manifest destination')
 if r['similarity_component'] in components and components[r['similarity_component']]!=s:raise SystemExit('Component crosses split')
 components[r['similarity_component']]=s
 if r['sha256'] in hashes or r['decoded_rgb_sha256'] in pixel_hashes:raise SystemExit('Retained duplicate')
 hashes.add(r['sha256']);pixel_hashes.add(r['decoded_rgb_sha256']);retained.append((f,s,c,n,r['sha256']));counts[s,c]+=1
if len(retained)!=6869:raise SystemExit('Unexpected retained count')
actual={f.resolve() for f in src.rglob('*') if f.is_file() and f.suffix.lower() in ('.jpg','.jpeg','.png','.bmp','.webp')}
if actual!=seen:raise SystemExit('Source image list does not exactly match the audited dataset')
out.mkdir(parents=True,exist_ok=False)
try:
 for f,s,c,n,h in retained:
  dst=out/s/c/n;dst.parent.mkdir(parents=True,exist_ok=True)
  if dst.exists():raise RuntimeError(f'Duplicate destination: {dst}')
  shutil.copy2(f,dst)
  if hashlib.sha256(dst.read_bytes()).hexdigest()!=h:raise RuntimeError(f'Copy verification failed: {dst}')
 shutil.copy2(a.manifest,out/'development_manifest.csv')
 report={'source_images_verified':len(rows),'retained_images':len(retained),'counts':{s:{c:counts[s,c] for c in ('glioma','meningioma','notumor','pituitary')} for s in ('train','val')},'cross_component_overlap':0,'independent_test':False,'patient_independence_verified':False,'scope':'provisional image-similarity-grouped development data only'}
 (out/'development_creation_report.json').write_text(json.dumps(report,indent=2),encoding='utf-8');print(json.dumps(report,indent=2))
except Exception:
 print('Creation failed; original data unchanged. Output may be incomplete; do not use it.')
 raise
