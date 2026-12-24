import pathlib, hashlib,json,csv, collections, numpy as np, cv2, itertools
from PIL import Image
from scipy.fft import dctn
from sklearn.model_selection import StratifiedGroupKFold
import argparse
parser=argparse.ArgumentParser();parser.add_argument('--source',type=pathlib.Path,required=True);parser.add_argument('--previous-audit',type=pathlib.Path,required=True);parser.add_argument('--output',type=pathlib.Path,required=True);args=parser.parse_args()
root=args.source;out=args.output;out.mkdir(parents=True,exist_ok=False);cv2.setNumThreads(1)
manifest=json.loads((root/'split_manifest.json').read_text()); paths=[]; proxy=[]
for s in ('train','val','test'):
 for r in manifest[s]:paths.append(f'{s}/{r["class_name"]}/{r["filename"]}');proxy.append(r['group_id'])
assert len(paths)==len(set(paths))==7200
actual={str(p.relative_to(root)).replace('\\','/') for p in root.rglob('*') if p.suffix.lower() in ('.jpg','.jpeg','.png','.bmp','.webp')};assert actual==set(paths)
idx={p:i for i,p in enumerate(paths)}; labels=[p.split('/')[1] for p in paths]; splits=[p.split('/')[0] for p in paths]
sha=[];pix=[];ph=[];gray=[]
for p in paths:
 f=root/p;sha.append(hashlib.sha256(f.read_bytes()).hexdigest())
 with Image.open(f) as im:
  a=np.asarray(im.convert('RGB'));pix.append(hashlib.sha256(str(a.shape).encode()+a.tobytes()).hexdigest());g=np.asarray(im.convert('L').resize((128,128),Image.Resampling.BILINEAR),dtype=np.float32)/255
 gray.append(g);d=dctn(cv2.resize(g,(32,32),interpolation=cv2.INTER_AREA),norm='ortho')[:8,:8].ravel();bits=d>np.median(d[1:]);ph.append(int.from_bytes(np.packbits(bits).tobytes(),'big'))
print('decoded',len(paths),flush=True)
# exact groups
parents=list(range(len(paths)))
def find(i):
 while parents[i]!=i:parents[i]=parents[parents[i]];i=parents[i]
 return i
def union(i,j):
 a,b=find(i),find(j)
 if a!=b:parents[max(a,b)]=min(a,b)
def groups_for(values):
 d=collections.defaultdict(list)
 for i,v in enumerate(values):d[v].append(i)
 return list(d.values())
def summarize(gs):
 dup=[g for g in gs if len(g)>1];cross=[g for g in dup if len({splits[i] for i in g})>1];return dict(groups=len(dup),redundant_images=sum(len(g)-1 for g in dup),cross_split_groups=len(cross),cross_split_images=sum(map(len,cross)),cross_label_groups=sum(len({labels[i] for i in g})>1 for g in dup))
bytegroups=groups_for(sha);pixelgroups=groups_for(pix)
for g in pixelgroups:
 for j in g[1:]:union(g[0],j)
for g in bytegroups:
 for j in g[1:]:union(g[0],j)
# re-evaluate all original flags with actual SSIM; use all flags conservatively for grouping
# Gaussian SSIM same 11x11 kernel, sigma 1.5, crop valid region
G=np.array(gray);mu=np.array([cv2.GaussianBlur(g,(11,11),1.5) for g in G]);var=np.array([cv2.GaussianBlur(g*g,(11,11),1.5) for g in G])-mu*mu
def ssim(i,j):
 a,b=mu[i],mu[j];cov=cv2.GaussianBlur(G[i]*G[j],(11,11),1.5)-a*b
 v=((2*a*b+.01**2)*(2*cov+.03**2))/((a*a+b*b+.01**2)*(var[i]+var[j]+.03**2));return float(v[5:-5,5:-5].mean())
audit=json.load(args.previous_audit.open(encoding='utf-8')); old={};
for k in ('cross_split_violations_examples','cross_split_review_examples'):
 for r in audit[k]:
  a='/'.join(r['path_a'].replace('\\','/').split('/')[-3:]);b='/'.join(r['path_b'].replace('\\','/').split('/')[-3:]);i,j=sorted((idx[a],idx[b]));old[i,j]=r
print('exact',summarize(bytegroups),summarize(pixelgroups),'old',len(old),flush=True)
rows=[]; old_counts=collections.Counter(); all_counts=collections.Counter(); pairs=set(old)
for i,h in enumerate(ph):
 for j in range(i+1,len(ph)):
  if (h^ph[j]).bit_count()<=6:pairs.add((i,j))
print('candidate pairs',len(pairs),flush=True)
for i,j in sorted(pairs):
 hd=(ph[i]^ph[j]).bit_count(); score=ssim(i,j); orig=(i,j) in old; keep=orig or hd<=3 or (hd<=6 and score>=.95)
 if orig:
  old_counts['pairs']+=1;old_counts['pixel_identical']+=pix[i]==pix[j];old_counts['byte_identical']+=sha[i]==sha[j];old_counts['measured_ssim_ge_098']+=score>=.98;old_counts['measured_ssim_ge_095']+=score>=.95;old_counts['measured_ssim_lt_095']+=score<.95
 if keep:union(i,j);all_counts['grouped_pairs']+=1;all_counts['cross_old_split']+=splits[i]!=splits[j]
 if keep or orig:rows.append([paths[i],paths[j],hd,round(score,6),int(orig),int(sha[i]==sha[j]),int(pix[i]==pix[j]),int(keep)])
print('old verified',old_counts,'new',all_counts,flush=True)
# conservative quarantine connected components with conflicting labels; dedup only exact pixel equality; keep all other images together
components=groups_for([find(i) for i in range(len(paths))]);mixed=[g for g in components if len({labels[i] for i in g})>1];q={i for g in mixed for i in g};rep={}
for g in pixelgroups:
 for i in g:rep[i]=min(g)
keep=[i for i in range(len(paths)) if i not in q and rep[i]==i];groups=np.array([find(i) for i in keep]);ys=np.array([labels[i] for i in keep]);print('components',len(components),'mixed',len(mixed),'quarantine',len(q),'keep',len(keep),'largest',max(map(len,components)),flush=True)
# fixed 5-fold candidate choose closest to 20% by class counts only; no predictions used
best=None
for fold,(tr,va) in enumerate(StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=42).split(np.zeros(len(keep)),ys,groups)):
 score=sum(abs(sum(ys[va]==c)/sum(ys==c)-.2) for c in sorted(set(ys)))
 if best is None or score<best[0]:best=(score,fold,tr,va)
_,fold,tr,va=best;dest={keep[k]:'train' for k in tr};dest.update({keep[k]:'val' for k in va});assert not ({find(i) for i in dest if dest[i]=='train'} & {find(i) for i in dest if dest[i]=='val'})
counts={s:dict(collections.Counter(labels[i] for i in dest if dest[i]==s)) for s in ('train','val')}
with (out/'development_manifest.csv').open('w',newline='') as f:
 w=csv.writer(f);w.writerow(['source_relative_path','class_name','sha256','decoded_rgb_sha256','similarity_component','original_proxy_group','disposition','development_split','destination_filename'])
 for i,p in enumerate(paths):w.writerow([p,labels[i],sha[i],pix[i],f'c{find(i):05d}',proxy[i], 'quarantine_conflicting_similarity_component' if i in q else ('redundant_exact_pixels' if i not in dest else 'retain'),dest.get(i,''),f'{i:05d}_{pathlib.Path(p).name}' if i in dest else ''])
with (out/'similarity_pairs.csv').open('w',newline='') as f:
 w=csv.writer(f);w.writerow(['source_a','source_b','phash_hamming','measured_ssim','previous_flag','identical_bytes','identical_decoded_rgb','grouped']);w.writerows(rows)
report=dict(images=len(paths),original_counts=dict(collections.Counter(splits)),manifest_matches=True,byte_duplicates=summarize(bytegroups),decoded_rgb_duplicates=summarize(pixelgroups),old_flags_recheck=dict(old_counts),similarity_candidates=len(pairs),grouped_pairs=dict(all_counts),components=len(components),largest_component=max(map(len,components)),mixed_label_components=len(mixed),quarantined_images=len(q),redundant_exact_pixel_images_excluding_quarantine=len(paths)-len(q)-len(keep),retained=len(keep),development_counts=counts,development_fold=fold,development_seed=42,development_cross_component_overlap=0,independent_test_available=False,patient_ids_verified=False)
(out/'audit_summary.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2),flush=True)
