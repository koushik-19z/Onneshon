from pathlib import Path
import time,torch,numpy as np,pandas as pd,json,re,unicodedata
from torch.nn.functional import normalize
start=time.monotonic()
root=Path('/kaggle/input');out=Path('/kaggle/working')
def one(k):return next(root.rglob(k))
def canon(s):return ' '.join(re.findall(r'[\u0980-\u09ffA-Za-z0-9]+',unicodedata.normalize('NFC',s).lower()))
torch.set_num_threads(3)
dev='cuda'
if dev=='cuda':assert torch.cuda.is_available()
r=pd.read_csv(next(p for p in root.rglob('review.csv') if 'onneshon-balanced-cpu-fusion' in p.parts))
ids=r.id.tolist()
train={x['id']:x for x in map(json.loads,one('train.jsonl').open(encoding='utf8'))}
pool=sorted(set(train)-set(ids))
assert len(pool)==2376 and len(ids)==600
# Evaluate a fixed vocabulary from all five options, never correctness labels.
keys={}
for i,k in enumerate(pool):
    for j,word in enumerate(train[k]['options_bn']):
        t=canon(word)
        if 2<len(t)<=72 and len(t.split())<=7 and not any(c.isdigit() for c in t):keys.setdefault(t,i*5+j)
names=list(keys)
sel=np.array(list(keys.values()))
image=[];query=[];direct=[]
def tensor(x):return normalize(torch.as_tensor(x,device=dev,dtype=torch.float32),dim=-1)
def scale(s):return (s-s.mean(1,keepdim=True))/s.std(1,keepdim=True).clamp_min(.00001)
for tower in ['so400m','giant-opt']:
    with np.load(one(f'emb_siglip2-{tower}-patch16-384.npz')) as z:
        perm=pd.Index(z['ids'].astype(str)).get_indexer(ids+pool)
        assert min(perm)>=0
        ix=perm[:len(ids)]
        im=tensor(z['img'][ix])
        for lang in ['','_en']:
            if time.monotonic()-start>240:raise TimeoutError('pilot budget')
            arr=z['txt'+lang]
            text=tensor(arr[perm[len(ids):]].reshape(-1,arr.shape[-1])[sel])
            q=tensor(z['q'+lang][ix])
            # Penalize generic names with unusually high similarity across images.
            raw=im@text.T
            adjusted=raw-.72*raw.mean(0,keepdim=True)
            image.append(scale(adjusted))
            query.append(scale(q@text.T))
            direct.append(scale((tensor(arr[ix])*im[:,None]).sum(2)))
S=torch.stack(image);Q=torch.stack(query)
A=S.mean(0)-.15*S.std(0)
B=A+.24*Q.mean(0).clamp(-2,4)
rank=B.topk(16).indices
orig=S[0].argmax(1)
score=torch.stack(direct).mean(0)
viz=S.topk(30).indices
support=(viz[:,:,None,:]==rank[None,:,:,None]).any(3).sum(0)
result=[]
for i,k in enumerate(ids):
    result.append(dict(id=k,raw=names[int(orig[i])],entities=[names[j] for j in rank[i].tolist()],visual=A[i,rank[i]].tolist(),joint=B[i,rank[i]].tolist(),votes=support[i].tolist(),direct=score[i].tolist()))
(out/'entities.json').write_text(json.dumps(result,ensure_ascii=False),encoding='utf8')
report=dict(device=torch.cuda.get_device_name() if dev=='cuda' else dev,seconds=time.monotonic()-start,names=len(names),rows=len(ids))
(out/'timing.json').write_text(json.dumps(report));print(report)
