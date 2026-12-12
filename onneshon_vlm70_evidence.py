# %% [code]
import time
start=time.monotonic()
from pathlib import Path
import hashlib,json,ast,math
import numpy as np,pandas as pd
from scipy.special import softmax
# Install the attached Linux wheel before Transformers checks optional libraries.
import sys, subprocess
wheel_files=list(Path("/kaggle/input").rglob("bitsandbytes-0.49.2-*-manylinux*x86_64.whl"))
assert len(wheel_files)==1,wheel_files
subprocess.run([sys.executable,"-m","pip","install","--no-index","--no-deps","--force-reinstall",str(wheel_files[0])],check=True)
import bitsandbytes as bnb
assert bnb.__version__=="0.49.2"
import torch
from PIL import Image,ImageOps
from transformers import AutoProcessor,AutoModelForImageTextToText,BitsAndBytesConfig
root=Path("/kaggle/input");out=Path("/kaggle/working")
def one(name,scope=None):
    ls=[p for p in root.rglob(name) if scope is None or scope in p.parts]
    assert len(ls)==1,(name,scope,ls)
    return ls[0]
def read(p):return {r["id"]:r for r in map(json.loads,p.open(encoding="utf8"))}
ms=[read(one("val_logits.jsonl",k)) for k in ["zs27b_tta","c_base","c_kb"]]
ids=sorted(ms[0]);assert len(ids)==600 and all(set(m)==set(ids) for m in ms)
# Only the frozen route can modify predictions. Extra rows are scored for diagnostics only.
P=np.array([softmax(np.array([m[i]['logits'] for i in ids]),axis=1) for m in ms])
reference=pd.read_csv(one('review.csv','onneshon-balanced-cpu-fusion')).set_index('id').loc[ids]
ev=pd.read_csv(one('pilot600.csv','onneshon-typed101-facts')).fillna('').set_index('id').loc[ids]
basepred=reference.pred.to_numpy()
ix=np.arange(600)
best=P.argmax(2)
avg=P.mean(0)
risk=.5*(best!=basepred).mean(0)+.3*(1-avg[ix,basepred])+.2*(1-np.diff(np.sort(avg,axis=1)[:,-2:],axis=1).ravel())
risk+=.16*(ev.sentence!='').to_numpy()
route=[ids[j] for j in np.argsort(-risk,kind='stable')[:100]]
focus=['train_00105', 'train_00196', 'train_00201', 'train_00225', 'train_00238', 'train_00270', 'train_00336', 'train_00345', 'train_00370', 'train_00384', 'train_00402', 'train_00446', 'train_00475', 'train_00512', 'train_00600', 'train_00628', 'train_00629', 'train_00819', 'train_00824', 'train_00861', 'train_00870', 'train_00905', 'train_01108', 'train_01142', 'train_01157', 'train_01205', 'train_01269', 'train_01320', 'train_01384', 'train_01401', 'train_01405', 'train_01418', 'train_01463', 'train_01480', 'train_01535', 'train_01595', 'train_01623', 'train_01626', 'train_01723', 'train_01772', 'train_01800', 'train_01868', 'train_01900', 'train_01917', 'train_01920', 'train_01926', 'train_01967', 'train_01988', 'train_02040', 'train_02085', 'train_02166', 'train_02189', 'train_02221', 'train_02245', 'train_02250', 'train_02318', 'train_02339', 'train_02361', 'train_02443', 'train_02446', 'train_02488', 'train_02536', 'train_02549', 'train_02668', 'train_02696', 'train_02741', 'train_02812', 'train_02873', 'train_02975', 'train_02988']
todo=focus+[i for i in route if i not in focus]
(out/'route.json').write_text(json.dumps(route))
source=one('train.jsonl')
rows={k:{a:v for a,v in r.items() if a in ['question_bn','image','options_bn']} for k,r in read(source).items()}
letters="ABCDE"
assert torch.cuda.device_count()==2,torch.cuda.device_count()
for device in range(torch.cuda.device_count()):
    probe=bnb.nn.Linear4bit(128,64,compute_dtype=torch.float16,quant_type="nf4",compress_statistics=True).half().to(f"cuda:{device}")
    with torch.inference_mode():
        val=probe(torch.ones(2,128,dtype=torch.float16,device=f"cuda:{device}"))
        assert probe.weight.dtype==torch.uint8 and torch.isfinite(val).all().item()
    del probe,val
print("NF4 verified on both GPUs",bnb.__version__,torch.version.cuda,flush=True)
torch.set_num_threads(4)
base=next(p.parent for p in root.rglob("config.json") if "qwen3-8-27b-base" in str(p) and any(p.parent.glob("*.safetensors")))
overlay=next(p for p in root.rglob("Qwen3.8-27B-overlay") if p.is_dir())
merged=Path("/tmp/twoview_model");merged.mkdir(exist_ok=True)
for name,p in {p.name:p for folder in [base,overlay] for p in folder.iterdir() if p.is_file()}.items():
    if not (merged/name).exists():(merged/name).symlink_to(p)
proc=AutoProcessor.from_pretrained(merged,local_files_only=True)
qcfg=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type="nf4",bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=torch.float16)
model=AutoModelForImageTextToText.from_pretrained(merged,local_files_only=True,dtype=torch.float16,quantization_config=qcfg,device_map="auto",max_memory={0:"13GiB",1:"13GiB"},low_cpu_mem_usage=True).eval()
dev=model.get_input_embeddings().weight.device;indices=[proc.tokenizer.encode(c,add_special_tokens=False) for c in letters];assert all(len(x)==1 for x in indices)
loaded=time.monotonic();print("Ready",loaded-start,flush=True)
def resize(im,side):
    im=im.copy();im.thumbnail((side,side),Image.Resampling.LANCZOS)
    if min(im.size)<56:im=im.resize(tuple(max(56,round(v*56/min(im.size))) for v in im.size))
    return im

def predict(r,im,k,context):
    opts=r['options_bn'][k:]+r['options_bn'][:k]
    prompt=("বাংলাদেশের প্রেক্ষাপটে ছবিটি দেখুন। প্রশ্নটি যে বস্তু, ব্যক্তি বা স্থান নিয়ে তা আগে শনাক্ত করুন। "
            "রং, আকৃতি, লেখা, অবস্থান ও দৃশ্যমান বৈশিষ্ট্য মিলিয়ে কাছাকাছি বিকল্পের পার্থক্য বিবেচনা করুন। "
            "তথ্যভিত্তিক প্রশ্ন হলে সেই নির্দিষ্ট বিষয় ও সম্পর্ক যাচাই করুন। "
            "ইঙ্গিতটি অন্য বিষয়ের হলে উপেক্ষা করুন। উত্তর শুধু ইংরেজি অক্ষরে দিন।\n"
            +r['question_bn']+'\n'+context+'\n'+'\n'.join(f'{c}. {v}' for c,v in zip(letters,opts)))
    messages=[{'role':'user','content':[{'type':'image'},{'type':'text','text':prompt}]}]
    text=proc.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,enable_thinking=False)
    inp=proc(text=[text],images=[im],return_tensors='pt').to(dev)
    for key,v in inp.items():
        if v.is_floating_point():inp[key]=v.half()
    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.float16):
        logits=model(**inp,use_cache=False,logits_to_keep=1).logits[0,-1,[x[0] for x in indices]].float()
        probs=logits.softmax(0).cpu().numpy()
    assert np.isfinite(probs).all()
    return np.roll(probs,k)
def get_image(i,side):
    with Image.open(source.parent/rows[i]['image']) as img:return resize(ImageOps.exif_transpose(img).convert('RGB'),side)
reviews={};oom=0
with (out/'vlm.jsonl').open('w',encoding='utf8') as file:
    for phase in [1,2]:
        for i in todo:
            if time.monotonic()-start>1070 or oom>=2:break
            j=ids.index(i)
            if phase==2 and (i not in route or i not in reviews or reviews[i]['first']==int(basepred[j]) or reviews[i]['confidence']<.82):continue
            tick=time.monotonic()
            try:
                sentence=ev.at[i,'sentence']
                hint=('যাচাইযোগ্য ইঙ্গিত: '+ev.at[i,'entity']+' — '+sentence[:300]) if sentence and phase==1 else ''
                a=predict(rows[i],get_image(i,1008 if phase==1 else 840),3 if phase==1 else 1,hint)
                row=dict(id=i,phase=phase,probs=a.tolist(),seconds=time.monotonic()-tick,context=bool(hint))
                if phase==1:
                    reviews[i]=dict(first=int(a.argmax()),confidence=float(a.max()),accepted=False)
                else:
                    q=reviews[i];pick=q['first']
                    corroborated=bool((best[:,j]==pick).any() or ev.at[i,'decision']==pick)
                    q['accepted']=bool(int(a.argmax())==pick and a.max()>=.82 and corroborated)
                file.write(json.dumps(row)+'\n');file.flush()
                if len(reviews)%20==0:print(phase,len(reviews),round(time.monotonic()-start),flush=True)
            except torch.OutOfMemoryError:
                torch.cuda.empty_cache();oom+=1
        if time.monotonic()-start>1070:break
new=basepred.copy()
for i in route:
    if reviews.get(i,{}).get('accepted'):new[ids.index(i)]=reviews[i]['first']
# Validate only after all model decisions are fixed.
y=reference.gold.to_numpy()
assert (basepred==y).sum()==499
def metric(mask):
    a=basepred[mask]==y[mask];b=new[mask]==y[mask]
    return dict(n=len(a),before=int(a.sum()),after=int(b.sum()),fixes=int((~a&b).sum()),losses=int((a&~b).sum()))
stats=dict(setup=loaded-start,elapsed=time.monotonic()-start,oom=oom,devices=[torch.cuda.get_device_name(j) for j in range(2)],planned=len(todo),done=len(reviews),routed_done=len(set(route)&reviews.keys()),focus_done=len(set(focus)&reviews.keys()),all600=metric(ix>=0),audit28=metric(reference.audit28.to_numpy()),hard150=metric(reference.review150.to_numpy()))
print(stats,flush=True)
pd.DataFrame(dict(id=ids,baseline=basepred,candidate=new,gold=y,route=[i in route for i in ids],audit28=reference.audit28.to_numpy(),first=[reviews.get(i,{}).get('first',-1) for i in ids])).to_csv(out/'comparison.csv',index=False)
(out/'stats.json').write_text(json.dumps(stats,indent=2))
