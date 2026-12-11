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
avg=np.mean([softmax(np.array([m[i]["logits"] for i in ids]),axis=1) for m in ms],axis=0)
risk=np.diff(np.sort(avg,axis=1)[:,-2:],axis=1).ravel()
todo=[ids[j] for j in np.argsort(risk,kind="stable")[:150]]
assert hashlib.sha256("\n".join(todo).encode()).hexdigest()=="8688cd01e58988ec2c3e64799eba531ef756454a112b5a2bd11b1984db507d74"
source=one("train.jsonl");rows=read(source);boxes=pd.read_csv(one("crop_passage_predictions.csv"),usecols=["id","box"]).set_index("id").box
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
def predict(r,ims,k):
    opts=r["options_bn"][k:]+r["options_bn"][:k]
    prompt="প্রথমটি সম্পূর্ণ ছবি, দ্বিতীয়টি একই ছবির প্রশ্ন-সংশ্লিষ্ট অংশ। প্রশ্নের বিষয় শনাক্ত করুন। দৃশ্যমান লেখা ও চিহ্ন মিলিয়ে সঠিক উত্তর বাছুন। শুধু ইংরেজি অক্ষর লিখুন।\n"+r["question_bn"]+"\n"+"\n".join(f"{c}. {v}" for c,v in zip(letters,opts))
    messages=[{"role":"user","content":[{"type":"image"},{"type":"image"},{"type":"text","text":prompt}]}]
    text=proc.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,enable_thinking=False)
    inp=proc(text=[text],images=ims,return_tensors="pt").to(dev)
    for key,v in inp.items():
        if v.is_floating_point():inp[key]=v.half()
    with torch.inference_mode(),torch.autocast("cuda",dtype=torch.float16):
        logits=model(**inp,use_cache=False,logits_to_keep=1).logits[0,-1,[x[0] for x in indices]].float()
        probs=logits.softmax(0).cpu().numpy()
    assert np.isfinite(probs).all()
    return np.roll(probs,k)
done=0;oom=0
with (out/"reviews.jsonl").open("w",encoding="utf8") as f:
    for i in todo:
        if time.monotonic()-start>=1720:break
        tick=time.monotonic();r=rows[i]
        with Image.open(source.parent/r["image"]) as img:im=ImageOps.exif_transpose(img).convert("RGB")
        box=ast.literal_eval(boxes[i]);ims=[resize(im,672),resize(im.crop(box),768)]
        try:
            a=predict(r,ims,0);b=predict(r,ims,2) if a.max()>=.8 and time.monotonic()-start<1740 else None
            ok=b is not None and a.argmax()==b.argmax() and b.max()>=.8
            row=dict(id=i,first=int(a.argmax()),second=int(b.argmax()) if b is not None else None,confidence=float(a.max()),second_confidence=float(b.max()) if b is not None else None,review=int(a.argmax()) if ok else -1)
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache();oom+=1;row=dict(id=i,review=-1,error="OOM")
        row["seconds"]=time.monotonic()-tick;f.write(json.dumps(row)+"\n");f.flush();done+=1
        if done%10==0:print("Completed",done,round(time.monotonic()-start),flush=True)
        if oom>=3:break
stats=dict(completed=done,total=150,model="Qwen 27B NF4",devices=[torch.cuda.get_device_name(j) for j in range(2)],setup_s=loaded-start,review_s=time.monotonic()-loaded,total_s=time.monotonic()-start,oom=oom)
(out/"timing.json").write_text(json.dumps(stats));print(stats,flush=True)
