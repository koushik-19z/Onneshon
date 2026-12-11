from pathlib import Path
import os,json,hashlib,sys,subprocess,time,resource,random,math,shutil
os.environ.update(CUDA_VISIBLE_DEVICES="",HF_HUB_OFFLINE="1",TOKENIZERS_PARALLELISM="false",HF_ENABLE_PARALLEL_LOADING="false",HF_DEACTIVATE_ASYNC_LOAD="1")
root=Path("/kaggle/input");out=Path("/kaggle/working")
w=next(root.rglob("bitsandbytes-*.whl"))
subprocess.run([sys.executable,"-m","pip","install","--no-index","--no-deps","--force-reinstall",str(w)],check=True)
import numpy as np,torch,bitsandbytes as bnb
from transformers import AutoModelForImageTextToText,AutoProcessor,BitsAndBytesConfig
from PIL import Image,ImageOps
torch.set_num_threads(min(4,len(os.sched_getaffinity(0))))
def record(**data):
    with (out/"cpu_progress.jsonl").open("a") as f:f.write(json.dumps(dict(**data,rss_peak_gib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20))+"\n")
    print(data,flush=True)
record(stage="preflight",bnb=bnb.__version__,torch=torch.__version__,threads=torch.get_num_threads())
# Require a real packed NF4 forward pass with nested quantization before loading.
test=bnb.nn.Linear4bit(128,64,compute_dtype=torch.float16,quant_type="nf4",compress_statistics=True).to(dtype=torch.float16).to("cpu")
with torch.inference_mode():assert torch.isfinite(test(torch.ones(1,128,dtype=torch.float16))).all()
record(stage="smoke",storage=str(test.weight.dtype))
checkpoint=next(p.parent for p in root.rglob('config.json') if p.parent.name=='qwen27-nf4')
proc=AutoProcessor.from_pretrained(checkpoint,local_files_only=True)
model=AutoModelForImageTextToText.from_pretrained(checkpoint,local_files_only=True,device_map={'':'cpu'},dtype=torch.float16,low_cpu_mem_usage=True).eval()
packed=sum(isinstance(layer,bnb.nn.Linear4bit) and layer.weight.dtype==torch.uint8 for layer in model.modules())
assert packed and all(p.device.type=="cpu" for p in model.parameters())
record(stage="loaded",packed_layers=packed,footprint_gib=model.get_memory_footprint()/2**30)
letters="ABCDE";indices=[proc.tokenizer.encode(c,add_special_tokens=False) for c in letters]
assert all(len(x)==1 for x in indices)
import gc,ctypes
gc.collect()
ctypes.CDLL(None).malloc_trim(0)
dev='cpu'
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
    with torch.inference_mode():
        logits=model(**inp,use_cache=False,logits_to_keep=1).logits[0,-1,[x[0] for x in indices]].float()
        probs=logits.softmax(0).cpu().numpy()
    assert np.isfinite(probs).all()
    return np.roll(probs,k)

rows=list(map(json.loads,next(root.rglob('fresh_questions.jsonl')).open(encoding='utf8')))
boxes={r['id']:r['box'] for r in map(json.loads,next(root.rglob('fresh_boxes.jsonl')).open())}
manifest=next(root.rglob('pixel_hashes.json'));imgs=manifest.parent/'images';hashes=json.loads(manifest.read_text())
assert len(rows)==len(boxes)==1201 and set(boxes)=={r['id'] for r in rows}
previous={}
for p in root.rglob('fresh_reviews.jsonl'):
    for r in map(json.loads,p.open()):
        assert r['id'] in boxes and (r['id'] not in previous or previous[r['id']]==r)
        previous[r['id']]=r
start_rows=time.monotonic()
with (out/'fresh_reviews.jsonl').open('w',buffering=1) as f:
    for r in rows:
        if time.monotonic()-start_rows>=10.5*3600:break
        i=r['id']
        if i in previous:
            f.write(json.dumps(previous[i])+'\n');continue
        tick=time.monotonic();p=imgs/i
        assert hashlib.sha256(p.read_bytes()).hexdigest()==hashes[r['image_name']]
        with Image.open(p) as fp:im=ImageOps.exif_transpose(fp).convert('RGB')
        ims=[resize(im,672),resize(im.crop(tuple(boxes[i])),768)]
        a=predict(r,ims,0);b=predict(r,ims,2) if a.max()>=.8 else None
        result=dict(id=i,first=int(a.argmax()),confidence=float(a.max()),second=int(b.argmax()) if b is not None else None,second_confidence=float(b.max()) if b is not None else None,seconds=time.monotonic()-tick)
        f.write(json.dumps(result)+'\n')
        if (len(previous)+1)%10==0 or not previous:record(stage='review',completed=len(previous)+1,seconds=result['seconds'])
        previous[i]=result
print('Completed',len(previous),flush=True)
