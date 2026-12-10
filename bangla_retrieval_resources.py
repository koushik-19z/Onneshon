import json,requests,hashlib,sys
from pathlib import Path
out=Path("/kaggle/working")
m="https://huggingface.co/onnx-community/embeddinggemma-300m-ONNX/resolve/5090578d9565bb06545b4552f76e6bc2c93e4a66/"
u="https://raw.githubusercontent.com/sagorbrur/tydiqa-language-specific/55c6649475e0765f717a6d32a173c6664096a8ce/language_data/bengali/bengali_tydiqa_train.json"
urls={f.split("/")[-1]:m+f for f in ["onnx/model_q4.onnx","onnx/model_q4.onnx_data","tokenizer.json","config.json","README.md"]}
urls["bengali_tydiqa_train.json"]=u
# Stage the Linux CPU runtime for competition notebooks without network.
tag=f"cp{sys.version_info.major}{sys.version_info.minor}"
wj=requests.get("https://pypi.org/pypi/onnxruntime/1.24.4/json").json()
wheel=next(w for w in wj["urls"] if f"-{tag}-{tag}-" in w["filename"] and "manylinux" in w["filename"] and "x86_64" in w["filename"])
urls[wheel["filename"]]=wheel["url"]
prov={}
for name,url in urls.items():
    with requests.get(url,stream=True,timeout=100) as r:
        r.raise_for_status()
        h=hashlib.sha256()
        with (out/name).open("wb") as f:
            for b in r.iter_content(1048576): f.write(b);h.update(b)
    prov[name]=dict(url=url,sha256=h.hexdigest())
    print(name,(out/name).stat().st_size,flush=True)
(out/"tydi_gemma_provenance.json").write_text(json.dumps(prov))
