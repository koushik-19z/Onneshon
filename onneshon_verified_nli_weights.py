from pathlib import Path
import hashlib,json,requests
from huggingface_hub import hf_hub_download
from safetensors import safe_open
import shutil
revision="8adb042d524ecd5c26d3e3ba0e3fbcf7e2d0864c"
repo="MoritzLaurer/mDeBERTa-v3-base-mnli-xnli"
out=Path("/kaggle/working/nli-official")
out.mkdir(exist_ok=True)
api=requests.get(f"https://huggingface.co/api/models/{repo}/revision/{revision}",params={"blobs":"true"},timeout=30)
api.raise_for_status()
info=api.json()
assert info["sha"]==revision
expected=next(x["lfs"]["sha256"] for x in info["siblings"] if x["rfilename"]=="model.safetensors")
for name in ["config.json","added_tokens.json","special_tokens_map.json","spm.model","tokenizer.json","tokenizer_config.json","model.safetensors","README.md"]:
    shutil.copyfile(hf_hub_download(repo,filename=name,revision=revision),out/name)
with (out/"model.safetensors").open("rb") as f: actual=hashlib.file_digest(f,"sha256").hexdigest()
assert expected==actual
with safe_open(str(out/"model.safetensors"),framework="pt") as f:
    assert all(k in f.keys() for k in ("classifier.weight","classifier.bias","pooler.dense.weight","pooler.dense.bias"))
(out/"provenance.json").write_text(json.dumps(dict(repo=repo,revision=revision,sha256=actual),indent=2))
print(actual)
