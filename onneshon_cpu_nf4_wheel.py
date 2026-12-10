from pathlib import Path
import requests,hashlib
v="0.49.2"
data=requests.get("https://pypi.org/pypi/bitsandbytes/"+v+"/json",timeout=30);data.raise_for_status()
w=next(x for x in data.json()["urls"] if "manylinux" in x["filename"] and "x86_64" in x["filename"])
p=Path("/kaggle/working")/w["filename"];h=hashlib.sha256()
with requests.get(w["url"],stream=True,timeout=120) as r,p.open("wb") as f:
    r.raise_for_status()
    for b in r.iter_content(2**20):f.write(b);h.update(b)
assert h.hexdigest()==w["digests"]["sha256"]
print(v,h.hexdigest())
