import json,hashlib
from pathlib import Path
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
out=Path("/kaggle/working");folder=out/"images";folder.mkdir(exist_ok=True)
p=next(Path("/kaggle/input").rglob("fresh_questions.jsonl"));rows=[json.loads(s) for s in p.read_text(encoding="utf8").splitlines()]
lookup={x["image_name"]:x for x in rows}
seen={}
for n in (0,1):
    f=hf_hub_download(repo_id="pltops/chitroJera",repo_type="dataset",filename=f"data/test-{n:05d}-of-00002.parquet",revision="9d71a4df3507ec08fba2c9e3c3a6c804426a4176")
    for batch in pq.ParquetFile(f).iter_batches(batch_size=16,columns=["image_name","image"]):
        for obj in batch.to_pylist():
            name=obj["image_name"]
            if name not in lookup or name in seen:continue
            key=lookup[name]["id"];data=obj["image"]["bytes"];(folder/key).write_bytes(data);seen[name]=hashlib.sha256(data).hexdigest()
assert len(seen)==len(rows)==1201
(out/"pixel_hashes.json").write_text(json.dumps(seen));print(len(seen))
