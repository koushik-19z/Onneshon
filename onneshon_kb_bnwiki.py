# Onneshon - offline knowledge base builder (Kaggle Notebook, CPU, internet ON). Run once.
# Builds glossary.jsonl: one short lead description per Bangla-Wikipedia article title (and per redirect alias).
# The GPU notebooks attach this output and look answer options up by exact normalised title (offline RAG).
# Source: Bangla Wikipedia database dump, https://dumps.wikimedia.org/bnwiki/ (text licensed CC BY-SA 4.0).
# The glossary is generic: it is built from the whole encyclopedia, never from competition images or sources.
import bz2, collections, json, os, re, subprocess, sys, time, unicodedata, urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

OUT = Path("/kaggle/working") if Path("/kaggle/working").is_dir() else Path(os.environ.get("ONN_OUT", "."))
URL = "https://dumps.wikimedia.org/bnwiki/latest/bnwiki-latest-pages-articles.xml.bz2"
LEAD_CHARS = 320
T0 = time.monotonic()


def norm(s):
    """Lookup key. MUST stay identical to norm() in the GPU notebooks."""
    s = unicodedata.normalize("NFC", s).replace("‌", "").replace("‍", "")
    s = re.sub(r"\(.*?\)", "", s)
    return re.sub(r"\s+", " ", s).strip().lower()


FILE_NS = r"(?:File|Image|Category|চিত্র|ফাইল|বিষয়শ্রেণী|বিষয়শ্রেণী|ছবি|Media)"


def strip_blocks(text, want=1400):
    """Drop {{templates}} and {|tables|} with a depth counter; return the first `want` chars of top-level text."""
    out, depth, i, n, got = [], 0, 0, len(text), 0
    while i < n and got < want:
        two = text[i:i + 2]
        if two in ("{{", "{|"):
            depth += 1; i += 2
        elif two in ("}}", "|}"):
            depth = max(0, depth - 1); i += 2
        else:
            if depth == 0:
                out.append(text[i]); got += 1
            i += 1
    return "".join(out)


def lead(wikitext):
    t = re.sub(r"<!--.*?-->", "", wikitext[:60000], flags=re.S)
    t = strip_blocks(t)
    t = re.sub(r"<ref[^>]*/>", "", t)
    t = re.sub(r"<ref.*?</ref>", "", t, flags=re.S)
    t = re.sub(r"<[^>]+>", "", t)
    for _ in range(3):                                                       # file links may nest ordinary links
        t = re.sub(r"\[\[\s*" + FILE_NS + r"\s*:[^\[\]]*(?:\[\[[^\[\]]*\]\][^\[\]]*)*\]\]", "", t, flags=re.I)
    t = re.sub(r"\[\[(?:[^\[\]|]*\|)*([^\[\]|]*)\]\]", r"\1", t)             # [[target|label]] -> label
    t = re.sub(r"\[https?://\S+\s+([^\]]*)\]", r"\1", t)
    t = re.sub(r"\[https?://\S+\]", "", t)
    t = t.replace("'''", "").replace("''", "")
    paras = [re.sub(r"\s+", " ", p).strip() for p in t.split("\n")]
    paras = [p for p in paras if len(p) >= 40 and not p.startswith(("=", "*", "#", "|", "!", ":", ";", "__"))]
    if not paras:
        return ""
    s = paras[0]
    if len(s) < 120 and len(paras) > 1:
        s += " " + paras[1]
    if len(s) > LEAD_CHARS:
        cut = s.rfind("।", 0, LEAD_CHARS)                                     # prefer a sentence boundary
        s = s[: cut + 1] if cut >= 80 else s[:LEAD_CHARS]
    return s


def build(stream):
    arts, redirects, n = {}, {}, 0
    title = ns = text = redirect = None
    for ev, el in ET.iterparse(stream, events=("end",)):
        tag = el.tag.rsplit("}", 1)[-1]
        if tag == "title":
            title = el.text
        elif tag == "ns":
            ns = el.text
        elif tag == "redirect":
            redirect = el.get("title")
        elif tag == "text":
            text = el.text
        elif tag == "page":
            if ns == "0" and title:
                n += 1
                if redirect:
                    redirects[title] = redirect
                elif text:
                    s = lead(text)
                    if s:
                        arts[title] = s
                if n % 50000 == 0:
                    print(f"  {n} pages, {len(arts)} articles, {len(redirects)} redirects, "
                          f"{time.monotonic() - T0:.0f}s", flush=True)
            title = ns = text = redirect = None
            el.clear()
    return arts, redirects


def glossary_from(arts, redirects):
    g = {}
    for title, s in arts.items():                # a plain title beats "title (disambiguator)" on key collisions
        k = norm(title)
        if len(k) < 2:
            continue
        plain = "(" not in title
        if k not in g or (plain and not g[k][2]):
            g[k] = (title, s, plain)
    n_red = 0
    for src, dst in redirects.items():
        k = norm(src)
        if len(k) >= 2 and k not in g and dst in arts:
            g[k] = (dst, arts[dst], False); n_red += 1
    return g, n_red


if __name__ == "__main__":
    dump = Path("/tmp/bnwiki.xml.bz2")
    subprocess.run(["wget", "-q", "-O", str(dump), URL], check=True)
    print("dump %.0f MB, %.0fs" % (dump.stat().st_size / 1e6, time.monotonic() - T0), flush=True)
    with bz2.open(dump, "rb") as fh:
        arts, redirects = build(fh)
    g, n_red = glossary_from(arts, redirects)
    print(f"articles {len(arts)} | redirects {len(redirects)} | glossary keys {len(g)} ({n_red} via redirect)")
    with open(OUT / "glossary.jsonl", "w", encoding="utf-8") as fh:
        for k, (title, s, _) in g.items():
            fh.write(json.dumps({"key": k, "title": title, "text": s}, ensure_ascii=False) + "\n")
    for k in list(g)[:3] + [k for k in ("জাতীয় স্মৃতিসৌধ", "ঝাঁকি জাল", "পহেলা বৈশাখ", "শহীদ মিনার") if norm(k) in g]:
        print("  sample:", k, "=>", g[norm(k)][1][:200])

    # Coverage on the competition option strings (text only; no labels of the test set exist or are used).
    roots = [p.parent for p in Path("/kaggle/input").rglob("sample_submission.csv") if (p.parent / "test.jsonl").is_file()]
    stats = {}
    if roots:
        load = lambda p: [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
        for name in ("train", "test"):
            rows = load(roots[0] / f"{name}.jsonl")
            hits = [sum(norm(o) in g and len(norm(o)) >= 4 for o in r["options_bn"]) for r in rows]
            uniq = {norm(o) for r in rows for o in r["options_bn"]}
            c = collections.Counter(hits)
            stats[name] = {"rows": len(rows), "unique_options": len(uniq), "unique_options_found": sum(u in g for u in uniq),
                           "rows_ge1": sum(h >= 1 for h in hits), "rows_ge3": sum(h >= 3 for h in hits),
                           "rows_all5": c[5]}
            print(name, stats[name])
    json.dump({"source": URL, "license": "CC BY-SA 4.0 (Wikipedia text)", "articles": len(arts),
               "redirects": len(redirects), "keys": len(g), "coverage": stats},
              open(OUT / "KB_INFO.json", "w"), indent=1)
    print("total %.0fs" % (time.monotonic() - T0))
