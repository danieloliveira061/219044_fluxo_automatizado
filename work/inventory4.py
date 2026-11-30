"""Inventario: tabelas recentes com forma adequada, listando colunas para escolha manual do alvo."""
import io
import json
import urllib.parse
import urllib.request
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd

warnings.filterwarnings("ignore")
UA = {"User-Agent": "benchmark-inventory/1.0"}
TERMS = ["biochar", "pyrolysis", "gasification", "compost", "digestate", "aquaculture", "shrimp",
         "poultry", "dairy", "litterfall", "soil moisture", "sediment", "groundwater", "nitrate",
         "heavy metals", "microalgae", "yeast", "probiotic", "honey", "olive", "grape", "tomato",
         "potato", "soybean", "forest inventory", "biomass", "greenhouse gas", "ammonia", "phosphate",
         "turbidity"]


def jget(url, timeout=45):
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def collect():
    out, seen = [], set()
    for t in TERMS:
        for page in (1, 2):
            q = urllib.parse.urlencode({"q": t, "size": 25, "sort": "mostrecent",
                                        "type": "dataset", "page": page})
            try:
                d = jget("https://zenodo.org/api/records?" + q)
            except Exception as e:
                print("fail", t, page, e, flush=True)
                continue
            for h in d.get("hits", {}).get("hits", []):
                pub = h["metadata"].get("publication_date", "")
                if pub < "2023":
                    continue
                csvs = [f for f in h.get("files", []) if str(f.get("key", "")).lower().endswith(".csv")
                        and (f.get("size") or 0) <= 2_000_000]
                if not csvs:
                    continue
                csvs.sort(key=lambda f: f.get("size") or 0, reverse=True)
                k = csvs[0]["links"]["self"]
                if k in seen:
                    continue
                seen.add(k)
                out.append({"pub": pub, "title": h["metadata"].get("title", ""), "key": csvs[0]["key"],
                            "url": csvs[0]["links"]["self"], "rec": h.get("links", {}).get("self_html", ""),
                            "doi": h.get("doi", ""), "term": t})
        print("term", t, len(out), flush=True)
    return out


def probe(rec):
    try:
        req = urllib.request.Request(rec["url"], headers=UA)
        with urllib.request.urlopen(req, timeout=45) as r:
            df = pd.read_csv(io.BytesIO(r.read(3_000_000)), low_memory=False)
    except Exception:
        return None
    num = df.select_dtypes("number")
    num = num.loc[:, num.notna().mean() > 0.95]
    num = num[[c for c in num.columns if num[c].nunique() > 10]]
    if not (250 <= len(df) <= 8000 and 6 <= num.shape[1] <= 18):
        return None
    return {**rec, "rows": len(df), "n_num": num.shape[1], "cols": list(num.columns),
            "allcols": list(df.columns)[:30]}


def main():
    recs = collect()
    print("registros:", len(recs), flush=True)
    res = []
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = {ex.submit(probe, r): r for r in recs[:170]}
        for f in as_completed(futs):
            s = f.result()
            if s:
                res.append(s)
    res.sort(key=lambda d: d["pub"], reverse=True)
    json.dump(res, open("work/inventory4.json", "w"), indent=1, ensure_ascii=False)
    print("tabelas adequadas:", len(res), flush=True)
    for s in res:
        print(f"\n{s['pub']} | {s['rows']}x{s['n_num']} | {s['title'][:80]}")
        print(f"   {s['rec']} | {s['key']}")
        print(f"   cols: {s['cols']}")


if __name__ == "__main__":
    main()
