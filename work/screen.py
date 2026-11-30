"""Triagem de datasets tabulares recentes: forma + sinal preditivo (R2 linear em CV)."""
import io
import json
import sys
import urllib.parse
import urllib.request
import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

TERMS = [
    "mechanical properties", "tensile test", "compressive strength", "thermal conductivity",
    "adsorption isotherm", "drying", "corrosion", "calorimetry", "rheology", "viscosity",
    "spectrophotometry", "water quality", "soil properties", "crop yield", "biomass",
    "gas emissions", "energy consumption", "acoustic", "particle size", "porosity",
]

def jget(url, timeout=60):
    req = urllib.request.Request(url, headers={"User-Agent": "benchmark-screening/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)

def zenodo():
    out = []
    for t in TERMS:
        q = urllib.parse.urlencode({"q": t, "size": 25, "sort": "mostrecent", "type": "dataset"})
        try:
            d = jget("https://zenodo.org/api/records?" + q)
        except Exception as e:
            print("zenodo fail", t, e, flush=True)
            continue
        for h in d.get("hits", {}).get("hits", []):
            pub = h["metadata"].get("publication_date", "")
            if pub < "2023":
                continue
            csvs = [f for f in h.get("files", [])
                    if str(f.get("key", "")).lower().endswith(".csv") and (f.get("size") or 0) <= 3_000_000]
            if not csvs:
                continue
            csvs.sort(key=lambda f: f.get("size") or 0, reverse=True)
            out.append({"src": "Zenodo", "pub": pub, "title": h["metadata"].get("title", ""),
                        "doi": h.get("doi", ""), "url": csvs[0]["links"]["self"],
                        "key": csvs[0]["key"], "rec": h.get("links", {}).get("self_html", "")})
        print("zenodo", t, len(out), flush=True)
    return out

def figshare():
    out = []
    for t in TERMS[:10]:
        body = json.dumps({"search_for": t, "item_type": 3, "published_since": "2023-01-01",
                           "page_size": 25}).encode()
        try:
            req = urllib.request.Request("https://api.figshare.com/v2/articles/search", data=body,
                                         headers={"Content-Type": "application/json",
                                                  "User-Agent": "benchmark-screening/1.0"})
            with urllib.request.urlopen(req, timeout=60) as r:
                hits = json.load(r)
        except Exception as e:
            print("figshare fail", t, e, flush=True)
            continue
        for h in hits:
            try:
                art = jget(f"https://api.figshare.com/v2/articles/{h['id']}")
            except Exception:
                continue
            csvs = [f for f in art.get("files", []) if f["name"].lower().endswith(".csv")
                    and f.get("size", 0) <= 3_000_000]
            if not csvs:
                continue
            csvs.sort(key=lambda f: f.get("size", 0), reverse=True)
            out.append({"src": "Figshare", "pub": art.get("published_date", "")[:10],
                        "title": art.get("title", ""), "doi": art.get("doi", ""),
                        "url": csvs[0]["download_url"], "key": csvs[0]["name"],
                        "rec": art.get("url_public_html", "")})
        print("figshare", t, len(out), flush=True)
    return out

def screen(rec):
    try:
        req = urllib.request.Request(rec["url"], headers={"User-Agent": "benchmark-screening/1.0"})
        with urllib.request.urlopen(req, timeout=60) as r:
            raw = r.read()
        df = pd.read_csv(io.BytesIO(raw), low_memory=False)
    except Exception as e:
        return None
    if len(df) < 250:
        return None
    num = df.select_dtypes("number")
    num = num.loc[:, num.notna().mean() > 0.95]
    if not (4 <= num.shape[1] <= 25):
        return None
    # descarta colunas praticamente constantes ou identificadores
    keep = [c for c in num.columns if num[c].nunique() > 5]
    num = num[keep]
    if num.shape[1] < 4:
        return None
    best = None
    for target in num.columns:
        sub = num.dropna(subset=[target])
        X = sub.drop(columns=[target])
        y = sub[target]
        if len(sub) < 250 or X.shape[1] < 3:
            continue
        try:
            r2 = cross_val_score(LinearRegression(), StandardScaler().fit_transform(X.values),
                                 y.values, cv=3, scoring="r2").mean()
        except Exception:
            continue
        if best is None or r2 > best[1]:
            best = (target, float(r2), X.shape[1], len(sub))
    if not best:
        return None
    rec = dict(rec)
    rec.update({"target": best[0], "r2_lin": round(best[1], 3), "n_feat": best[2],
                "n_rows": best[3], "cols": list(num.columns)})
    return rec

def main():
    recs = zenodo() + figshare()
    seen, uniq = set(), []
    for r in recs:
        k = (r["title"][:60], r["key"])
        if k in seen:
            continue
        seen.add(k)
        uniq.append(r)
    print("registros unicos:", len(uniq), flush=True)
    res = []
    for i, r in enumerate(uniq[:70], 1):
        s = screen(r)
        if s:
            res.append(s)
            print(f"[{i}] R2={s['r2_lin']} rows={s['n_rows']} feat={s['n_feat']} "
                  f"alvo={s['target']} | {s['title'][:60]}", flush=True)
    res.sort(key=lambda d: -d["r2_lin"])
    with open("work/screen_results.json", "w") as f:
        json.dump(res, f, indent=1, ensure_ascii=False)
    print("=== aproveitaveis (0.35<=R2<=0.93) ===", flush=True)
    for s in res:
        if 0.35 <= s["r2_lin"] <= 0.93:
            print(f"{s['r2_lin']} | {s['pub']} | {s['src']} | {s['title'][:70]} | alvo={s['target']} "
                  f"| {s['n_rows']}x{s['n_feat']} | {s['rec']}", flush=True)

if __name__ == "__main__":
    main()
