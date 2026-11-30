"""Segunda triagem: pool maior, download paralelo, one-hot para categoricas de baixa cardinalidade."""
import io
import json
import re
import urllib.parse
import urllib.request
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

QUERIES = ["measurements", "laboratory tests", "samples", "experimental", "tensile", "hardness",
           "spectra", "sensor", "monitoring", "assay", "properties", "yield", "strength"]
BAD = re.compile(r"code|software|simulat|model output|notebook|script|workflow|survey of literature", re.I)


def jget(url, timeout=45):
    req = urllib.request.Request(url, headers={"User-Agent": "benchmark-screening/2.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def zenodo():
    out = []
    for q in QUERIES:
        for size in (25,):
            qs = urllib.parse.urlencode({"q": q, "size": size, "sort": "mostrecent"})
            try:
                d = jget("https://zenodo.org/api/records?" + qs)
            except Exception as e:
                print("zenodo fail", q, e, flush=True)
                continue
            for h in d.get("hits", {}).get("hits", []):
                pub = h["metadata"].get("publication_date", "")
                title = h["metadata"].get("title", "")
                if pub < "2023" or BAD.search(title):
                    continue
                csvs = [f for f in h.get("files", [])
                        if str(f.get("key", "")).lower().endswith(".csv") and (f.get("size") or 0) <= 2_500_000]
                if not csvs:
                    continue
                csvs.sort(key=lambda f: f.get("size") or 0, reverse=True)
                out.append({"src": "Zenodo", "pub": pub, "title": title, "doi": h.get("doi", ""),
                            "url": csvs[0]["links"]["self"], "key": csvs[0]["key"],
                            "rec": h.get("links", {}).get("self_html", "")})
        print("zenodo", q, len(out), flush=True)
    return out


def figshare():
    out = []
    for t in ["experimental data", "measurements", "laboratory", "samples", "spectra", "sensor data"]:
        body = json.dumps({"search_for": t, "item_type": 3, "published_since": "2023-01-01",
                           "page_size": 40}).encode()
        try:
            req = urllib.request.Request("https://api.figshare.com/v2/articles/search", data=body,
                                         headers={"Content-Type": "application/json",
                                                  "User-Agent": "benchmark-screening/2.0"})
            with urllib.request.urlopen(req, timeout=45) as r:
                hits = json.load(r)
        except Exception as e:
            print("figshare fail", t, e, flush=True)
            continue
        for h in hits:
            if BAD.search(h.get("title", "")):
                continue
            try:
                art = jget(f"https://api.figshare.com/v2/articles/{h['id']}")
            except Exception:
                continue
            csvs = [f for f in art.get("files", []) if f["name"].lower().endswith(".csv")
                    and f.get("size", 0) <= 2_500_000]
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
        req = urllib.request.Request(rec["url"], headers={"User-Agent": "benchmark-screening/2.0"})
        with urllib.request.urlopen(req, timeout=45) as r:
            raw = r.read(4_000_000)
        df = pd.read_csv(io.BytesIO(raw), low_memory=False)
    except Exception:
        return None
    if not (250 <= len(df) <= 60_000):
        return None
    num = df.select_dtypes("number")
    num = num.loc[:, num.notna().mean() > 0.95]
    num = num[[c for c in num.columns if num[c].nunique() > 5]]
    cats = [c for c in df.select_dtypes(exclude="number").columns
            if 1 < df[c].nunique() <= 12 and df[c].notna().mean() > 0.95]
    parts = [num] + ([pd.get_dummies(df[cats], dummy_na=False, drop_first=True)] if cats else [])
    feats = pd.concat(parts, axis=1)
    feats = feats.loc[:, feats.notna().mean() > 0.95]
    if not (4 <= feats.shape[1] <= 26):
        return None
    best = None
    for target in num.columns:
        sub = feats.dropna(subset=[target])
        X = sub.drop(columns=[target], errors="ignore")
        y = sub[target]
        if len(sub) < 250 or X.shape[1] < 3:
            continue
        try:
            r2 = cross_val_score(LinearRegression(), StandardScaler().fit_transform(X.values.astype(float)),
                                 y.values, cv=3, scoring="r2").mean()
        except Exception:
            continue
        if best is None or r2 > best[1]:
            best = (target, float(r2), X.shape[1], len(sub))
    if not best:
        return None
    rec = dict(rec)
    rec.update({"target": best[0], "r2_lin": round(best[1], 3), "n_feat": best[2], "n_rows": best[3],
                "numeric_cols": list(num.columns), "cat_cols": cats})
    return rec


def main():
    recs = zenodo() + figshare()
    seen, uniq = set(), []
    for r in recs:
        k = r["key"] + r["title"][:40]
        if k in seen:
            continue
        seen.add(k)
        uniq.append(r)
    print("registros unicos:", len(uniq), flush=True)
    res = []
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = {ex.submit(screen, r): r for r in uniq[:110]}
        for i, f in enumerate(as_completed(futs), 1):
            s = f.result()
            if s:
                res.append(s)
                print(f"[{i}] R2={s['r2_lin']} {s['n_rows']}x{s['n_feat']} alvo={s['target']} | {s['title'][:55]}", flush=True)
    res.sort(key=lambda d: -d["r2_lin"])
    with open("work/screen_results4.json", "w") as fh:
        json.dump(res, fh, indent=1, ensure_ascii=False)
    print("=== 0.45<=R2<=0.92 ===", flush=True)
    for s in res:
        if 0.45 <= s["r2_lin"] <= 0.92:
            print(f"{s['r2_lin']} | {s['pub']} | {s['title'][:65]} | alvo={s['target']} "
                  f"| {s['n_rows']}x{s['n_feat']} | {s['rec']}", flush=True)


if __name__ == "__main__":
    main()
