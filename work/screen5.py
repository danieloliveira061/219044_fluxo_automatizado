"""Triagem no Harvard Dataverse: CSV recentes, forma adequada, sinal preditivo e guarda anti-vazamento."""
import io
import json
import urllib.parse
import urllib.request
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

BASE = "https://dataverse.harvard.edu/api"
UA = {"User-Agent": "benchmark-screening/3.0"}


def jget(url, timeout=45):
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def collect(years=("2026", "2025", "2024"), pages=4, per_page=100):
    files, seen = [], set()
    for y in years:
        for p in range(pages):
            q = urllib.parse.urlencode({
                "q": "*", "type": "file", "per_page": per_page, "start": p * per_page,
                "sort": "date", "order": "desc", "fq": f"publicationDate:{y}"})
            try:
                d = jget(f"{BASE}/search?{q}")
            except Exception as e:
                print("dv fail", y, p, e, flush=True)
                break
            for it in d["data"]["items"]:
                name = str(it.get("name", ""))
                fid = str(it.get("file_id", ""))
                size = it.get("size_in_bytes") or 0
                if not name.lower().endswith(".csv") or not (15_000 <= size <= 2_500_000):
                    continue
                if fid in seen:
                    continue
                seen.add(fid)
                files.append({"src": "Dataverse", "pub": y, "key": name, "file_id": fid,
                              "url": f"{BASE}/access/datafile/{fid}",
                              "title": it.get("dataset_citation", "").split(", ", 1)[-1][:120],
                              "rec": it.get("url", "")})
            print("dataverse", y, p, "csv:", len(files), flush=True)
    return files


def screen(rec):
    try:
        req = urllib.request.Request(rec["url"], headers=UA)
        with urllib.request.urlopen(req, timeout=60) as r:
            raw = r.read(3_500_000)
        df = pd.read_csv(io.BytesIO(raw), low_memory=False)
    except Exception:
        return None
    if not (250 <= len(df) <= 20_000):
        return None
    num = df.select_dtypes("number")
    num = num.loc[:, num.notna().mean() > 0.95]
    num = num[[c for c in num.columns if num[c].nunique() > 10]]
    if not (4 <= num.shape[1] <= 20):
        return None
    cats = [c for c in df.select_dtypes(exclude="number").columns
            if 1 < df[c].nunique() <= 10 and df[c].notna().mean() > 0.95]
    feats = pd.concat([num, pd.get_dummies(df[cats], drop_first=True) if cats else pd.DataFrame(index=df.index)], axis=1)
    feats = feats.loc[:, feats.notna().mean() > 0.95]
    if not (4 <= feats.shape[1] <= 24):
        return None
    best = None
    for target in num.columns:
        sub = feats.dropna(subset=[target])
        X = sub.drop(columns=[target], errors="ignore")
        y = sub[target]
        if len(sub) < 250 or X.shape[1] < 3:
            continue
        Xs = StandardScaler().fit_transform(X.values.astype(float))
        try:
            r2 = cross_val_score(LinearRegression(), Xs, y.values, cv=3, scoring="r2").mean()
        except Exception:
            continue
        if not (0.40 <= r2 <= 0.92):
            continue
        # guarda anti-vazamento: nenhuma feature isolada pode explicar quase tudo
        single = 0.0
        for j in range(X.shape[1]):
            try:
                s = cross_val_score(LinearRegression(), Xs[:, [j]], y.values, cv=3, scoring="r2").mean()
                single = max(single, s)
            except Exception:
                continue
        if single > 0.90:
            continue
        if best is None or r2 > best[1]:
            best = (target, float(r2), X.shape[1], len(sub), float(single))
    if not best:
        return None
    rec = dict(rec)
    rec.update({"target": best[0], "r2_lin": round(best[1], 3), "n_feat": best[2],
                "n_rows": best[3], "single_max": round(best[4], 3), "cols": list(feats.columns)})
    return rec


def main():
    files = collect()
    print("arquivos unicos:", len(files), flush=True)
    res = []
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = {ex.submit(screen, r): r for r in files[:110]}
        for i, f in enumerate(as_completed(futs), 1):
            s = f.result()
            if s:
                res.append(s)
                print(f"[{i}] R2={s['r2_lin']} single={s['single_max']} {s['n_rows']}x{s['n_feat']} "
                      f"alvo={s['target']} | {s['title'][:50]} | {s['key']}", flush=True)
    res.sort(key=lambda d: -d["r2_lin"])
    json.dump(res, open("work/screen_dv.json", "w"), indent=1, ensure_ascii=False)
    print("=== top ===", flush=True)
    for s in res[:10]:
        print(f"{s['r2_lin']} | {s['n_rows']}x{s['n_feat']} | alvo={s['target']} | {s['key']} | {s['rec']}", flush=True)
        print("   cols:", s["cols"][:24], flush=True)


if __name__ == "__main__":
    main()
