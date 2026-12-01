"""Varredura Zenodo: tabelas experimentais com alvo honesto (guarda anti-vazamento)."""
import io
import json
import urllib.parse
import urllib.request
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
UA = {"User-Agent": "benchmark-scan/6.0"}
TERMS = ["anaerobic digestion", "biogas", "desalination", "solar still", "photocatalysis",
         "electrocoagulation", "membrane filtration", "adsorption capacity", "heavy metal removal",
         "briquette", "pellet", "bamboo", "natural fiber", "geopolymer", "mortar", "brick",
         "ceramic", "adhesive", "resin", "foam", "textile", "leather", "paper", "incineration",
         "composting", "vermicompost", "hydroponics", "fish growth", "poultry litter", "manure biogas"]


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
            except Exception:
                continue
            for h in d.get("hits", {}).get("hits", []):
                if h["metadata"].get("publication_date", "") < "2023":
                    continue
                csvs = [f for f in h.get("files", []) if str(f.get("key", "")).lower().endswith(".csv")
                        and 15_000 <= (f.get("size") or 0) <= 2_000_000]
                if not csvs:
                    continue
                csvs.sort(key=lambda f: f.get("size") or 0, reverse=True)
                if csvs[0]["links"]["self"] in seen:
                    continue
                seen.add(csvs[0]["links"]["self"])
                out.append({"pub": h["metadata"].get("publication_date", ""),
                            "title": h["metadata"].get("title", ""),
                            "key": csvs[0]["key"], "url": csvs[0]["links"]["self"],
                            "rec": h.get("links", {}).get("self_html", ""),
                            "doi": h.get("doi", ""),
                            "lic": h["metadata"].get("license", {}).get("id", "")})
        print("term", t, len(out), flush=True)
    return out


def screen(rec):
    try:
        req = urllib.request.Request(rec["url"], headers=UA)
        with urllib.request.urlopen(req, timeout=45) as r:
            df = pd.read_csv(io.BytesIO(r.read(3_000_000)), low_memory=False)
    except Exception:
        return None
    num = df.select_dtypes("number").loc[:, lambda d: d.notna().mean() > 0.95]
    num = num[[c for c in num.columns if num[c].nunique() > 10]]
    if not (300 <= len(df) <= 6000 and 5 <= num.shape[1] <= 16):
        return None
    best = None
    for tgt in num.columns:
        sub = num.dropna(subset=[tgt])
        X = sub.drop(columns=[tgt])
        y = sub[tgt]
        if len(sub) < 300 or X.shape[1] < 4:
            continue
        Xs = StandardScaler().fit_transform(X.values)
        try:
            lin = cross_val_score(LinearRegression(), Xs, y, cv=3, scoring="r2").mean()
            rf = cross_val_score(RandomForestRegressor(n_estimators=150, random_state=0, n_jobs=-1),
                                 X.values, y, cv=3, scoring="r2").mean()
        except Exception:
            continue
        if not (0.35 <= rf <= 0.90):
            continue
        single = 0.0
        for j in range(X.shape[1]):
            try:
                single = max(single, cross_val_score(LinearRegression(), Xs[:, [j]], y, cv=3,
                                                     scoring="r2").mean())
            except Exception:
                pass
        if single > 0.85:
            continue
        if best is None or rf > best[0]:
            best = (round(float(rf), 3), round(float(lin), 3), tgt, int(X.shape[1]), len(sub), round(float(single), 3))
    if not best:
        return None
    return {**rec, "rf": best[0], "lin": best[1], "target": best[2], "n_feat": best[3],
            "n_rows": best[4], "single": best[5], "cols": list(num.columns)}


def main():
    recs = collect()
    print("registros:", len(recs), flush=True)
    res = []
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = {ex.submit(screen, r): r for r in recs[:150]}
        for f in as_completed(futs):
            s = f.result()
            if s:
                res.append(s)
    res.sort(key=lambda d: -d["rf"])
    json.dump(res, open("work/scan6.json", "w"), indent=1, ensure_ascii=False)
    print("=== candidatos honestos:", len(res), "===", flush=True)
    for s in res[:10]:
        print(f"\nRF={s['rf']} lin={s['lin']} single={s['single']} | {s['n_rows']}x{s['n_feat']} | alvo={s['target']}")
        print(f"  {s['pub']} {s['title'][:75]} | lic={s['lic']}")
        print(f"  {s['rec']} | cols={s['cols'][:14]}")


if __name__ == "__main__":
    main()
