#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Prepare fungal species data for a numeric regression pipeline.

Reads the raw Figshare table, keeps species with positive genome size and
complete ecological lifestyle/function labels, log-transforms genome size,
and one-hot encodes the two nominal predictors. It writes an intermediate
numeric CSV for automation/prepare_dataset.py.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def eta_squared(df: pd.DataFrame, category: str, outcome: str) -> float:
    overall = df[outcome].mean()
    total = ((df[outcome] - overall) ** 2).sum()
    between = sum(
        len(group) * (group[outcome].mean() - overall) ** 2
        for _, group in df.groupby(category, observed=True)
    )
    return float(between / total) if total else 0.0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="Raw Fungi_all_gs_gc_match.csv")
    parser.add_argument("--output", required=True, help="Numeric intermediate CSV")
    args = parser.parse_args()

    raw_path, output_path = Path(args.input), Path(args.output)
    df = pd.read_csv(raw_path)
    required = {"species", "GS", "Life_style", "simpleFunct", "mean_GC"}
    missing = required - set(df.columns)
    if missing:
        raise SystemExit(f"Required source columns missing: {sorted(missing)}")

    # Species is unique in this source table. Keep complete ecological labels;
    # an explicit Unknown category would encode missing-data status as biology.
    df["GS"] = pd.to_numeric(df["GS"], errors="coerce")
    df["mean_GC"] = pd.to_numeric(df["mean_GC"], errors="coerce")
    use = df.loc[df["GS"].gt(0) & df["Life_style"].notna() & df["simpleFunct"].notna()].copy()
    if use["species"].duplicated().any():
        raise SystemExit("Duplicate species found; resolve the observational unit before modeling.")
    use["log10_GS"] = np.log10(use["GS"])

    encoded = pd.get_dummies(
        use[["Life_style", "simpleFunct"]].astype(str),
        prefix=["Life_style", "simpleFunct"],
        drop_first=True,
        dtype="int8",
    )
    model = pd.concat([encoded.reset_index(drop=True), use["log10_GS"].reset_index(drop=True)], axis=1)
    if model.shape[1] - 1 >= 20:
        raise SystemExit(f"Too many features after encoding: {model.shape[1] - 1}")
    if len(model) <= 200:
        raise SystemExit(f"Only {len(model)} valid species remain; at least 201 are required.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    model.to_csv(output_path, index=False)
    features = encoded.columns.tolist()
    feature_path = output_path.with_name("features.txt")
    feature_path.write_text(",".join(features) + "\n", encoding="utf-8")

    # Correlations/effect sizes from the source rows for selection transparency.
    gc_rows = df.loc[df["GS"].gt(0) & df["mean_GC"].notna()].copy()
    pearson_raw = float(gc_rows[["GS", "mean_GC"]].corr().iloc[0, 1])
    gc_rows["log10_GS"] = np.log10(gc_rows["GS"])
    pearson_log = float(gc_rows[["log10_GS", "mean_GC"]].corr().iloc[0, 1])
    stats = {
        "raw_rows": int(len(df)),
        "valid_species": int(len(model)),
        "unique_species_raw": int(df["species"].nunique()),
        "features": features,
        "n_features": len(features),
        "GS_min": float(use["GS"].min()),
        "GS_max": float(use["GS"].max()),
        "mean_GC_missing_percent": float(df["mean_GC"].isna().mean() * 100),
        "pearson_GS_mean_GC_complete": pearson_raw,
        "pearson_log10GS_mean_GC_complete": pearson_log,
        "eta_squared_log10GS_by_Life_style": eta_squared(use, "Life_style", "log10_GS"),
        "eta_squared_log10GS_by_simpleFunct": eta_squared(use, "simpleFunct", "log10_GS"),
        "groups_Life_style": use["Life_style"].value_counts().to_dict(),
        "groups_simpleFunct": use["simpleFunct"].value_counts().to_dict(),
    }
    stats_path = output_path.with_name("adaptation_stats.json")
    stats_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    print(f"Intermediate CSV: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
