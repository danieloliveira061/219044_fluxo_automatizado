#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Prepare an individual-level growth table from the Dryad FERP CSV.

Retains stems measured in both FERP2 and FERP3, then aggregates by mapped
individual tag. Ambiguous species codes within a tag are excluded. The target
is the mean FERP3 diameter of paired stems; inputs include their mean FERP2
diameter, mapped coordinates, the number of stems measured in FERP2 (counted
from FERP2 records only), and one-hot indicators for the 12 commonest species.
The remaining species form the all-zero reference group.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--csv", required=True, help="Original Dryad CSV")
    p.add_argument("--output", required=True, help="Intermediate individual-level CSV")
    p.add_argument("--top-species", type=int, default=12)
    args = p.parse_args()

    src = Path(args.csv)
    out = Path(args.output)
    df = pd.read_csv(src, low_memory=False)
    required = {"tag", "code6", "dsh2_mm", "dsh3_mm", "east_m", "north_m"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Missing expected source columns: {sorted(missing)}")

    paired = df.dropna(subset=["tag", "code6", "dsh2_mm", "dsh3_mm", "east_m", "north_m"]).copy()
    if paired.empty:
        raise ValueError("No stems have both FERP2 and FERP3 diameter values")
    species_counts_per_tag = paired.groupby("tag")["code6"].nunique()
    conflicting_tags = set(species_counts_per_tag[species_counts_per_tag > 1].index)
    paired = paired[~paired["tag"].isin(conflicting_tags)].copy()

    grouped = paired.groupby("tag", sort=True).agg(
        dsh3_mean=("dsh3_mm", "mean"),
        dsh2_mean=("dsh2_mm", "mean"),
        east_m=("east_m", "mean"),
        north_m=("north_m", "mean"),
        species=("code6", "first"),
    )
    # This count uses only FERP2 measurements, so it is available before FERP3.
    prior_stem_counts = df.dropna(subset=["tag", "dsh2_mm"]).groupby("tag").size()
    grouped["n_stems_ferp2"] = prior_stem_counts.reindex(grouped.index).astype(int)
    grouped = grouped.reset_index(drop=True)

    top = grouped["species"].value_counts().head(args.top_species).index.tolist()
    for code in top:
        grouped[f"species_{code}"] = (grouped["species"] == code).astype("int8")
    grouped = grouped.drop(columns="species")
    out.parent.mkdir(parents=True, exist_ok=True)
    grouped.to_csv(out, index=False)

    features = ["dsh2_mean", "east_m", "north_m", "n_stems_ferp2"] + [f"species_{c}" for c in top]
    print(f"Original stems: {len(df):,}")
    print(f"Stems with paired FERP2/FERP3 diameters: {len(paired):,}")
    print(f"Individuals with conflicting species codes excluded: {len(conflicting_tags):,}")
    print(f"Unique individuals retained (tag): {len(grouped):,}")
    print(f"Target: dsh3_mean; inputs ({len(features)}): {','.join(features)}")
    print(f"Top species: {', '.join(top)}; remaining species form the all-zero reference group")
    print(f"Output: {out}")


if __name__ == "__main__":
    main()
