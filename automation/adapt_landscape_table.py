#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Seleciona patch area mean e codifica categorias em preditores numéricos.

Uso:
  python3 automation/adapt_landscape_table.py --input raw/2026-12-02/frag_df.csv \\
      --output raw/2026-12-02/patch_area_model.csv
"""
from __future__ import annotations
import argparse
from pathlib import Path
import pandas as pd


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    df = pd.read_csv(args.input)
    required = {"metric", "value", "year", "class", "site"}
    missing = required - set(df.columns)
    if missing:
        raise SystemExit(f"Colunas obrigatórias ausentes: {sorted(missing)}")
    selected = df.loc[df["metric"].eq("area_mn"), ["year", "class", "site", "value"]].copy()
    selected["year"] = pd.to_numeric(selected["year"], errors="coerce")
    selected["value"] = pd.to_numeric(selected["value"], errors="coerce")
    selected = selected.dropna()
    site = pd.get_dummies(selected["site"], prefix="site", drop_first=True, dtype=int)
    land_class = pd.get_dummies(selected["class"], prefix="class", drop_first=True, dtype=int)
    output = pd.concat([
        selected[["year"]].reset_index(drop=True),
        land_class.reset_index(drop=True),
        site.reset_index(drop=True),
        selected[["value"]].rename(columns={"value": "patch_area_mean"}).reset_index(drop=True),
    ], axis=1)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(args.output, index=False)
    print(f"Tabela preparada: {len(output)} linhas, {len(output.columns)-1} entradas numéricas e alvo patch_area_mean")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
