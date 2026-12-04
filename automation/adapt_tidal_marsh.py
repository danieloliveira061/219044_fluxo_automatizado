#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Prepara a tabela de perfis de sedimento dos pântanos da Geórgia.

Seleciona variáveis físico-químicas, calcula profundidade central e codifica
site_id como indicadores, preservando apenas casos completos para modelagem.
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
    required = {"site_id", "depth_min", "depth_max", "dry_bulk_density", "fraction_nitrogen", "cs137_activity", "total_pb210_activity", "P", "fraction_carbon"}
    missing = required - set(df.columns)
    if missing:
        raise SystemExit(f"Colunas obrigatórias ausentes: {sorted(missing)}")
    df["depth_mid"] = (pd.to_numeric(df["depth_min"], errors="coerce") + pd.to_numeric(df["depth_max"], errors="coerce")) / 2
    numeric = ["depth_mid", "dry_bulk_density", "fraction_nitrogen", "cs137_activity", "total_pb210_activity", "P", "fraction_carbon"]
    for col in numeric:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df[["site_id"] + numeric].dropna().copy()
    site = pd.get_dummies(df["site_id"], prefix="site", drop_first=True, dtype=int)
    out = pd.concat([df[numeric[:-1]].reset_index(drop=True), site.reset_index(drop=True), df[["fraction_carbon"]].reset_index(drop=True)], axis=1)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output, index=False)
    print(f"Tabela adaptada: {len(out)} observações completas, {len(out.columns)-1} entradas, alvo fraction_carbon")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
