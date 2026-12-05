#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Reduz e codifica leituras de redox SMARTX de 2022 para regressão.

Seleciona duas leituras do meio-dia em dias quinzenais para limitar dependência
serial e custo computacional, cria preditores cíclicos e codifica sensores.
"""
from __future__ import annotations
import argparse
from math import pi
from pathlib import Path
import numpy as np
import pandas as pd


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    df = pd.read_csv(args.input)
    required = {"TIMESTAMP", "Plot", "Multiplexer", "ProbeID", "Depth", "mV.adj"}
    missing = required - set(df.columns)
    if missing:
        raise SystemExit(f"Colunas obrigatórias ausentes: {sorted(missing)}")
    ts = pd.to_datetime(df["TIMESTAMP"], format="%m/%d/%Y %H:%M", errors="coerce")
    day = ts.dt.day_of_year
    # Todas as sondas medidas em leituras de meio-dia de cada 14º dia.
    mask = ts.notna() & day.mod(14).eq(0) & ts.dt.hour.eq(12)
    sample = df.loc[mask].copy()
    selected_ts = ts.loc[mask]
    doy = selected_ts.dt.day_of_year.to_numpy()
    sample["doy_sin"] = np.sin(2 * pi * doy / 365.25)
    sample["doy_cos"] = np.cos(2 * pi * doy / 365.25)
    sample["minute_of_day"] = (selected_ts.dt.hour * 60 + selected_ts.dt.minute).to_numpy()
    features = ["doy_sin", "doy_cos", "minute_of_day"]
    parts = [sample[features].reset_index(drop=True)]
    for col in ["Plot", "Multiplexer", "ProbeID", "Depth"]:
        parts.append(pd.get_dummies(sample[col], prefix=col, drop_first=True, dtype=int).reset_index(drop=True))
    output = pd.concat(parts + [pd.to_numeric(sample["mV.adj"], errors="coerce").rename("redox_mV_adj").reset_index(drop=True)], axis=1)
    output = output.replace([np.inf, -np.inf], np.nan).dropna()
    if output.shape[1] - 1 >= 20:
        raise SystemExit(f"Foram criadas {output.shape[1]-1} entradas; o máximo permitido é 19.")
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(args.output, index=False)
    print(f"Tabela adaptada: {len(output)} amostras, {output.shape[1]-1} entradas; alvo redox_mV_adj")
    print(f"Período: {selected_ts.min()} a {selected_ts.max()}; {selected_ts.dt.date.nunique()} datas amostradas")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
