# -*- coding: utf-8 -*-
"""Leitura padronizada dos dados: Coastal wetland redox potential monitoring, Maryland (2022).

Arquivo gerado por automation/prepare_dataset.py em 2026-12-04T11:15:18.008035+00:00.
Fonte: https://doi.org/10.25573/serc.26484784
Alvo: redox_mV_adj
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

TARGET = 'redox_mV_adj'
FEATURES = ['doy_sin', 'doy_cos', 'minute_of_day', 'Plot_320', 'Plot_330', 'Multiplexer_AM8', 'ProbeID_2', 'ProbeID_3', 'ProbeID_4', 'ProbeID_5', 'ProbeID_6', 'ProbeID_7', 'ProbeID_8', 'ProbeID_9', 'ProbeID_10', 'ProbeID_11', 'ProbeID_12', 'Depth_5 cm']
DATASET_NAME = 'Coastal wetland redox potential monitoring, Maryland (2022)'
SOURCE_URL = 'https://doi.org/10.25573/serc.26484784'


def read_data(path="data/data.csv", test_size=0.25, random_state=42):
    """Le o CSV local, separa treino/teste e devolve o dicionario padronizado."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Arquivo nao encontrado: {path.resolve()}")

    df = pd.read_csv(path, header=0)
    df.dropna(inplace=True)

    missing = [c for c in FEATURES + [TARGET] if c not in df.columns]
    if missing:
        raise ValueError(f"Colunas ausentes no CSV: {missing}")

    target_names = [TARGET]
    variable_names = pd.Index(FEATURES)

    X_train, X_test, y_train, y_test = train_test_split(
        df[variable_names], df[target_names],
        test_size=test_size, random_state=random_state,
    )

    n_samples, n_features = X_train.shape

    dataset = {
        'task'          : 'regression',
        'name'          : DATASET_NAME,
        'feature_names' : np.array(variable_names),
        'target_names'  : target_names,
        'n_samples'     : n_samples,
        'n_features'    : n_features,
        'X_train'       : X_train.values,
        'y_train'       : y_train.values.T,
        'X_test'        : X_test.values,
        'y_test'        : y_test.values.T,
        'targets'       : target_names,
        'descriptions'  : 'None',
        'reference'     : SOURCE_URL,
    }

    return dataset


if __name__ == "__main__":
    dataset = read_data("data/data.csv")
    print(f"{dataset['name']}: {dataset['n_samples']} amostras de treino, "
          f"{dataset['n_features']} variaveis, alvo {dataset['target_names'][0]}")
