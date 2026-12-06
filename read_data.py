# -*- coding: utf-8 -*-
"""Leitura padronizada dos dados: Fungal genome size and ecological strategies (2023).

Arquivo gerado por automation/prepare_dataset.py em 2026-12-05T11:18:39.134830+00:00.
Fonte: https://doi.org/10.6084/m9.figshare.20277759.v5
Alvo: log10_GS
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

TARGET = 'log10_GS'
FEATURES = ['Life_style_free-living', 'Life_style_obligate', 'simpleFunct_Insect Pathogen', 'simpleFunct_Lichen Fungi', 'simpleFunct_Plant AMF', 'simpleFunct_Plant Ectomycorrhizal', 'simpleFunct_Plant Endophyte', 'simpleFunct_Plant Necrotrophic Pathogen', 'simpleFunct_Plant Pathogen Mildew', 'simpleFunct_Plant Pathogen Rust', 'simpleFunct_Plant Pathogen Smut', 'simpleFunct_Plant Pathogen undefined', 'simpleFunct_Saprotroph']
DATASET_NAME = 'Fungal genome size and ecological strategies (2023)'
SOURCE_URL = 'https://doi.org/10.6084/m9.figshare.20277759.v5'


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
