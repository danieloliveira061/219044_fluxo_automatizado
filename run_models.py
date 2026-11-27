#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Compara quatro modelos de regressao com CV 5-fold repetida e teste holdout.

A cada repeticao, read_data() cria uma divisao treino/teste independente usando
uma semente distinta. A validacao cruzada ocorre somente no treino; o conjunto
de teste fica reservado para uma avaliacao final independente em cada repeticao.
"""

from __future__ import annotations

import argparse
import json
import platform
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import sklearn
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

from read_data import read_data


def metricas(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Calcula metricas de regressao, incluindo MAPE em percentual."""
    y_true = np.asarray(y_true, dtype=float).reshape(-1)
    y_pred = np.asarray(y_pred, dtype=float).reshape(-1)
    # UCS e positiva; epsilon previne divisao por zero em dados futuros.
    denominador = np.maximum(np.abs(y_true), np.finfo(float).eps)
    return {
        "r2": float(r2_score(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mape_percent": float(np.mean(np.abs((y_true - y_pred) / denominador)) * 100.0),
        "mae": float(mean_absolute_error(y_true, y_pred)),
    }


def criar_modelos(seed: int, n_train: int) -> dict[str, Any]:
    """Instancia modelos; escalonamento e ajustado dentro de cada fold."""
    n_neighbors = max(1, min(5, n_train))
    return {
        "linear": LinearRegression(),
        "knn": make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=n_neighbors)),
        "svc": make_pipeline(StandardScaler(), SVR(kernel="rbf", C=1.0, epsilon=0.1)),
        "random_forest": RandomForestRegressor(
            n_estimators=300,
            random_state=seed,
            n_jobs=-1,
        ),
    }


def media_desvio(registros: list[dict[str, Any]], campos: list[str]) -> dict[str, dict[str, float]]:
    resumo = {}
    for campo in campos:
        valores = np.asarray([r[campo] for r in registros], dtype=float)
        resumo[campo] = {
            "mean": float(np.mean(valores)),
            "std": float(np.std(valores, ddof=1)) if len(valores) > 1 else 0.0,
            "min": float(np.min(valores)),
            "max": float(np.max(valores)),
        }
    return resumo


def executar(data_path: str, output_path: str, master_seed: int, repeats: int,
             n_splits: int, test_size: float) -> dict[str, Any]:
    seed_rng = np.random.default_rng(master_seed)
    seeds = [int(x) for x in seed_rng.choice(2**31 - 1, size=repeats, replace=False)]
    metric_fields = ["r2", "rmse", "mape_percent", "mae"]
    resultado: dict[str, Any] = {
        "metadata": {
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "dataset_path": str(Path(data_path).resolve()),
            "dataset_name": "UCS Oil and Gas Well",
            "target": "UCS (Mpa)",
            "master_seed": master_seed,
            "repeat_seeds": seeds,
            "repeats": repeats,
            "cv_strategy": f"KFold(n_splits={n_splits}, shuffle=True), aplicado somente ao treino",
            "test_size": test_size,
            "test_protocol": "Holdout independente criado por read_data em cada repeticao; nao usado na CV.",
            "metrics": {
                "r2": "Coeficiente de determinacao (maior e melhor; pode ser negativo).",
                "rmse": "Raiz do erro quadratico medio, na unidade da UCS (menor e melhor).",
                "mape_percent": "Erro percentual absoluto medio, em porcentagem (menor e melhor).",
                "mae": "Erro absoluto medio, na unidade da UCS (menor e melhor).",
            },
            "python_version": platform.python_version(),
            "numpy_version": np.__version__,
            "scikit_learn_version": sklearn.__version__,
        },
        "model_specs": {
            "linear": {"estimator": "LinearRegression"},
            "knn": {"estimator": "StandardScaler + KNeighborsRegressor", "n_neighbors": 5},
            "svc": {"estimator": "StandardScaler + SVR", "kernel": "rbf", "C": 1.0, "epsilon": 0.1},
            "random_forest": {"estimator": "RandomForestRegressor", "n_estimators": 300},
        },
        "repetitions": [],
        "summary": {},
    }

    cv_values: dict[str, list[dict[str, Any]]] = {name: [] for name in resultado["model_specs"]}
    test_values: dict[str, list[dict[str, Any]]] = {name: [] for name in resultado["model_specs"]}

    for repeat_index, seed in enumerate(seeds, start=1):
        dataset = read_data(path=data_path, test_size=test_size, random_state=seed)
        X_train = np.asarray(dataset["X_train"], dtype=float)
        y_train = np.asarray(dataset["y_train"], dtype=float).reshape(-1)
        X_test = np.asarray(dataset["X_test"], dtype=float)
        y_test = np.asarray(dataset["y_test"], dtype=float).reshape(-1)
        if len(y_train) < n_splits:
            raise ValueError(f"Treino com {len(y_train)} amostras nao comporta {n_splits} folds.")

        split_records: dict[str, list[dict[str, Any]]] = {name: [] for name in resultado["model_specs"]}
        folds = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
        fold_indices = list(folds.split(X_train))

        for fold_index, (train_idx, valid_idx) in enumerate(fold_indices, start=1):
            fold_models = criar_modelos(seed + fold_index, len(train_idx))
            for name, model in fold_models.items():
                model.fit(X_train[train_idx], y_train[train_idx])
                predictions = model.predict(X_train[valid_idx])
                scores = metricas(y_train[valid_idx], predictions)
                record = {
                    "repeat": repeat_index,
                    "seed": seed,
                    "fold": fold_index,
                    "n_train": int(len(train_idx)),
                    "n_validation": int(len(valid_idx)),
                    **scores,
                }
                split_records[name].append(record)
                cv_values[name].append(record)

        test_records = {}
        for name, model in criar_modelos(seed, len(X_train)).items():
            model.fit(X_train, y_train)
            predictions = model.predict(X_test)
            scores = metricas(y_test, predictions)
            test_record = {
                "repeat": repeat_index,
                "seed": seed,
                "n_train": int(len(X_train)),
                "n_test": int(len(X_test)),
                **scores,
                "predictions": [float(v) for v in predictions],
                "y_true": [float(v) for v in y_test],
            }
            test_records[name] = test_record
            test_values[name].append(test_record)

        resultado["repetitions"].append({
            "repeat": repeat_index,
            "seed": seed,
            "data": {
                "n_total_after_dropna": int(len(X_train) + len(X_test)),
                "n_train": int(len(X_train)),
                "n_test": int(len(X_test)),
                "n_features": int(X_train.shape[1]),
                "feature_names": [str(v) for v in dataset["feature_names"]],
                "target_name": str(dataset["target_names"][0]),
            },
            "cross_validation": {
                "n_splits": n_splits,
                "models": {
                    name: {
                        "fold_results": split_records[name],
                        "summary": media_desvio(split_records[name], metric_fields),
                    }
                    for name in split_records
                },
            },
            "holdout_test": {"models": test_records},
        })

    resultado["summary"] = {
        "cross_validation_all_folds": {
            name: media_desvio(records, metric_fields) for name, records in cv_values.items()
        },
        "holdout_test_across_repeats": {
            name: media_desvio(records, metric_fields) for name, records in test_values.items()
        },
    }
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(resultado, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return resultado


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/data.csv", help="Caminho do CSV (padrao: data/data.csv)")
    parser.add_argument("--output", default="results/run_models_results.json", help="Arquivo JSON de saida")
    parser.add_argument("--seed", type=int, default=42, help="Semente mestre para gerar sementes distintas")
    parser.add_argument("--repeats", type=int, default=5, help="Numero de repeticoes (padrao: 5)")
    parser.add_argument("--folds", type=int, default=5, help="Numero de folds (padrao: 5)")
    parser.add_argument("--test-size", type=float, default=0.25, help="Fracao holdout (padrao: 0.25)")
    args = parser.parse_args()
    if args.repeats < 1 or args.folds < 2:
        parser.error("--repeats deve ser >= 1 e --folds deve ser >= 2")
    if not 0 < args.test_size < 1:
        parser.error("--test-size deve estar entre 0 e 1")

    results = executar(args.data, args.output, args.seed, args.repeats, args.folds, args.test_size)
    print(f"Resultados completos salvos em: {Path(args.output).resolve()}")
    print("\nResumo CV (media ± desvio-padrao entre todos os folds):")
    for model, metrics in results["summary"]["cross_validation_all_folds"].items():
        print(f"{model:14s} R2={metrics['r2']['mean']:.4f} ± {metrics['r2']['std']:.4f} | "
              f"RMSE={metrics['rmse']['mean']:.4f} ± {metrics['rmse']['std']:.4f} | "
              f"MAPE={metrics['mape_percent']['mean']:.2f}% ± {metrics['mape_percent']['std']:.2f}%")
    print("\nResumo teste holdout (media ± desvio-padrao entre repeticoes):")
    for model, metrics in results["summary"]["holdout_test_across_repeats"].items():
        print(f"{model:14s} R2={metrics['r2']['mean']:.4f} ± {metrics['r2']['std']:.4f} | "
              f"RMSE={metrics['rmse']['mean']:.4f} ± {metrics['rmse']['std']:.4f} | "
              f"MAPE={metrics['mape_percent']['mean']:.2f}% ± {metrics['mape_percent']['std']:.2f}%")


if __name__ == "__main__":
    main()
