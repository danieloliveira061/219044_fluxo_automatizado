#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Adapta um dataset tabular ao contrato do read_data.py do projeto.

Exemplo:
  python3 automation/prepare_dataset.py \
      --csv raw/meu_dataset.csv \
      --target "resistencia_mpa" \
      --features "temp,pressao,porosidade" \
      --dataset-name "Nome do dataset" \
      --source-url "https://..." \
      --license "CC BY 4.0" \
      --why "Justificativa da escolha das variaveis"

O script:
  1. valida o CSV e a selecao de colunas;
  2. grava data/data.csv somente com as colunas escolhidas;
  3. grava data/dataset_metadata.json com a proveniencia;
  4. regenera read_data.py mantendo a mesma API consumida por run_models.py.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

READ_DATA_TEMPLATE = '''# -*- coding: utf-8 -*-
"""Leitura padronizada dos dados: {dataset_name}.

Arquivo gerado por automation/prepare_dataset.py em {generated_at}.
Fonte: {source_url}
Alvo: {target}
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

TARGET = {target!r}
FEATURES = {features!r}
DATASET_NAME = {dataset_name!r}
SOURCE_URL = {source_url!r}


def read_data(path="data/data.csv", test_size=0.25, random_state=42):
    """Le o CSV local, separa treino/teste e devolve o dicionario padronizado."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Arquivo nao encontrado: {{path.resolve()}}")

    df = pd.read_csv(path, header=0)
    df.dropna(inplace=True)

    missing = [c for c in FEATURES + [TARGET] if c not in df.columns]
    if missing:
        raise ValueError(f"Colunas ausentes no CSV: {{missing}}")

    target_names = [TARGET]
    variable_names = pd.Index(FEATURES)

    X_train, X_test, y_train, y_test = train_test_split(
        df[variable_names], df[target_names],
        test_size=test_size, random_state=random_state,
    )

    n_samples, n_features = X_train.shape

    dataset = {{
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
    }}

    return dataset


if __name__ == "__main__":
    dataset = read_data("data/data.csv")
    print(f"{{dataset['name']}}: {{dataset['n_samples']}} amostras de treino, "
          f"{{dataset['n_features']}} variaveis, alvo {{dataset['target_names'][0]}}")
'''


def parse_list(value: str | None) -> list[str]:
    if not value:
        return []
    return [item.strip() for item in value.split(",") if item.strip()]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--csv", required=True, help="CSV de origem")
    parser.add_argument("--target", required=True, help="Coluna alvo (variavel de saida)")
    parser.add_argument("--features", default="", help="Colunas de entrada separadas por virgula; padrao: todas as numericas restantes")
    parser.add_argument("--dataset-name", default="Dataset", help="Nome legivel do dataset")
    parser.add_argument("--source-url", default="", help="URL de origem")
    parser.add_argument("--license", default="", help="Licenca declarada")
    parser.add_argument("--why", default="", help="Justificativa da escolha das variaveis")
    parser.add_argument("--project-dir", default=".", help="Raiz do projeto (padrao: diretorio atual)")
    parser.add_argument("--sep", default=None, help="Separador do CSV (padrao: deteccao automatica)")
    parser.add_argument("--min-rows", type=int, default=200, help="Minimo de amostras esperado (padrao: 200)")
    parser.add_argument("--max-features", type=int, default=19, help="Maximo de variaveis de entrada (padrao: 19)")
    args = parser.parse_args()

    source = Path(args.csv).expanduser().resolve()
    if not source.exists():
        print(f"ERRO: CSV nao encontrado: {source}", file=sys.stderr)
        return 2

    sep = args.sep if args.sep else None
    df = pd.read_csv(source, sep=sep, engine="python")
    df.columns = [str(c).strip() for c in df.columns]
    if args.target not in df.columns:
        print(f"ERRO: alvo '{args.target}' ausente. Colunas: {list(df.columns)}", file=sys.stderr)
        return 2

    requested = parse_list(args.features)
    numeric_columns = [c for c in df.columns if c != args.target and pd.api.types.is_numeric_dtype(df[c])]
    features = requested or numeric_columns
    missing = [c for c in features if c not in df.columns]
    if missing:
        print(f"ERRO: variaveis ausentes: {missing}", file=sys.stderr)
        return 2

    non_numeric = [c for c in features if not pd.api.types.is_numeric_dtype(df[c])]
    if non_numeric:
        print("ERRO: variaveis nao numericas exigem codificacao previa: " + ", ".join(non_numeric), file=sys.stderr)
        print("Sugestao: remova-as de --features ou codifique-as (one-hot) antes de chamar este script.", file=sys.stderr)
        return 2

    if not pd.api.types.is_numeric_dtype(df[args.target]):
        print(f"ERRO: alvo '{args.target}' nao e numerico; o pipeline implementa regressao.", file=sys.stderr)
        return 2

    subset = df[features + [args.target]].copy()
    subset = subset.apply(pd.to_numeric, errors="coerce")
    before = len(subset)
    subset = subset.dropna()
    dropped = before - len(subset)

    constant = [c for c in features if subset[c].nunique() <= 1]
    if constant:
        print(f"AVISO: variaveis constantes removidas: {constant}", file=sys.stderr)
        features = [c for c in features if c not in constant]
        subset = subset[features + [args.target]]

    if len(subset) < args.min_rows:
        print(f"ERRO: apenas {len(subset)} linhas validas; minimo exigido: {args.min_rows}", file=sys.stderr)
        return 3
    if len(features) > args.max_features:
        print(f"ERRO: {len(features)} variaveis de entrada; maximo: {args.max_features}", file=sys.stderr)
        return 3

    project = Path(args.project_dir).expanduser().resolve()
    data_dir = project / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    csv_path = data_dir / "data.csv"
    subset.to_csv(csv_path, index=False)

    generated_at = datetime.now(timezone.utc).isoformat()
    metadata = {
        "dataset_name": args.dataset_name,
        "source_csv": str(source),
        "source_url": args.source_url,
        "license": args.license,
        "target": args.target,
        "features": features,
        "n_rows_original": int(before),
        "n_rows_used": int(len(subset)),
        "n_rows_dropped_missing": int(dropped),
        "n_features": len(features),
        "selection_rationale": args.why,
        "generated_at": generated_at,
    }
    (data_dir / "dataset_metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    read_data_path = project / "read_data.py"
    read_data_path.write_text(
        READ_DATA_TEMPLATE.format(
            dataset_name=args.dataset_name,
            generated_at=generated_at,
            source_url=args.source_url or "(nao informada)",
            target=args.target,
            features=features,
        ),
        encoding="utf-8",
    )

    print(json.dumps({k: v for k, v in metadata.items() if k != "source_csv"}, ensure_ascii=False, indent=2))
    print(f"OK: {csv_path} e {read_data_path} atualizados.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
