#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Gera tabelas, testes estatisticos, figuras e relatorio Markdown do benchmark.

Uso:
  python3 report_performance.py \
    --input results/run_models_results.json \
    --output-dir reports/model_performance
"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import friedmanchisquare, rankdata, wilcoxon

MODELS = ["linear", "knn", "svc", "random_forest"]
LABELS = {
    "linear": "Regressão linear",
    "knn": "KNN",
    "svc": "SVR (RBF)",
    "random_forest": "Random Forest",
}
METRICS = ["r2", "rmse", "mape_percent", "mae"]
METRIC_LABELS = {
    "r2": "R²",
    "rmse": "RMSE",
    "mape_percent": "MAPE (%)",
    "mae": "MAE",
}
# Para a medida composta, todas as métricas têm peso igual e são convertidas em ranks.
DIRECTIONS = {"r2": "max", "rmse": "min", "mape_percent": "min", "mae": "min"}


def load_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as f:
        data = json.load(f)
    if not data.get("repetitions"):
        raise ValueError("O JSON não contém a lista 'repetitions'.")
    return data


def get_fold_arrays(data: dict[str, Any]) -> dict[str, dict[str, np.ndarray]]:
    """Alinha vetores por (repetição, fold), assegurando comparações pareadas."""
    keys = sorted({
        (int(row["repeat"]), int(row["fold"]))
        for rep in data["repetitions"]
        for model in MODELS
        for row in rep["cross_validation"]["models"][model]["fold_results"]
    })
    arrays: dict[str, dict[str, np.ndarray]] = {m: {} for m in MODELS}
    for model in MODELS:
        index = {
            (int(row["repeat"]), int(row["fold"])): row
            for rep in data["repetitions"]
            for row in rep["cross_validation"]["models"][model]["fold_results"]
        }
        for metric in METRICS:
            arrays[model][metric] = np.asarray([float(index[k][metric]) for k in keys])
    if any(len(arrays[m][METRICS[0]]) != len(keys) for m in MODELS):
        raise ValueError("Os folds não estão alinhados entre modelos.")
    return arrays


def get_test_arrays(data: dict[str, Any]) -> dict[str, dict[str, np.ndarray]]:
    result: dict[str, dict[str, list[float]]] = {m: {metric: [] for metric in METRICS} for m in MODELS}
    for rep in data["repetitions"]:
        for model in MODELS:
            for metric in METRICS:
                result[model][metric].append(float(rep["holdout_test"]["models"][model][metric]))
    return {m: {k: np.asarray(v) for k, v in metrics.items()} for m, metrics in result.items()}


def composite_scores(arrays: dict[str, dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    """Score por observação (0–100): média dos ranks orientados das quatro métricas."""
    n_obs = len(arrays[MODELS[0]][METRICS[0]])
    ranks = {model: np.zeros(n_obs, dtype=float) for model in MODELS}
    for metric in METRICS:
        matrix = np.vstack([arrays[m][metric] for m in MODELS])
        if DIRECTIONS[metric] == "max":
            matrix = -matrix
        for i in range(n_obs):
            row_ranks = rankdata(matrix[:, i], method="average")  # 1 = melhor
            for j, model in enumerate(MODELS):
                ranks[model][i] += row_ranks[j]
    return {m: 100.0 * (1.0 - ((ranks[m] / len(METRICS)) - 1.0) / (len(MODELS) - 1.0)) for m in MODELS}


def holm_adjust(p_values: list[float]) -> list[float]:
    """Ajuste step-down de Holm, devolvendo valores-p ajustados na ordem original."""
    n = len(p_values)
    order = np.argsort(p_values)
    adjusted = np.empty(n, dtype=float)
    running = 0.0
    for rank, idx in enumerate(order):
        value = min(1.0, (n - rank) * p_values[idx])
        running = max(running, value)
        adjusted[idx] = running
    return adjusted.tolist()


def friedman_table(arrays: dict[str, dict[str, np.ndarray]], scores: dict[str, np.ndarray]) -> list[dict[str, Any]]:
    rows = []
    for metric in METRICS + ["composite"]:
        vals = [scores[m] for m in MODELS] if metric == "composite" else [arrays[m][metric] for m in MODELS]
        stat, p = friedmanchisquare(*vals)
        rows.append({"metric": metric, "statistic": float(stat), "p": float(p), "n": len(vals[0])})
    return rows


def pairwise_table(arrays: dict[str, dict[str, np.ndarray]], scores: dict[str, np.ndarray]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for metric in METRICS + ["composite"]:
        vals = scores if metric == "composite" else {m: arrays[m][metric] for m in MODELS}
        local: list[dict[str, Any]] = []
        for a, b in itertools.combinations(MODELS, 2):
            av, bv = vals[a], vals[b]
            # Differences are oriented so positive consistently favors the first model.
            direction = DIRECTIONS.get(metric, "max")
            dif = (av - bv) if direction == "max" else (bv - av)
            if np.allclose(dif, 0):
                stat, p = 0.0, 1.0
            else:
                test = wilcoxon(av, bv, alternative="two-sided", zero_method="wilcox", method="auto")
                stat, p = float(test.statistic), float(test.pvalue)
            local.append({"metric": metric, "model_a": a, "model_b": b,
                          "median_diff_a_favor": float(np.median(dif)),
                          "statistic": stat, "p_raw": p})
        adj = holm_adjust([r["p_raw"] for r in local])
        for row, p_adj in zip(local, adj):
            row["p_holm"] = p_adj
            rows.append(row)
    return rows


def mean_sd(values: np.ndarray, digits: int = 3) -> str:
    return f"{np.mean(values):.{digits}f} ± {np.std(values, ddof=1):.{digits}f}" if len(values) > 1 else f"{values[0]:.{digits}f}"


def metric_tables(cv: dict[str, dict[str, np.ndarray]], test: dict[str, dict[str, np.ndarray]], cv_comp: dict[str, np.ndarray], test_comp: dict[str, np.ndarray]) -> tuple[str, str]:
    lines_cv = ["| Modelo | R² | RMSE | MAPE (%) | MAE | Índice composto (0–100) |", "|---|---:|---:|---:|---:|---:|"]
    lines_test = ["| Modelo | R² | RMSE | MAPE (%) | MAE | Índice composto (0–100) |", "|---|---:|---:|---:|---:|---:|"]
    for model in MODELS:
        vals = [mean_sd(cv[model][m]) for m in METRICS]
        lines_cv.append(f"| {LABELS[model]} | " + " | ".join(vals) + f" | {mean_sd(cv_comp[model], 2)} |")
        vals = [mean_sd(test[model][m]) for m in METRICS]
        lines_test.append(f"| {LABELS[model]} | " + " | ".join(vals) + f" | {mean_sd(test_comp[model], 2)} |")
    return "\n".join(lines_cv), "\n".join(lines_test)


def make_figures(output: Path, cv: dict[str, dict[str, np.ndarray]], test: dict[str, dict[str, np.ndarray]], cv_comp: dict[str, np.ndarray], test_comp: dict[str, np.ndarray]) -> list[str]:
    output.mkdir(parents=True, exist_ok=True)
    colors = ["#315A7D", "#47A3A8", "#E09F3E", "#9B5DE5"]
    labels = [LABELS[m] for m in MODELS]

    fig, axes = plt.subplots(2, 2, figsize=(11, 7.2), constrained_layout=True)
    for ax, metric in zip(axes.flat, METRICS):
        means = [np.mean(cv[m][metric]) for m in MODELS]
        stds = [np.std(cv[m][metric], ddof=1) for m in MODELS]
        ax.bar(labels, means, yerr=stds, capsize=4, color=colors, edgecolor="white", linewidth=0.8)
        ax.set_title(METRIC_LABELS[metric], fontweight="bold")
        ax.set_ylabel("Média ± DP entre folds")
        ax.tick_params(axis="x", rotation=20)
        ax.grid(axis="y", alpha=0.25)
        ax.set_axisbelow(True)
    fig.suptitle("Desempenho na validação cruzada repetida (5 × 5 folds)", fontsize=14, fontweight="bold")
    fig.savefig(output / "cv_metricas.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), constrained_layout=True)
    for ax, source, title in [(axes[0], cv_comp, "Validação cruzada (25 folds)"), (axes[1], test_comp, "Holdout (5 repetições)")]:
        data = [source[m] for m in MODELS]
        bp = ax.boxplot(data, patch_artist=True, tick_labels=labels, showmeans=True)
        for patch, color in zip(bp["boxes"], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.78)
        ax.set_title(title, fontweight="bold")
        ax.set_ylabel("Índice composto (0–100; maior é melhor)")
        ax.tick_params(axis="x", rotation=20)
        ax.grid(axis="y", alpha=0.25)
        ax.set_axisbelow(True)
    fig.suptitle("Índice composto de desempenho", fontsize=14, fontweight="bold")
    fig.savefig(output / "indice_composto.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.4), constrained_layout=True)
    for ax, metric in zip(axes, ["r2", "rmse", "mape_percent"]):
        means = [np.mean(test[m][metric]) for m in MODELS]
        stds = [np.std(test[m][metric], ddof=1) for m in MODELS]
        ax.bar(labels, means, yerr=stds, capsize=4, color=colors, edgecolor="white")
        ax.set_title(METRIC_LABELS[metric], fontweight="bold")
        ax.set_ylabel("Média ± DP entre repetições")
        ax.tick_params(axis="x", rotation=25)
        ax.grid(axis="y", alpha=0.25)
        ax.set_axisbelow(True)
    fig.suptitle("Avaliação nos conjuntos holdout", fontsize=14, fontweight="bold")
    fig.savefig(output / "holdout_metricas.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    return ["figures/cv_metricas.png", "figures/indice_composto.png", "figures/holdout_metricas.png"]


def render_report(data: dict[str, Any], cv: dict[str, dict[str, np.ndarray]], test: dict[str, dict[str, np.ndarray]], cv_comp: dict[str, np.ndarray], test_comp: dict[str, np.ndarray], friedman: list[dict[str, Any]], pairs: list[dict[str, Any]], figure_links: list[str]) -> str:
    meta = data["metadata"]
    cv_table, test_table = metric_tables(cv, test, cv_comp, test_comp)
    f_lines = ["| Métrica | Friedman χ² | gl | p-valor | n pareado |", "|---|---:|---:|---:|---:|"]
    for row in friedman:
        label = "Índice composto" if row["metric"] == "composite" else METRIC_LABELS[row["metric"]]
        f_lines.append(f"| {label} | {row['statistic']:.3f} | 3 | {row['p']:.4g} | {row['n']} |")
    p_lines = ["| Métrica | Comparação | Diferença mediana* | p bruto | p Holm |", "|---|---|---:|---:|---:|"]
    for row in pairs:
        label = "Índice composto" if row["metric"] == "composite" else METRIC_LABELS[row["metric"]]
        p_lines.append(f"| {label} | {LABELS[row['model_a']]} vs. {LABELS[row['model_b']]} | {row['median_diff_a_favor']:.4f} | {row['p_raw']:.4g} | {row['p_holm']:.4g} |")
    cv_img, comp_img, test_img = figure_links
    cv_best = max(MODELS, key=lambda m: np.mean(cv_comp[m]))
    test_best = max(MODELS, key=lambda m: np.mean(test_comp[m]))
    n_folds = len(cv[MODELS[0]]["r2"])
    return f"""# Relatório de desempenho dos modelos de regressão

**Dataset:** {meta.get('dataset_name', '—')}  
**Alvo:** {meta.get('target', '—')}  
**Protocolo:** {meta.get('cv_strategy', '—')}; {meta.get('repeats', '—')} repetições com sementes distintas; holdout de {100 * float(meta.get('test_size', 0.25)):.0f}% gerado independentemente em cada repetição.  
**Data de geração dos resultados:** {meta.get('created_utc', '—')}  
**Versão do scikit-learn:** {meta.get('scikit_learn_version', '—')}

## Resumo executivo

Foram comparados quatro regressores. Na validação cruzada, **{LABELS[cv_best]}** obteve o maior índice composto médio ({np.mean(cv_comp[cv_best]):.2f}/100). No holdout repetido, **{LABELS[test_best]}** liderou o índice composto ({np.mean(test_comp[test_best]):.2f}/100). O índice agrega R², RMSE, MAPE e MAE com pesos iguais, por ranking dentro de cada partição. Os resultados holdout e CV são apresentados separadamente; não devem ser interpretados como uma única amostra independente.

## Métodos

O JSON de origem contém os resultados de validação cruzada 5-fold repetida cinco vezes. As métricas das partições de validação foram pareadas por repetição e fold ({n_folds} partições alinhadas por modelo). Os modelos avaliados foram regressão linear, KNN, SVR com kernel RBF e Random Forest. Para o teste holdout, foram usados os cinco resultados por modelo, um por semente/repetição.

As métricas são R² (maior é melhor), RMSE, MAPE e MAE (menores são melhores). RMSE e MAE estão na unidade de UCS; MAPE está em porcentagem. Os valores são reportados como média ± desvio-padrão amostral entre partições/folds no CV e entre repetições no holdout.

### Índice composto

Em cada partição, os quatro modelos são ranqueados separadamente para cada métrica (R² em ordem decrescente; RMSE, MAPE e MAE em ordem crescente). Empates recebem ranking médio. O índice é a média dos quatro rankings, linearmente reescalada para 0–100, em que 100 representa o melhor ranking médio e 0 o pior entre os modelos naquela partição. Cada métrica recebe peso igual; portanto, o índice é relativo ao conjunto de modelos comparados, não uma medida absoluta nem uma probabilidade de acerto.

### Inferência estatística

Foi aplicado o teste de Friedman para comparação global de múltiplos modelos nas partições pareadas. Como análise post-hoc, foram realizados testes de Wilcoxon pareados bilaterais para cada par de modelos; os valores-p foram ajustados pelo método de Holm separadamente dentro de cada métrica (incluindo o índice composto). Considera-se p ajustado < 0,05 estatisticamente significativo. A diferença mediana apresentada é orientada para que valores positivos favoreçam o primeiro modelo da comparação.

**Nota metodológica:** folds de validação cruzada repetida podem ser dependentes, pois os conjuntos de treino se sobrepõem. Assim, os testes baseados nos {n_folds} folds são exploratórios e seus valores-p podem ser otimistas; devem ser interpretados com cautela. O holdout contém apenas cinco repetições, limitando o poder de testes inferenciais. A comparação não substitui validação externa em uma amostra independente maior.

## Resultados de validação cruzada

{cv_table}

![Comparação de métricas na validação cruzada]({cv_img})

## Resultados nos conjuntos holdout

{test_table}

![Comparação de métricas no holdout]({test_img})

## Índice composto

![Distribuição do índice composto]({comp_img})

## Testes estatísticos globais

{chr(10).join(f_lines)}

## Comparações pareadas post-hoc

{chr(10).join(p_lines)}

*Diferença mediana na escala da métrica; direção orientada para favorecer o primeiro modelo. Para o índice composto, pontos são diferenças em pontos do índice.*

## Especificações e reprodutibilidade

As configurações dos estimadores e as sementes utilizadas constam no JSON de entrada (`model_specs` e `metadata.repeat_seeds`). A análise foi gerada diretamente dos registros detalhados no arquivo JSON, sem reajustar os modelos. As figuras são exportadas em PNG a 300 dpi para inclusão em manuscritos.

## Limitações e interpretação

O índice composto sintetiza os quatro indicadores sem assumir equivalência substantiva entre suas escalas, pois usa rankings em vez dos valores brutos. Seu resultado pode mudar ao incluir/remover modelos. MAPE é sensível a valores reais próximos de zero; neste conjunto os valores de UCS são positivos, mas essa propriedade deve ser revista ao aplicar o script a outros dados. A estratégia de teste repetido usa partições holdout distintas por semente, não um teste único mantido totalmente intocado entre todas as decisões analíticas.
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="results/run_models_results.json", help="JSON de entrada")
    parser.add_argument("--output-dir", default="reports/model_performance", help="Diretório dos artefatos")
    args = parser.parse_args()
    input_path = Path(args.input).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    data = load_json(input_path)
    cv = get_fold_arrays(data)
    test = get_test_arrays(data)
    cv_comp = composite_scores(cv)
    test_comp = composite_scores(test)
    friedman = friedman_table(cv, cv_comp)
    pairs = pairwise_table(cv, cv_comp)
    figures_dir = output_dir / "figures"
    # Caminhos relativos ao markdown para facilitar movimentar a pasta completa.
    figure_links = make_figures(figures_dir, cv, test, cv_comp, test_comp)
    report = render_report(data, cv, test, cv_comp, test_comp, friedman, pairs,
                           [f"figures/{Path(link).name}" for link in figure_links])
    report_path = output_dir / "relatorio_desempenho.md"
    report_path.write_text(report, encoding="utf-8")

    # Exporta tabelas e testes também em JSON para auditoria/reuso.
    analysis = {
        "input_json": str(input_path),
        "composite_definition": "Média dos ranks igualmente ponderados de R2, RMSE, MAPE e MAE em cada partição, escalonada para 0–100; maior é melhor.",
        "cv_composite_scores": {m: [float(x) for x in cv_comp[m]] for m in MODELS},
        "holdout_composite_scores": {m: [float(x) for x in test_comp[m]] for m in MODELS},
        "friedman_tests": friedman,
        "wilcoxon_pairwise_holm": pairs,
    }
    (output_dir / "analise_estatistica.json").write_text(json.dumps(analysis, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Relatório: {report_path}")
    print(f"Análise estatística: {output_dir / 'analise_estatistica.json'}")
    print(f"Figuras: {figures_dir}")
    print("\n" + report.split("## Resultados de validação cruzada\n", 1)[1].split("\n## Resultados nos conjuntos holdout", 1)[0])
    print("\n" + report.split("## Resultados nos conjuntos holdout\n", 1)[1].split("\n![Comparação", 1)[0])


if __name__ == "__main__":
    main()
