# Relatório de desempenho dos modelos de regressão

**Dataset:** UCS Oil and Gas Well  
**Alvo:** UCS (Mpa)  
**Protocolo:** KFold(n_splits=5, shuffle=True), aplicado somente ao treino; 5 repetições com sementes distintas; holdout de 25% gerado independentemente em cada repetição.  
**Data de geração dos resultados:** 2026-11-30T11:15:01.163084+00:00  
**Versão do scikit-learn:** 1.9.1

## Resumo executivo

Foram comparados quatro regressores. Na validação cruzada, **Random Forest** obteve o maior índice composto médio (96.00/100). No holdout repetido, **Random Forest** liderou o índice composto (100.00/100). O índice agrega R², RMSE, MAPE e MAE com pesos iguais, por ranking dentro de cada partição. Os resultados holdout e CV são apresentados separadamente; não devem ser interpretados como uma única amostra independente.

## Métodos

O JSON de origem contém os resultados de validação cruzada 5-fold repetida cinco vezes. As métricas das partições de validação foram pareadas por repetição e fold (25 partições alinhadas por modelo). Os modelos avaliados foram regressão linear, KNN, SVR com kernel RBF e Random Forest. Para o teste holdout, foram usados os cinco resultados por modelo, um por semente/repetição.

As métricas são R² (maior é melhor), RMSE, MAPE e MAE (menores são melhores). RMSE e MAE estão na unidade de UCS; MAPE está em porcentagem. Os valores são reportados como média ± desvio-padrão amostral entre partições/folds no CV e entre repetições no holdout.

### Índice composto

Em cada partição, os quatro modelos são ranqueados separadamente para cada métrica (R² em ordem decrescente; RMSE, MAPE e MAE em ordem crescente). Empates recebem ranking médio. O índice é a média dos quatro rankings, linearmente reescalada para 0–100, em que 100 representa o melhor ranking médio e 0 o pior entre os modelos naquela partição. Cada métrica recebe peso igual; portanto, o índice é relativo ao conjunto de modelos comparados, não uma medida absoluta nem uma probabilidade de acerto.

### Inferência estatística

Foi aplicado o teste de Friedman para comparação global de múltiplos modelos nas partições pareadas. Como análise post-hoc, foram realizados testes de Wilcoxon pareados bilaterais para cada par de modelos; os valores-p foram ajustados pelo método de Holm separadamente dentro de cada métrica (incluindo o índice composto). Considera-se p ajustado < 0,05 estatisticamente significativo. A diferença mediana apresentada é orientada para que valores positivos favoreçam o primeiro modelo da comparação.

**Nota metodológica:** folds de validação cruzada repetida podem ser dependentes, pois os conjuntos de treino se sobrepõem. Assim, os testes baseados nos 25 folds são exploratórios e seus valores-p podem ser otimistas; devem ser interpretados com cautela. O holdout contém apenas cinco repetições, limitando o poder de testes inferenciais. A comparação não substitui validação externa em uma amostra independente maior.

## Resultados de validação cruzada

| Modelo | R² | RMSE | MAPE (%) | MAE | Índice composto (0–100) |
|---|---:|---:|---:|---:|---:|
| Regressão linear | 0.560 ± 0.047 | 5.846 ± 0.647 | 4.579 ± 0.458 | 4.005 ± 0.294 | 6.00 ± 8.16 |
| KNN | 0.666 ± 0.048 | 5.079 ± 0.551 | 3.882 ± 0.380 | 3.411 ± 0.250 | 65.00 ± 11.02 |
| SVR (RBF) | 0.571 ± 0.056 | 5.784 ± 0.773 | 4.124 ± 0.490 | 3.470 ± 0.288 | 33.00 ± 14.33 |
| Random Forest | 0.710 ± 0.044 | 4.731 ± 0.481 | 3.612 ± 0.348 | 3.171 ± 0.224 | 96.00 ± 7.65 |

![Comparação de métricas na validação cruzada](figures/cv_metricas.png)

## Resultados nos conjuntos holdout

| Modelo | R² | RMSE | MAPE (%) | MAE | Índice composto (0–100) |
|---|---:|---:|---:|---:|---:|
| Regressão linear | 0.555 ± 0.040 | 6.231 ± 0.561 | 4.867 ± 0.384 | 4.212 ± 0.199 | 3.33 ± 7.45 |
| KNN | 0.670 ± 0.027 | 5.361 ± 0.290 | 4.071 ± 0.247 | 3.536 ± 0.142 | 63.33 ± 4.56 |
| SVR (RBF) | 0.566 ± 0.052 | 6.162 ± 0.719 | 4.406 ± 0.508 | 3.653 ± 0.291 | 33.33 ± 10.21 |
| Random Forest | 0.714 ± 0.047 | 4.985 ± 0.519 | 3.783 ± 0.323 | 3.275 ± 0.200 | 100.00 ± 0.00 |

![Comparação de métricas no holdout](figures/holdout_metricas.png)

## Índice composto

![Distribuição do índice composto](figures/indice_composto.png)

## Testes estatísticos globais

| Métrica | Friedman χ² | gl | p-valor | n pareado |
|---|---:|---:|---:|---:|
| R² | 61.464 | 3 | 2.86e-13 | 25 |
| RMSE | 61.464 | 3 | 2.86e-13 | 25 |
| MAPE (%) | 71.832 | 3 | 1.729e-15 | 25 |
| MAE | 64.152 | 3 | 7.616e-14 | 25 |
| Índice composto | 70.089 | 3 | 4.086e-15 | 25 |

## Comparações pareadas post-hoc

| Métrica | Comparação | Diferença mediana* | p bruto | p Holm |
|---|---|---:|---:|---:|
| R² | Regressão linear vs. KNN | -0.1028 | 5.96e-08 | 3.576e-07 |
| R² | Regressão linear vs. SVR (RBF) | -0.0159 | 0.2752 | 0.2752 |
| R² | Regressão linear vs. Random Forest | -0.1557 | 5.96e-08 | 3.576e-07 |
| R² | KNN vs. SVR (RBF) | 0.1094 | 2.98e-07 | 8.941e-07 |
| R² | KNN vs. Random Forest | -0.0491 | 1.234e-05 | 2.468e-05 |
| R² | SVR (RBF) vs. Random Forest | -0.1362 | 5.96e-08 | 3.576e-07 |
| RMSE | Regressão linear vs. KNN | -0.7603 | 5.96e-08 | 3.576e-07 |
| RMSE | Regressão linear vs. SVR (RBF) | -0.1112 | 0.3388 | 0.3388 |
| RMSE | Regressão linear vs. Random Forest | -1.1298 | 5.96e-08 | 3.576e-07 |
| RMSE | KNN vs. SVR (RBF) | 0.7924 | 1.788e-07 | 5.364e-07 |
| RMSE | KNN vs. Random Forest | -0.4239 | 1.234e-05 | 2.468e-05 |
| RMSE | SVR (RBF) vs. Random Forest | -1.0080 | 5.96e-08 | 3.576e-07 |
| MAPE (%) | Regressão linear vs. KNN | -0.6725 | 5.96e-08 | 3.576e-07 |
| MAPE (%) | Regressão linear vs. SVR (RBF) | -0.4375 | 5.96e-08 | 3.576e-07 |
| MAPE (%) | Regressão linear vs. Random Forest | -0.8903 | 5.96e-08 | 3.576e-07 |
| MAPE (%) | KNN vs. SVR (RBF) | 0.2253 | 6.366e-05 | 6.366e-05 |
| MAPE (%) | KNN vs. Random Forest | -0.2701 | 5.96e-08 | 3.576e-07 |
| MAPE (%) | SVR (RBF) vs. Random Forest | -0.5665 | 5.96e-08 | 3.576e-07 |
| MAE | Regressão linear vs. KNN | -0.6005 | 5.96e-08 | 3.576e-07 |
| MAE | Regressão linear vs. SVR (RBF) | -0.5185 | 5.96e-08 | 3.576e-07 |
| MAE | Regressão linear vs. Random Forest | -0.7825 | 5.96e-08 | 3.576e-07 |
| MAE | KNN vs. SVR (RBF) | 0.0516 | 0.1266 | 0.1266 |
| MAE | KNN vs. Random Forest | -0.2326 | 5.96e-08 | 3.576e-07 |
| MAE | SVR (RBF) vs. Random Forest | -0.3178 | 4.172e-07 | 8.345e-07 |
| Índice composto | Regressão linear vs. KNN | -58.3333 | 1.145e-05 | 5.723e-05 |
| Índice composto | Regressão linear vs. SVR (RBF) | -33.3333 | 0.0001645 | 0.0002854 |
| Índice composto | Regressão linear vs. Random Forest | -83.3333 | 8.116e-06 | 4.869e-05 |
| Índice composto | KNN vs. SVR (RBF) | 33.3333 | 0.0001427 | 0.0002854 |
| Índice composto | KNN vs. Random Forest | -33.3333 | 3.941e-05 | 0.0001182 |
| Índice composto | SVR (RBF) vs. Random Forest | -66.6667 | 1.146e-05 | 5.723e-05 |

*Diferença mediana na escala da métrica; direção orientada para favorecer o primeiro modelo. Para o índice composto, pontos são diferenças em pontos do índice.*

## Especificações e reprodutibilidade

As configurações dos estimadores e as sementes utilizadas constam no JSON de entrada (`model_specs` e `metadata.repeat_seeds`). A análise foi gerada diretamente dos registros detalhados no arquivo JSON, sem reajustar os modelos. As figuras são exportadas em PNG a 300 dpi para inclusão em manuscritos.

## Limitações e interpretação

O índice composto sintetiza os quatro indicadores sem assumir equivalência substantiva entre suas escalas, pois usa rankings em vez dos valores brutos. Seu resultado pode mudar ao incluir/remover modelos. MAPE é sensível a valores reais próximos de zero; neste conjunto os valores de UCS são positivos, mas essa propriedade deve ser revista ao aplicar o script a outros dados. A estratégia de teste repetido usa partições holdout distintas por semente, não um teste único mantido totalmente intocado entre todas as decisões analíticas.
