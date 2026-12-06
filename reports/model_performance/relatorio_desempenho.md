# Relatório de desempenho dos modelos de regressão

**Dataset:** Fungal genome size and ecological strategies (2023)  
**Alvo:** log10_GS  
**Protocolo:** KFold(n_splits=5, shuffle=True), aplicado somente ao treino; 5 repetições com sementes distintas; holdout de 25% gerado independentemente em cada repetição.  
**Data de geração dos resultados:** 2026-12-05T11:19:05.336802+00:00  
**Versão do scikit-learn:** 1.9.1

## Resumo executivo

Foram comparados quatro regressores. Na validação cruzada, **Random Forest** obteve o maior índice composto médio (68.00/100). No holdout repetido, **Regressão linear** liderou o índice composto (71.67/100). O índice agrega R², RMSE, MAPE e MAE com pesos iguais, por ranking dentro de cada partição. Os resultados holdout e CV são apresentados separadamente; não devem ser interpretados como uma única amostra independente.

## Métodos

O JSON de origem contém os resultados de validação cruzada 5-fold repetida cinco vezes. As métricas das partições de validação foram pareadas por repetição e fold (25 partições alinhadas por modelo). Os modelos avaliados foram regressão linear, KNN, SVR com kernel RBF e Random Forest. Para o teste holdout, foram usados os cinco resultados por modelo, um por semente/repetição.

As métricas são R² (maior é melhor), RMSE, MAPE e MAE (menores são melhores). RMSE e MAE estão na escala/unidade do alvo; MAPE está em porcentagem. Os valores são reportados como média ± desvio-padrão amostral entre partições/folds no CV e entre repetições no holdout.

### Índice composto

Em cada partição, os quatro modelos são ranqueados separadamente para cada métrica (R² em ordem decrescente; RMSE, MAPE e MAE em ordem crescente). Empates recebem ranking médio. O índice é a média dos quatro rankings, linearmente reescalada para 0–100, em que 100 representa o melhor ranking médio e 0 o pior entre os modelos naquela partição. Cada métrica recebe peso igual; portanto, o índice é relativo ao conjunto de modelos comparados, não uma medida absoluta nem uma probabilidade de acerto.

### Inferência estatística

Foi aplicado o teste de Friedman para comparação global de múltiplos modelos nas partições pareadas. Como análise post-hoc, foram realizados testes de Wilcoxon pareados bilaterais para cada par de modelos; os valores-p foram ajustados pelo método de Holm separadamente dentro de cada métrica (incluindo o índice composto). Considera-se p ajustado < 0,05 estatisticamente significativo. A diferença mediana apresentada é orientada para que valores positivos favoreçam o primeiro modelo da comparação.

**Nota metodológica:** folds de validação cruzada repetida podem ser dependentes, pois os conjuntos de treino se sobrepõem. Assim, os testes baseados nos 25 folds são exploratórios e seus valores-p podem ser otimistas; devem ser interpretados com cautela. O holdout contém apenas cinco repetições, limitando o poder de testes inferenciais. A comparação não substitui validação externa em uma amostra independente maior.

## Resultados de validação cruzada

| Modelo | R² | RMSE | MAPE (%) | MAE | Índice composto (0–100) |
|---|---:|---:|---:|---:|---:|
| Regressão linear | 0.231 ± 0.047 | 0.260 ± 0.018 | 12.896 ± 0.555 | 0.186 ± 0.010 | 59.67 ± 22.14 |
| KNN | 0.184 ± 0.077 | 0.267 ± 0.020 | 13.504 ± 0.961 | 0.195 ± 0.014 | 16.67 ± 22.69 |
| SVR (RBF) | 0.214 ± 0.048 | 0.263 ± 0.020 | 12.894 ± 0.612 | 0.184 ± 0.010 | 55.67 ± 25.99 |
| Random Forest | 0.232 ± 0.047 | 0.259 ± 0.018 | 12.888 ± 0.561 | 0.186 ± 0.010 | 68.00 ± 21.20 |

![Comparação de métricas na validação cruzada](figures/cv_metricas.png)

## Resultados nos conjuntos holdout

| Modelo | R² | RMSE | MAPE (%) | MAE | Índice composto (0–100) |
|---|---:|---:|---:|---:|---:|
| Regressão linear | 0.270 ± 0.029 | 0.260 ± 0.005 | 12.786 ± 0.319 | 0.187 ± 0.004 | 71.67 ± 17.28 |
| KNN | 0.208 ± 0.058 | 0.270 ± 0.006 | 13.433 ± 0.903 | 0.196 ± 0.019 | 11.67 ± 18.26 |
| SVR (RBF) | 0.256 ± 0.031 | 0.262 ± 0.007 | 12.746 ± 0.380 | 0.184 ± 0.004 | 65.00 ± 22.36 |
| Random Forest | 0.269 ± 0.030 | 0.260 ± 0.005 | 12.791 ± 0.321 | 0.187 ± 0.004 | 51.67 ± 21.57 |

![Comparação de métricas no holdout](figures/holdout_metricas.png)

## Índice composto

![Distribuição do índice composto](figures/indice_composto.png)

## Testes estatísticos globais

| Métrica | Friedman χ² | gl | p-valor | n pareado |
|---|---:|---:|---:|---:|
| R² | 27.336 | 3 | 5.006e-06 | 25 |
| RMSE | 27.336 | 3 | 5.006e-06 | 25 |
| MAPE (%) | 38.424 | 3 | 2.299e-08 | 25 |
| MAE | 39.672 | 3 | 1.25e-08 | 25 |
| Índice composto | 31.049 | 3 | 8.299e-07 | 25 |

## Comparações pareadas post-hoc

| Métrica | Comparação | Diferença mediana* | p bruto | p Holm |
|---|---|---:|---:|---:|
| R² | Regressão linear vs. KNN | 0.0271 | 8.166e-06 | 4.083e-05 |
| R² | Regressão linear vs. SVR (RBF) | 0.0148 | 0.000103 | 0.000309 |
| R² | Regressão linear vs. Random Forest | -0.0009 | 0.03934 | 0.07868 |
| R² | KNN vs. SVR (RBF) | -0.0164 | 0.07548 | 0.07868 |
| R² | KNN vs. Random Forest | -0.0283 | 6.557e-06 | 3.934e-05 |
| R² | SVR (RBF) vs. Random Forest | -0.0151 | 4.542e-05 | 0.0001817 |
| RMSE | Regressão linear vs. KNN | 0.0050 | 8.166e-06 | 4.083e-05 |
| RMSE | Regressão linear vs. SVR (RBF) | 0.0026 | 0.000103 | 0.000309 |
| RMSE | Regressão linear vs. Random Forest | -0.0001 | 0.05158 | 0.1032 |
| RMSE | KNN vs. SVR (RBF) | -0.0026 | 0.07548 | 0.1032 |
| RMSE | KNN vs. Random Forest | -0.0049 | 5.245e-06 | 3.147e-05 |
| RMSE | SVR (RBF) vs. Random Forest | -0.0023 | 3.815e-05 | 0.0001526 |
| MAPE (%) | Regressão linear vs. KNN | 0.2661 | 5.96e-07 | 2.98e-06 |
| MAPE (%) | Regressão linear vs. SVR (RBF) | -0.0060 | 0.874 | 1 |
| MAPE (%) | Regressão linear vs. Random Forest | -0.0056 | 0.1073 | 0.3219 |
| MAPE (%) | KNN vs. SVR (RBF) | -0.2654 | 5.96e-07 | 2.98e-06 |
| MAPE (%) | KNN vs. Random Forest | -0.2690 | 2.98e-07 | 1.788e-06 |
| MAPE (%) | SVR (RBF) vs. Random Forest | 0.0084 | 0.9158 | 1 |
| MAE | Regressão linear vs. KNN | 0.0068 | 7.498e-05 | 0.0002249 |
| MAE | Regressão linear vs. SVR (RBF) | -0.0025 | 5.96e-07 | 2.98e-06 |
| MAE | Regressão linear vs. Random Forest | -0.0001 | 0.09032 | 0.09032 |
| MAE | KNN vs. SVR (RBF) | -0.0083 | 4.172e-07 | 2.503e-06 |
| MAE | KNN vs. Random Forest | -0.0069 | 7.498e-05 | 0.0002249 |
| MAE | SVR (RBF) vs. Random Forest | 0.0022 | 8.345e-07 | 3.338e-06 |
| Índice composto | Regressão linear vs. KNN | 50.0000 | 0.0002928 | 0.001464 |
| Índice composto | Regressão linear vs. SVR (RBF) | 16.6667 | 0.5199 | 1 |
| Índice composto | Regressão linear vs. Random Forest | -33.3333 | 0.509 | 1 |
| Índice composto | KNN vs. SVR (RBF) | -41.6667 | 0.0007759 | 0.003103 |
| Índice composto | KNN vs. Random Forest | -50.0000 | 3.429e-05 | 0.0002058 |
| Índice composto | SVR (RBF) vs. Random Forest | -16.6667 | 0.1278 | 0.3833 |

*Diferença mediana na escala da métrica; direção orientada para favorecer o primeiro modelo. Para o índice composto, pontos são diferenças em pontos do índice.*

## Especificações e reprodutibilidade

As configurações dos estimadores e as sementes utilizadas constam no JSON de entrada (`model_specs` e `metadata.repeat_seeds`). A análise foi gerada diretamente dos registros detalhados no arquivo JSON, sem reajustar os modelos. As figuras são exportadas em PNG a 300 dpi para inclusão em manuscritos.

## Limitações e interpretação

O índice composto sintetiza os quatro indicadores sem assumir equivalência substantiva entre suas escalas, pois usa rankings em vez dos valores brutos. Seu resultado pode mudar ao incluir/remover modelos. MAPE é sensível a valores reais próximos de zero; sua interpretação depende da distribuição do alvo e deve ser avaliada em cada aplicação. A estratégia de teste repetido usa partições holdout distintas por semente, não um teste único mantido totalmente intocado entre todas as decisões analíticas.
