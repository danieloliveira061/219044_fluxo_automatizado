# Relatório de desempenho dos modelos de regressão

**Dataset:** Coastal wetland redox potential monitoring, Maryland (2022)  
**Alvo:** redox_mV_adj  
**Protocolo:** KFold(n_splits=5, shuffle=True), aplicado somente ao treino; 5 repetições com sementes distintas; holdout de 25% gerado independentemente em cada repetição.  
**Data de geração dos resultados:** 2026-12-04T11:15:23.720157+00:00  
**Versão do scikit-learn:** 1.9.1

## Resumo executivo

Foram comparados quatro regressores. Na validação cruzada, **Random Forest** obteve o maior índice composto médio (92.67/100). No holdout repetido, **Random Forest** liderou o índice composto (98.33/100). O índice agrega R², RMSE, MAPE e MAE com pesos iguais, por ranking dentro de cada partição. Os resultados holdout e CV são apresentados separadamente; não devem ser interpretados como uma única amostra independente.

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
| Regressão linear | 0.187 ± 0.050 | 107.128 ± 13.715 | 136.650 ± 60.774 | 52.733 ± 4.042 | 27.33 ± 6.14 |
| KNN | 0.730 ± 0.088 | 60.703 ± 10.385 | 112.263 ± 79.616 | 27.920 ± 2.046 | 71.33 ± 8.70 |
| SVR (RBF) | 0.048 ± 0.024 | 116.383 ± 17.703 | 192.635 ± 112.187 | 41.635 ± 5.350 | 8.67 ± 1.67 |
| Random Forest | 0.767 ± 0.150 | 54.720 ± 16.444 | 86.169 ± 76.681 | 18.193 ± 2.527 | 92.67 ± 9.10 |

![Comparação de métricas na validação cruzada](figures/cv_metricas.png)

## Resultados nos conjuntos holdout

| Modelo | R² | RMSE | MAPE (%) | MAE | Índice composto (0–100) |
|---|---:|---:|---:|---:|---:|
| Regressão linear | 0.222 ± 0.028 | 108.712 ± 9.170 | 176.742 ± 48.729 | 53.948 ± 2.022 | 30.00 ± 7.45 |
| KNN | 0.792 ± 0.026 | 55.977 ± 4.200 | 184.227 ± 70.612 | 28.134 ± 1.111 | 63.33 ± 4.56 |
| SVR (RBF) | 0.046 ± 0.013 | 120.598 ± 12.773 | 260.983 ± 74.923 | 42.832 ± 3.402 | 8.33 ± 0.00 |
| Random Forest | 0.864 ± 0.023 | 45.533 ± 6.576 | 117.008 ± 62.859 | 15.584 ± 1.048 | 98.33 ± 3.73 |

![Comparação de métricas no holdout](figures/holdout_metricas.png)

## Índice composto

![Distribuição do índice composto](figures/indice_composto.png)

## Testes estatísticos globais

| Métrica | Friedman χ² | gl | p-valor | n pareado |
|---|---:|---:|---:|---:|
| R² | 68.472 | 3 | 9.066e-15 | 25 |
| RMSE | 68.472 | 3 | 9.066e-15 | 25 |
| MAPE (%) | 59.160 | 3 | 8.886e-13 | 25 |
| MAE | 75.000 | 3 | 3.623e-16 | 25 |
| Índice composto | 72.407 | 3 | 1.302e-15 | 25 |

## Comparações pareadas post-hoc

| Métrica | Comparação | Diferença mediana* | p bruto | p Holm |
|---|---|---:|---:|---:|
| R² | Regressão linear vs. KNN | -0.5511 | 5.96e-08 | 3.576e-07 |
| R² | Regressão linear vs. SVR (RBF) | 0.1571 | 5.96e-08 | 3.576e-07 |
| R² | Regressão linear vs. Random Forest | -0.5885 | 5.96e-08 | 3.576e-07 |
| R² | KNN vs. SVR (RBF) | 0.7096 | 5.96e-08 | 3.576e-07 |
| R² | KNN vs. Random Forest | -0.0244 | 0.1199 | 0.1199 |
| R² | SVR (RBF) vs. Random Forest | -0.7395 | 5.96e-08 | 3.576e-07 |
| RMSE | Regressão linear vs. KNN | -43.2893 | 5.96e-08 | 3.576e-07 |
| RMSE | Regressão linear vs. SVR (RBF) | 8.9576 | 5.96e-08 | 3.576e-07 |
| RMSE | Regressão linear vs. Random Forest | -54.9727 | 5.96e-08 | 3.576e-07 |
| RMSE | KNN vs. SVR (RBF) | 51.7848 | 5.96e-08 | 3.576e-07 |
| RMSE | KNN vs. Random Forest | -3.4986 | 0.05507 | 0.05507 |
| RMSE | SVR (RBF) vs. Random Forest | -61.5366 | 5.96e-08 | 3.576e-07 |
| MAPE (%) | Regressão linear vs. KNN | -26.6395 | 0.02191 | 0.02191 |
| MAPE (%) | Regressão linear vs. SVR (RBF) | 23.8808 | 8.345e-07 | 3.338e-06 |
| MAPE (%) | Regressão linear vs. Random Forest | -60.1362 | 0.003781 | 0.007562 |
| MAPE (%) | KNN vs. SVR (RBF) | 67.2218 | 5.96e-08 | 3.576e-07 |
| MAPE (%) | KNN vs. Random Forest | -27.3338 | 0.002508 | 0.007524 |
| MAPE (%) | SVR (RBF) vs. Random Forest | -107.8519 | 5.96e-08 | 3.576e-07 |
| MAE | Regressão linear vs. KNN | -25.7689 | 5.96e-08 | 3.576e-07 |
| MAE | Regressão linear vs. SVR (RBF) | -10.9094 | 5.96e-08 | 3.576e-07 |
| MAE | Regressão linear vs. Random Forest | -34.8149 | 5.96e-08 | 3.576e-07 |
| MAE | KNN vs. SVR (RBF) | 13.1507 | 5.96e-08 | 3.576e-07 |
| MAE | KNN vs. Random Forest | -9.8203 | 5.96e-08 | 3.576e-07 |
| MAE | SVR (RBF) vs. Random Forest | -21.9699 | 5.96e-08 | 3.576e-07 |
| Índice composto | Regressão linear vs. KNN | -41.6667 | 9.224e-06 | 4.183e-05 |
| Índice composto | Regressão linear vs. SVR (RBF) | 16.6667 | 5.106e-06 | 3.063e-05 |
| Índice composto | Regressão linear vs. Random Forest | -66.6667 | 9.197e-06 | 4.183e-05 |
| Índice composto | KNN vs. SVR (RBF) | 58.3333 | 9.04e-06 | 4.183e-05 |
| Índice composto | KNN vs. Random Forest | -33.3333 | 0.0001212 | 0.0001212 |
| Índice composto | SVR (RBF) vs. Random Forest | -91.6667 | 8.366e-06 | 4.183e-05 |

*Diferença mediana na escala da métrica; direção orientada para favorecer o primeiro modelo. Para o índice composto, pontos são diferenças em pontos do índice.*

## Especificações e reprodutibilidade

As configurações dos estimadores e as sementes utilizadas constam no JSON de entrada (`model_specs` e `metadata.repeat_seeds`). A análise foi gerada diretamente dos registros detalhados no arquivo JSON, sem reajustar os modelos. As figuras são exportadas em PNG a 300 dpi para inclusão em manuscritos.

## Limitações e interpretação

O índice composto sintetiza os quatro indicadores sem assumir equivalência substantiva entre suas escalas, pois usa rankings em vez dos valores brutos. Seu resultado pode mudar ao incluir/remover modelos. MAPE é sensível a valores reais próximos de zero; sua interpretação depende da distribuição do alvo e deve ser avaliada em cada aplicação. A estratégia de teste repetido usa partições holdout distintas por semente, não um teste único mantido totalmente intocado entre todas as decisões analíticas.
