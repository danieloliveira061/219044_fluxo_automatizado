# Relatório de desempenho dos modelos de regressão

**Dataset:** UCS Oil and Gas Well  
**Alvo:** UCS (Mpa)  
**Protocolo:** KFold(n_splits=5, shuffle=True), aplicado somente ao treino; 5 repetições com sementes distintas; holdout de 25% gerado independentemente em cada repetição.  
**Data de geração dos resultados:** 2026-12-01T11:17:43.307354+00:00  
**Versão do scikit-learn:** 1.9.1

## Resumo executivo

Foram comparados quatro regressores. Na validação cruzada, **Random Forest** obteve o maior índice composto médio (85.33/100). No holdout repetido, **Random Forest** liderou o índice composto (96.67/100). O índice agrega R², RMSE, MAPE e MAE com pesos iguais, por ranking dentro de cada partição. Os resultados holdout e CV são apresentados separadamente; não devem ser interpretados como uma única amostra independente.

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
| Regressão linear | 0.526 ± 0.088 | 3419.200 ± 352.982 | 8.237 ± 0.651 | 2542.567 ± 222.753 | 60.67 ± 22.25 |
| KNN | 0.508 ± 0.069 | 3492.414 ± 329.801 | 8.264 ± 0.648 | 2590.992 ± 203.658 | 54.00 ± 20.85 |
| SVR (RBF) | -0.016 ± 0.027 | 5037.477 ± 443.260 | 13.365 ± 1.261 | 3951.681 ± 338.732 | 0.00 ± 0.00 |
| Random Forest | 0.562 ± 0.082 | 3288.041 ± 370.097 | 7.915 ± 0.692 | 2448.089 ± 238.312 | 85.33 ± 18.83 |

![Comparação de métricas na validação cruzada](figures/cv_metricas.png)

## Resultados nos conjuntos holdout

| Modelo | R² | RMSE | MAPE (%) | MAE | Índice composto (0–100) |
|---|---:|---:|---:|---:|---:|
| Regressão linear | 0.563 ± 0.031 | 3191.010 ± 165.846 | 7.931 ± 0.282 | 2396.872 ± 112.104 | 56.67 ± 19.00 |
| KNN | 0.523 ± 0.068 | 3327.368 ± 283.148 | 7.930 ± 0.624 | 2424.537 ± 221.771 | 46.67 ± 13.94 |
| SVR (RBF) | -0.020 ± 0.014 | 4878.218 ± 187.549 | 13.479 ± 0.768 | 3837.568 ± 199.209 | 0.00 ± 0.00 |
| Random Forest | 0.606 ± 0.041 | 3024.886 ± 161.607 | 7.191 ± 0.305 | 2182.892 ± 99.702 | 96.67 ± 7.45 |

![Comparação de métricas no holdout](figures/holdout_metricas.png)

## Índice composto

![Distribuição do índice composto](figures/indice_composto.png)

## Testes estatísticos globais

| Métrica | Friedman χ² | gl | p-valor | n pareado |
|---|---:|---:|---:|---:|
| R² | 54.984 | 3 | 6.92e-12 | 25 |
| RMSE | 54.984 | 3 | 6.92e-12 | 25 |
| MAPE (%) | 49.368 | 3 | 1.089e-10 | 25 |
| MAE | 51.384 | 3 | 4.052e-11 | 25 |
| Índice composto | 54.653 | 3 | 8.143e-12 | 25 |

## Comparações pareadas post-hoc

| Métrica | Comparação | Diferença mediana* | p bruto | p Holm |
|---|---|---:|---:|---:|
| R² | Regressão linear vs. KNN | 0.0220 | 0.0802 | 0.0802 |
| R² | Regressão linear vs. SVR (RBF) | 0.5601 | 5.96e-08 | 3.576e-07 |
| R² | Regressão linear vs. Random Forest | -0.0412 | 0.003781 | 0.007562 |
| R² | KNN vs. SVR (RBF) | 0.5230 | 5.96e-08 | 3.576e-07 |
| R² | KNN vs. Random Forest | -0.0614 | 6.366e-05 | 0.000191 |
| R² | SVR (RBF) vs. Random Forest | -0.5823 | 5.96e-08 | 3.576e-07 |
| RMSE | Regressão linear vs. KNN | 82.7543 | 0.08514 | 0.08514 |
| RMSE | Regressão linear vs. SVR (RBF) | 1663.6223 | 5.96e-08 | 3.576e-07 |
| RMSE | Regressão linear vs. Random Forest | -142.0806 | 0.003781 | 0.007562 |
| RMSE | KNN vs. SVR (RBF) | 1560.8723 | 5.96e-08 | 3.576e-07 |
| RMSE | KNN vs. Random Forest | -198.8376 | 2.664e-05 | 7.993e-05 |
| RMSE | SVR (RBF) vs. Random Forest | -1729.0292 | 5.96e-08 | 3.576e-07 |
| MAPE (%) | Regressão linear vs. KNN | -0.1822 | 0.8949 | 0.8949 |
| MAPE (%) | Regressão linear vs. SVR (RBF) | 5.0001 | 5.96e-08 | 3.576e-07 |
| MAPE (%) | Regressão linear vs. Random Forest | -0.3814 | 0.01051 | 0.02102 |
| MAPE (%) | KNN vs. SVR (RBF) | 5.4544 | 5.96e-08 | 3.576e-07 |
| MAPE (%) | KNN vs. Random Forest | -0.3825 | 0.004605 | 0.01381 |
| MAPE (%) | SVR (RBF) vs. Random Forest | -5.4513 | 5.96e-08 | 3.576e-07 |
| MAE | Regressão linear vs. KNN | 43.7629 | 0.1817 | 0.1817 |
| MAE | Regressão linear vs. SVR (RBF) | 1407.2908 | 5.96e-08 | 3.576e-07 |
| MAE | Regressão linear vs. Random Forest | -150.8960 | 0.01597 | 0.03195 |
| MAE | KNN vs. SVR (RBF) | 1405.5453 | 5.96e-08 | 3.576e-07 |
| MAE | KNN vs. Random Forest | -122.9995 | 0.0003764 | 0.001129 |
| MAE | SVR (RBF) vs. Random Forest | -1542.5977 | 5.96e-08 | 3.576e-07 |
| Índice composto | Regressão linear vs. KNN | 0.0000 | 0.642 | 0.642 |
| Índice composto | Regressão linear vs. SVR (RBF) | 58.3333 | 1.127e-05 | 5.518e-05 |
| Índice composto | Regressão linear vs. Random Forest | -33.3333 | 0.004986 | 0.009972 |
| Índice composto | KNN vs. SVR (RBF) | 50.0000 | 1.07e-05 | 5.518e-05 |
| Índice composto | KNN vs. Random Forest | -50.0000 | 0.0004298 | 0.001289 |
| Índice composto | SVR (RBF) vs. Random Forest | -91.6667 | 9.197e-06 | 5.518e-05 |

*Diferença mediana na escala da métrica; direção orientada para favorecer o primeiro modelo. Para o índice composto, pontos são diferenças em pontos do índice.*

## Especificações e reprodutibilidade

As configurações dos estimadores e as sementes utilizadas constam no JSON de entrada (`model_specs` e `metadata.repeat_seeds`). A análise foi gerada diretamente dos registros detalhados no arquivo JSON, sem reajustar os modelos. As figuras são exportadas em PNG a 300 dpi para inclusão em manuscritos.

## Limitações e interpretação

O índice composto sintetiza os quatro indicadores sem assumir equivalência substantiva entre suas escalas, pois usa rankings em vez dos valores brutos. Seu resultado pode mudar ao incluir/remover modelos. MAPE é sensível a valores reais próximos de zero; neste conjunto os valores de UCS são positivos, mas essa propriedade deve ser revista ao aplicar o script a outros dados. A estratégia de teste repetido usa partições holdout distintas por semente, não um teste único mantido totalmente intocado entre todas as decisões analíticas.
