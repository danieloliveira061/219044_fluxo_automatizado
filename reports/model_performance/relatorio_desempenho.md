# Relatório de desempenho dos modelos de regressão

**Dataset:** Carbon Sequestration and Nutrient Accumulation in River-Dominated Tidal Marshes, Georgia  
**Alvo:** fraction_carbon  
**Protocolo:** KFold(n_splits=5, shuffle=True), aplicado somente ao treino; 5 repetições com sementes distintas; holdout de 25% gerado independentemente em cada repetição.  
**Data de geração dos resultados:** 2026-12-03T11:27:25.962542+00:00  
**Versão do scikit-learn:** 1.9.1

## Resumo executivo

Foram comparados quatro regressores. Na validação cruzada, **Random Forest** obteve o maior índice composto médio (90.00/100). No holdout repetido, **Random Forest** liderou o índice composto (88.33/100). O índice agrega R², RMSE, MAPE e MAE com pesos iguais, por ranking dentro de cada partição. Os resultados holdout e CV são apresentados separadamente; não devem ser interpretados como uma única amostra independente.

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
| Regressão linear | 0.913 ± 0.041 | 0.012 ± 0.003 | 19.098 ± 9.856 | 0.009 ± 0.002 | 71.00 ± 13.63 |
| KNN | 0.838 ± 0.053 | 0.017 ± 0.004 | 21.071 ± 4.826 | 0.012 ± 0.002 | 39.00 ± 10.13 |
| SVR (RBF) | -0.401 ± 0.253 | 0.050 ± 0.003 | 118.562 ± 34.897 | 0.043 ± 0.003 | 0.00 ± 0.00 |
| Random Forest | 0.935 ± 0.015 | 0.011 ± 0.002 | 13.114 ± 7.126 | 0.008 ± 0.001 | 90.00 ± 12.03 |

![Comparação de métricas na validação cruzada](figures/cv_metricas.png)

## Resultados nos conjuntos holdout

| Modelo | R² | RMSE | MAPE (%) | MAE | Índice composto (0–100) |
|---|---:|---:|---:|---:|---:|
| Regressão linear | 0.936 ± 0.012 | 0.011 ± 0.002 | 15.218 ± 4.717 | 0.008 ± 0.001 | 75.00 ± 8.33 |
| KNN | 0.879 ± 0.029 | 0.015 ± 0.003 | 17.720 ± 2.889 | 0.011 ± 0.001 | 36.67 ± 7.45 |
| SVR (RBF) | -0.349 ± 0.245 | 0.051 ± 0.002 | 116.312 ± 32.593 | 0.044 ± 0.002 | 0.00 ± 0.00 |
| Random Forest | 0.937 ± 0.015 | 0.011 ± 0.002 | 11.782 ± 5.531 | 0.008 ± 0.001 | 88.33 ± 11.18 |

![Comparação de métricas no holdout](figures/holdout_metricas.png)

## Índice composto

![Distribuição do índice composto](figures/indice_composto.png)

## Testes estatísticos globais

| Métrica | Friedman χ² | gl | p-valor | n pareado |
|---|---:|---:|---:|---:|
| R² | 62.856 | 3 | 1.442e-13 | 25 |
| RMSE | 62.856 | 3 | 1.442e-13 | 25 |
| MAPE (%) | 60.168 | 3 | 5.412e-13 | 25 |
| MAE | 71.832 | 3 | 1.729e-15 | 25 |
| Índice composto | 66.679 | 3 | 2.194e-14 | 25 |

## Comparações pareadas post-hoc

| Métrica | Comparação | Diferença mediana* | p bruto | p Holm |
|---|---|---:|---:|---:|
| R² | Regressão linear vs. KNN | 0.0999 | 3.278e-06 | 6.557e-06 |
| R² | Regressão linear vs. SVR (RBF) | 1.2548 | 5.96e-08 | 3.576e-07 |
| R² | Regressão linear vs. Random Forest | -0.0120 | 0.008069 | 0.008069 |
| R² | KNN vs. SVR (RBF) | 1.1942 | 5.96e-08 | 3.576e-07 |
| R² | KNN vs. Random Forest | -0.0922 | 1.192e-07 | 3.576e-07 |
| R² | SVR (RBF) vs. Random Forest | -1.2779 | 5.96e-08 | 3.576e-07 |
| RMSE | Regressão linear vs. KNN | 0.0055 | 1.49e-06 | 2.98e-06 |
| RMSE | Regressão linear vs. SVR (RBF) | 0.0370 | 5.96e-08 | 3.576e-07 |
| RMSE | Regressão linear vs. Random Forest | -0.0011 | 0.008069 | 0.008069 |
| RMSE | KNN vs. SVR (RBF) | 0.0324 | 5.96e-08 | 3.576e-07 |
| RMSE | KNN vs. Random Forest | -0.0058 | 1.192e-07 | 3.576e-07 |
| RMSE | SVR (RBF) vs. Random Forest | -0.0389 | 5.96e-08 | 3.576e-07 |
| MAPE (%) | Regressão linear vs. KNN | 5.1329 | 0.4108 | 0.4108 |
| MAPE (%) | Regressão linear vs. SVR (RBF) | 97.8645 | 5.96e-08 | 3.576e-07 |
| MAPE (%) | Regressão linear vs. Random Forest | -3.8892 | 1.192e-07 | 3.576e-07 |
| MAPE (%) | KNN vs. SVR (RBF) | 96.9984 | 5.96e-08 | 3.576e-07 |
| MAPE (%) | KNN vs. Random Forest | -9.4291 | 0.0001399 | 0.0002798 |
| MAPE (%) | SVR (RBF) vs. Random Forest | -102.9851 | 5.96e-08 | 3.576e-07 |
| MAE | Regressão linear vs. KNN | 0.0036 | 5.96e-08 | 3.576e-07 |
| MAE | Regressão linear vs. SVR (RBF) | 0.0349 | 5.96e-08 | 3.576e-07 |
| MAE | Regressão linear vs. Random Forest | -0.0010 | 5.388e-05 | 5.388e-05 |
| MAE | KNN vs. SVR (RBF) | 0.0308 | 5.96e-08 | 3.576e-07 |
| MAE | KNN vs. Random Forest | -0.0044 | 5.96e-08 | 3.576e-07 |
| MAE | SVR (RBF) vs. Random Forest | -0.0366 | 5.96e-08 | 3.576e-07 |
| Índice composto | Regressão linear vs. KNN | 33.3333 | 3.35e-05 | 6.699e-05 |
| Índice composto | Regressão linear vs. SVR (RBF) | 66.6667 | 1.035e-05 | 4.533e-05 |
| Índice composto | Regressão linear vs. Random Forest | -33.3333 | 0.0009792 | 0.0009792 |
| Índice composto | KNN vs. SVR (RBF) | 33.3333 | 5.485e-06 | 3.291e-05 |
| Índice composto | KNN vs. Random Forest | -50.0000 | 1.204e-05 | 4.533e-05 |
| Índice composto | SVR (RBF) vs. Random Forest | -91.6667 | 9.066e-06 | 4.533e-05 |

*Diferença mediana na escala da métrica; direção orientada para favorecer o primeiro modelo. Para o índice composto, pontos são diferenças em pontos do índice.*

## Especificações e reprodutibilidade

As configurações dos estimadores e as sementes utilizadas constam no JSON de entrada (`model_specs` e `metadata.repeat_seeds`). A análise foi gerada diretamente dos registros detalhados no arquivo JSON, sem reajustar os modelos. As figuras são exportadas em PNG a 300 dpi para inclusão em manuscritos.

## Limitações e interpretação

O índice composto sintetiza os quatro indicadores sem assumir equivalência substantiva entre suas escalas, pois usa rankings em vez dos valores brutos. Seu resultado pode mudar ao incluir/remover modelos. MAPE é sensível a valores reais próximos de zero; sua interpretação depende da distribuição do alvo e deve ser avaliada em cada aplicação. A estratégia de teste repetido usa partições holdout distintas por semente, não um teste único mantido totalmente intocado entre todas as decisões analíticas.
