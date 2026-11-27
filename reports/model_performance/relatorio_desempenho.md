# Relatório de desempenho dos modelos de regressão

**Dataset:** UCS Oil and Gas Well  
**Alvo:** UCS (Mpa)  
**Protocolo:** KFold(n_splits=5, shuffle=True), aplicado somente ao treino; 5 repetições com sementes distintas; holdout de 25% gerado independentemente em cada repetição.  
**Data de geração dos resultados:** 2026-11-27T14:13:28.281879+00:00  
**Versão do scikit-learn:** 1.9.1

## Resumo executivo

Foram comparados quatro regressores. Na validação cruzada, **Random Forest** obteve o maior índice composto médio (69.00/100). No holdout repetido, **Regressão linear** liderou o índice composto (80.00/100). O índice agrega R², RMSE, MAPE e MAE com pesos iguais, por ranking dentro de cada partição. Os resultados holdout e CV são apresentados separadamente; não devem ser interpretados como uma única amostra independente.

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
| Regressão linear | 0.731 ± 0.069 | 1.797 ± 0.178 | 5.181 ± 0.629 | 1.456 ± 0.161 | 66.67 ± 28.87 |
| KNN | 0.708 ± 0.075 | 1.879 ± 0.226 | 5.358 ± 0.734 | 1.496 ± 0.192 | 47.33 ± 35.25 |
| SVR (RBF) | 0.677 ± 0.071 | 1.984 ± 0.266 | 5.688 ± 0.768 | 1.594 ± 0.217 | 17.00 ± 16.58 |
| Random Forest | 0.745 ± 0.070 | 1.754 ± 0.252 | 5.050 ± 0.802 | 1.404 ± 0.207 | 69.00 ± 34.49 |

![Comparação de métricas na validação cruzada](figures/cv_metricas.png)

## Resultados nos conjuntos holdout

| Modelo | R² | RMSE | MAPE (%) | MAE | Índice composto (0–100) |
|---|---:|---:|---:|---:|---:|
| Regressão linear | 0.733 ± 0.069 | 1.823 ± 0.107 | 5.344 ± 0.258 | 1.504 ± 0.089 | 80.00 ± 17.28 |
| KNN | 0.717 ± 0.048 | 1.892 ± 0.110 | 5.526 ± 0.373 | 1.542 ± 0.114 | 33.33 ± 40.82 |
| SVR (RBF) | 0.707 ± 0.057 | 1.921 ± 0.069 | 5.405 ± 0.248 | 1.512 ± 0.061 | 36.67 ± 26.74 |
| Random Forest | 0.716 ± 0.065 | 1.884 ± 0.078 | 5.355 ± 0.263 | 1.509 ± 0.075 | 50.00 ± 28.26 |

![Comparação de métricas no holdout](figures/holdout_metricas.png)

## Índice composto

![Distribuição do índice composto](figures/indice_composto.png)

## Testes estatísticos globais

| Métrica | Friedman χ² | gl | p-valor | n pareado |
|---|---:|---:|---:|---:|
| R² | 22.296 | 3 | 5.66e-05 | 25 |
| RMSE | 22.296 | 3 | 5.66e-05 | 25 |
| MAPE (%) | 24.408 | 3 | 2.053e-05 | 25 |
| MAE | 25.560 | 3 | 1.179e-05 | 25 |
| Índice composto | 24.457 | 3 | 2.005e-05 | 25 |

## Comparações pareadas post-hoc

| Métrica | Comparação | Diferença mediana* | p bruto | p Holm |
|---|---|---:|---:|---:|
| R² | Regressão linear vs. KNN | 0.0234 | 0.04215 | 0.0843 |
| R² | Regressão linear vs. SVR (RBF) | 0.0543 | 1.83e-05 | 9.149e-05 |
| R² | Regressão linear vs. Random Forest | -0.0016 | 0.381 | 0.381 |
| R² | KNN vs. SVR (RBF) | 0.0241 | 0.01874 | 0.06389 |
| R² | KNN vs. Random Forest | -0.0445 | 0.01597 | 0.06389 |
| R² | SVR (RBF) vs. Random Forest | -0.0517 | 5.245e-06 | 3.147e-05 |
| RMSE | Regressão linear vs. KNN | 0.0736 | 0.04826 | 0.09652 |
| RMSE | Regressão linear vs. SVR (RBF) | 0.1484 | 1.83e-05 | 9.149e-05 |
| RMSE | Regressão linear vs. Random Forest | -0.0052 | 0.3957 | 0.3957 |
| RMSE | KNN vs. SVR (RBF) | 0.0831 | 0.006129 | 0.02452 |
| RMSE | KNN vs. Random Forest | -0.1349 | 0.01731 | 0.05194 |
| RMSE | SVR (RBF) vs. Random Forest | -0.1598 | 3.278e-06 | 1.967e-05 |
| MAPE (%) | Regressão linear vs. KNN | 0.2661 | 0.1199 | 0.2399 |
| MAPE (%) | Regressão linear vs. SVR (RBF) | 0.4897 | 1.234e-05 | 7.403e-05 |
| MAPE (%) | Regressão linear vs. Random Forest | -0.0916 | 0.4418 | 0.4418 |
| MAPE (%) | KNN vs. SVR (RBF) | 0.2788 | 0.002508 | 0.01003 |
| MAPE (%) | KNN vs. Random Forest | -0.3718 | 0.05507 | 0.1652 |
| MAPE (%) | SVR (RBF) vs. Random Forest | -0.5697 | 2.664e-05 | 0.0001332 |
| MAE | Regressão linear vs. KNN | 0.0722 | 0.22 | 0.297 |
| MAE | Regressão linear vs. SVR (RBF) | 0.1142 | 3.815e-05 | 0.0001907 |
| MAE | Regressão linear vs. Random Forest | -0.0276 | 0.1485 | 0.297 |
| MAE | KNN vs. SVR (RBF) | 0.0816 | 0.002255 | 0.009021 |
| MAE | KNN vs. Random Forest | -0.0928 | 0.03934 | 0.118 |
| MAE | SVR (RBF) vs. Random Forest | -0.1510 | 5.245e-06 | 3.147e-05 |
| Índice composto | Regressão linear vs. KNN | 33.3333 | 0.06099 | 0.183 |
| Índice composto | Regressão linear vs. SVR (RBF) | 58.3333 | 6.108e-05 | 0.0003665 |
| Índice composto | Regressão linear vs. Random Forest | -33.3333 | 0.9194 | 0.9194 |
| Índice composto | KNN vs. SVR (RBF) | 33.3333 | 0.002614 | 0.01045 |
| Índice composto | KNN vs. Random Forest | -41.6667 | 0.1124 | 0.2249 |
| Índice composto | SVR (RBF) vs. Random Forest | -66.6667 | 0.0001113 | 0.0005567 |

*Diferença mediana na escala da métrica; direção orientada para favorecer o primeiro modelo. Para o índice composto, pontos são diferenças em pontos do índice.*

## Especificações e reprodutibilidade

As configurações dos estimadores e as sementes utilizadas constam no JSON de entrada (`model_specs` e `metadata.repeat_seeds`). A análise foi gerada diretamente dos registros detalhados no arquivo JSON, sem reajustar os modelos. As figuras são exportadas em PNG a 300 dpi para inclusão em manuscritos.

## Limitações e interpretação

O índice composto sintetiza os quatro indicadores sem assumir equivalência substantiva entre suas escalas, pois usa rankings em vez dos valores brutos. Seu resultado pode mudar ao incluir/remover modelos. MAPE é sensível a valores reais próximos de zero; neste conjunto os valores de UCS são positivos, mas essa propriedade deve ser revista ao aplicar o script a outros dados. A estratégia de teste repetido usa partições holdout distintas por semente, não um teste único mantido totalmente intocado entre todas as decisões analíticas.
