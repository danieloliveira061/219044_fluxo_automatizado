# Relatório de desempenho dos modelos de regressão

**Dataset:** Crescimento individual de caules em floresta de Santa Cruz (censos FERP2–FERP3)  
**Alvo:** dsh3_mean  
**Protocolo:** KFold(n_splits=5, shuffle=True), aplicado somente ao treino; 5 repetições com sementes distintas; holdout de 25% gerado independentemente em cada repetição.  
**Data de geração dos resultados:** 2026-12-06T11:33:16.262154+00:00  
**Versão do scikit-learn:** 1.9.1

## Resumo executivo

Foram comparados quatro regressores. Na validação cruzada, **Regressão linear** obteve o maior índice composto médio (84.67/100). No holdout repetido, **Regressão linear** liderou o índice composto (85.00/100). O índice agrega R², RMSE, MAPE e MAE com pesos iguais, por ranking dentro de cada partição. Os resultados holdout e CV são apresentados separadamente; não devem ser interpretados como uma única amostra independente.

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
| Regressão linear | 0.992 ± 0.001 | 17.517 ± 1.346 | 18.904 ± 0.377 | 9.518 ± 0.239 | 84.67 ± 5.20 |
| KNN | 0.983 ± 0.003 | 26.457 ± 2.600 | 25.164 ± 0.497 | 13.871 ± 0.388 | 33.33 ± 0.00 |
| SVR (RBF) | 0.612 ± 0.031 | 125.902 ± 8.767 | 35.716 ± 0.930 | 39.487 ± 1.828 | 0.00 ± 0.00 |
| Random Forest | 0.991 ± 0.002 | 19.120 ± 2.493 | 16.448 ± 0.351 | 9.385 ± 0.284 | 82.00 ± 5.20 |

![Comparação de métricas na validação cruzada](figures/cv_metricas.png)

## Resultados nos conjuntos holdout

| Modelo | R² | RMSE | MAPE (%) | MAE | Índice composto (0–100) |
|---|---:|---:|---:|---:|---:|
| Regressão linear | 0.993 ± 0.000 | 17.339 ± 0.888 | 18.842 ± 0.376 | 9.459 ± 0.170 | 85.00 ± 3.73 |
| KNN | 0.984 ± 0.002 | 26.566 ± 2.094 | 24.005 ± 0.529 | 13.301 ± 0.255 | 33.33 ± 0.00 |
| SVR (RBF) | 0.664 ± 0.019 | 120.491 ± 5.829 | 32.211 ± 0.727 | 35.285 ± 1.146 | 0.00 ± 0.00 |
| Random Forest | 0.991 ± 0.002 | 19.513 ± 2.407 | 16.312 ± 0.452 | 9.319 ± 0.121 | 81.67 ± 3.73 |

![Comparação de métricas no holdout](figures/holdout_metricas.png)

## Índice composto

![Distribuição do índice composto](figures/indice_composto.png)

## Testes estatísticos globais

| Métrica | Friedman χ² | gl | p-valor | n pareado |
|---|---:|---:|---:|---:|
| R² | 73.848 | 3 | 6.397e-16 | 25 |
| RMSE | 73.848 | 3 | 6.397e-16 | 25 |
| MAPE (%) | 75.000 | 3 | 3.623e-16 | 25 |
| MAE | 69.528 | 3 | 5.387e-15 | 25 |
| Índice composto | 73.060 | 3 | 9.435e-16 | 25 |

## Comparações pareadas post-hoc

| Métrica | Comparação | Diferença mediana* | p bruto | p Holm |
|---|---|---:|---:|---:|
| R² | Regressão linear vs. KNN | 0.0087 | 5.96e-08 | 3.576e-07 |
| R² | Regressão linear vs. SVR (RBF) | 0.3872 | 5.96e-08 | 3.576e-07 |
| R² | Regressão linear vs. Random Forest | 0.0007 | 1.192e-07 | 3.576e-07 |
| R² | KNN vs. SVR (RBF) | 0.3776 | 5.96e-08 | 3.576e-07 |
| R² | KNN vs. Random Forest | -0.0082 | 5.96e-08 | 3.576e-07 |
| R² | SVR (RBF) vs. Random Forest | -0.3867 | 5.96e-08 | 3.576e-07 |
| RMSE | Regressão linear vs. KNN | 8.4585 | 5.96e-08 | 3.576e-07 |
| RMSE | Regressão linear vs. SVR (RBF) | 107.6847 | 5.96e-08 | 3.576e-07 |
| RMSE | Regressão linear vs. Random Forest | 0.8920 | 1.192e-07 | 3.576e-07 |
| RMSE | KNN vs. SVR (RBF) | 99.5556 | 5.96e-08 | 3.576e-07 |
| RMSE | KNN vs. Random Forest | -7.0345 | 5.96e-08 | 3.576e-07 |
| RMSE | SVR (RBF) vs. Random Forest | -106.8237 | 5.96e-08 | 3.576e-07 |
| MAPE (%) | Regressão linear vs. KNN | 6.2444 | 5.96e-08 | 3.576e-07 |
| MAPE (%) | Regressão linear vs. SVR (RBF) | 16.8390 | 5.96e-08 | 3.576e-07 |
| MAPE (%) | Regressão linear vs. Random Forest | -2.3189 | 5.96e-08 | 3.576e-07 |
| MAPE (%) | KNN vs. SVR (RBF) | 10.7347 | 5.96e-08 | 3.576e-07 |
| MAPE (%) | KNN vs. Random Forest | -8.8621 | 5.96e-08 | 3.576e-07 |
| MAPE (%) | SVR (RBF) vs. Random Forest | -19.3663 | 5.96e-08 | 3.576e-07 |
| MAE | Regressão linear vs. KNN | 4.3206 | 5.96e-08 | 3.576e-07 |
| MAE | Regressão linear vs. SVR (RBF) | 30.2084 | 5.96e-08 | 3.576e-07 |
| MAE | Regressão linear vs. Random Forest | -0.1333 | 0.0003291 | 0.0003291 |
| MAE | KNN vs. SVR (RBF) | 25.5107 | 5.96e-08 | 3.576e-07 |
| MAE | KNN vs. Random Forest | -4.4518 | 5.96e-08 | 3.576e-07 |
| MAE | SVR (RBF) vs. Random Forest | -30.1390 | 5.96e-08 | 3.576e-07 |
| Índice composto | Regressão linear vs. KNN | 50.0000 | 4.526e-06 | 2.263e-05 |
| Índice composto | Regressão linear vs. SVR (RBF) | 83.3333 | 4.526e-06 | 2.263e-05 |
| Índice composto | Regressão linear vs. Random Forest | 0.0000 | 0.2059 | 0.2059 |
| Índice composto | KNN vs. SVR (RBF) | 33.3333 | 5.733e-07 | 3.44e-06 |
| Índice composto | KNN vs. Random Forest | -50.0000 | 4.526e-06 | 2.263e-05 |
| Índice composto | SVR (RBF) vs. Random Forest | -83.3333 | 4.526e-06 | 2.263e-05 |

*Diferença mediana na escala da métrica; direção orientada para favorecer o primeiro modelo. Para o índice composto, pontos são diferenças em pontos do índice.*

## Especificações e reprodutibilidade

As configurações dos estimadores e as sementes utilizadas constam no JSON de entrada (`model_specs` e `metadata.repeat_seeds`). A análise foi gerada diretamente dos registros detalhados no arquivo JSON, sem reajustar os modelos. As figuras são exportadas em PNG a 300 dpi para inclusão em manuscritos.

## Limitações e interpretação

O índice composto sintetiza os quatro indicadores sem assumir equivalência substantiva entre suas escalas, pois usa rankings em vez dos valores brutos. Seu resultado pode mudar ao incluir/remover modelos. MAPE é sensível a valores reais próximos de zero; sua interpretação depende da distribuição do alvo e deve ser avaliada em cada aplicação. A estratégia de teste repetido usa partições holdout distintas por semente, não um teste único mantido totalmente intocado entre todas as decisões analíticas.
