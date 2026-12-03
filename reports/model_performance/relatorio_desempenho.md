# Relatório de desempenho dos modelos de regressão

**Dataset:** UCS Oil and Gas Well  
**Alvo:** UCS (Mpa)  
**Protocolo:** KFold(n_splits=5, shuffle=True), aplicado somente ao treino; 5 repetições com sementes distintas; holdout de 25% gerado independentemente em cada repetição.  
**Data de geração dos resultados:** 2026-12-02T11:15:11.719587+00:00  
**Versão do scikit-learn:** 1.9.1

## Resumo executivo

Foram comparados quatro regressores. Na validação cruzada, **Random Forest** obteve o maior índice composto médio (98.67/100). No holdout repetido, **Random Forest** liderou o índice composto (100.00/100). O índice agrega R², RMSE, MAPE e MAE com pesos iguais, por ranking dentro de cada partição. Os resultados holdout e CV são apresentados separadamente; não devem ser interpretados como uma única amostra independente.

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
| Regressão linear | 0.237 ± 0.068 | 13.000 ± 2.067 | 155.928 ± 17.331 | 8.303 ± 0.654 | 4.00 ± 7.26 |
| KNN | 0.975 ± 0.011 | 2.336 ± 0.721 | 7.633 ± 0.696 | 0.997 ± 0.173 | 68.00 ± 3.94 |
| SVR (RBF) | 0.326 ± 0.099 | 12.384 ± 2.971 | 36.814 ± 6.773 | 4.698 ± 0.816 | 29.33 ± 7.26 |
| Random Forest | 0.984 ± 0.010 | 1.820 ± 0.713 | 6.238 ± 1.867 | 0.751 ± 0.161 | 98.67 ± 3.94 |

![Comparação de métricas na validação cruzada](figures/cv_metricas.png)

## Resultados nos conjuntos holdout

| Modelo | R² | RMSE | MAPE (%) | MAE | Índice composto (0–100) |
|---|---:|---:|---:|---:|---:|
| Regressão linear | 0.250 ± 0.062 | 11.917 ± 1.217 | 143.173 ± 10.592 | 7.633 ± 0.220 | 0.00 ± 0.00 |
| KNN | 0.983 ± 0.004 | 1.803 ± 0.178 | 6.513 ± 0.335 | 0.810 ± 0.097 | 66.67 ± 0.00 |
| SVR (RBF) | 0.409 ± 0.094 | 10.695 ± 2.264 | 30.683 ± 2.560 | 3.847 ± 0.522 | 33.33 ± 0.00 |
| Random Forest | 0.989 ± 0.006 | 1.365 ± 0.227 | 4.811 ± 0.422 | 0.600 ± 0.069 | 100.00 ± 0.00 |

![Comparação de métricas no holdout](figures/holdout_metricas.png)

## Índice composto

![Distribuição do índice composto](figures/indice_composto.png)

## Testes estatísticos globais

| Métrica | Friedman χ² | gl | p-valor | n pareado |
|---|---:|---:|---:|---:|
| R² | 68.376 | 3 | 9.505e-15 | 25 |
| RMSE | 68.376 | 3 | 9.505e-15 | 25 |
| MAPE (%) | 72.792 | 3 | 1.077e-15 | 25 |
| MAE | 75.000 | 3 | 3.623e-16 | 25 |
| Índice composto | 73.296 | 3 | 8.398e-16 | 25 |

## Comparações pareadas post-hoc

| Métrica | Comparação | Diferença mediana* | p bruto | p Holm |
|---|---|---:|---:|---:|
| R² | Regressão linear vs. KNN | -0.7219 | 5.96e-08 | 3.576e-07 |
| R² | Regressão linear vs. SVR (RBF) | -0.0447 | 0.005579 | 0.005579 |
| R² | Regressão linear vs. Random Forest | -0.7269 | 5.96e-08 | 3.576e-07 |
| R² | KNN vs. SVR (RBF) | 0.6590 | 5.96e-08 | 3.576e-07 |
| R² | KNN vs. Random Forest | -0.0087 | 1.192e-07 | 3.576e-07 |
| R² | SVR (RBF) vs. Random Forest | -0.6738 | 5.96e-08 | 3.576e-07 |
| RMSE | Regressão linear vs. KNN | -10.5083 | 5.96e-08 | 3.576e-07 |
| RMSE | Regressão linear vs. SVR (RBF) | -0.3964 | 0.009635 | 0.009635 |
| RMSE | Regressão linear vs. Random Forest | -11.1030 | 5.96e-08 | 3.576e-07 |
| RMSE | KNN vs. SVR (RBF) | 10.0969 | 5.96e-08 | 3.576e-07 |
| RMSE | KNN vs. Random Forest | -0.4612 | 1.192e-07 | 3.576e-07 |
| RMSE | SVR (RBF) vs. Random Forest | -10.7563 | 5.96e-08 | 3.576e-07 |
| MAPE (%) | Regressão linear vs. KNN | -147.7554 | 5.96e-08 | 3.576e-07 |
| MAPE (%) | Regressão linear vs. SVR (RBF) | -118.4199 | 5.96e-08 | 3.576e-07 |
| MAPE (%) | Regressão linear vs. Random Forest | -149.9723 | 5.96e-08 | 3.576e-07 |
| MAPE (%) | KNN vs. SVR (RBF) | 27.1393 | 5.96e-08 | 3.576e-07 |
| MAPE (%) | KNN vs. Random Forest | -1.7029 | 6.366e-05 | 6.366e-05 |
| MAPE (%) | SVR (RBF) vs. Random Forest | -29.0923 | 5.96e-08 | 3.576e-07 |
| MAE | Regressão linear vs. KNN | -7.4202 | 5.96e-08 | 3.576e-07 |
| MAE | Regressão linear vs. SVR (RBF) | -3.6326 | 5.96e-08 | 3.576e-07 |
| MAE | Regressão linear vs. Random Forest | -7.7177 | 5.96e-08 | 3.576e-07 |
| MAE | KNN vs. SVR (RBF) | 3.6690 | 5.96e-08 | 3.576e-07 |
| MAE | KNN vs. Random Forest | -0.2510 | 5.96e-08 | 3.576e-07 |
| MAE | SVR (RBF) vs. Random Forest | -3.9159 | 5.96e-08 | 3.576e-07 |
| Índice composto | Regressão linear vs. KNN | -66.6667 | 5.421e-06 | 2.668e-05 |
| Índice composto | Regressão linear vs. SVR (RBF) | -33.3333 | 1.307e-05 | 2.668e-05 |
| Índice composto | Regressão linear vs. Random Forest | -100.0000 | 5.336e-06 | 2.668e-05 |
| Índice composto | KNN vs. SVR (RBF) | 33.3333 | 5.336e-06 | 2.668e-05 |
| Índice composto | KNN vs. Random Forest | -33.3333 | 2.189e-06 | 1.313e-05 |
| Índice composto | SVR (RBF) vs. Random Forest | -66.6667 | 5.421e-06 | 2.668e-05 |

*Diferença mediana na escala da métrica; direção orientada para favorecer o primeiro modelo. Para o índice composto, pontos são diferenças em pontos do índice.*

## Especificações e reprodutibilidade

As configurações dos estimadores e as sementes utilizadas constam no JSON de entrada (`model_specs` e `metadata.repeat_seeds`). A análise foi gerada diretamente dos registros detalhados no arquivo JSON, sem reajustar os modelos. As figuras são exportadas em PNG a 300 dpi para inclusão em manuscritos.

## Limitações e interpretação

O índice composto sintetiza os quatro indicadores sem assumir equivalência substantiva entre suas escalas, pois usa rankings em vez dos valores brutos. Seu resultado pode mudar ao incluir/remover modelos. MAPE é sensível a valores reais próximos de zero; neste conjunto os valores de UCS são positivos, mas essa propriedade deve ser revista ao aplicar o script a outros dados. A estratégia de teste repetido usa partições holdout distintas por semente, não um teste único mantido totalmente intocado entre todas as decisões analíticas.
