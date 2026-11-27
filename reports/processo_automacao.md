# Processo de automação diária: benchmark de modelos de ML

**Objetivo:** todos os dias, localizar um conjunto de dados tabular novo, adaptá-lo ao contrato do projeto, executar o protocolo comparativo de quatro modelos de regressão e entregar um relatório de desempenho por e-mail.

**Situação:** agendamento ativo, execução diária às 08:00 (America/Sao_Paulo).

**Repositório:** https://github.com/danieloliveira061/219044_fluxo_automatizado

## 1. Arquitetura da automação

O processo é executado por uma tarefa agendada do Manus que dispara a instrução operacional salva no agendamento. A instrução é autossuficiente: descreve o ambiente de trabalho, as etapas, os comandos e o destino do relatório. A cada execução, o agente parte de uma cópia atualizada do repositório, de modo que a automação sobrevive a reinicializações do ambiente.

```text
Agendamento diário (08:00)
        |
        v
Busca de datasets  ->  Seleção de 1 candidato  ->  Adaptação (prepare_dataset.py)
        |                                                    |
        v                                                    v
Relatório de busca                              read_data.py + data/data.csv
                                                             |
                                                             v
                                        package_results.py (run_models + report)
                                                             |
                                                             v
                                     Relatório diário + pacote .zip + e-mail
```

Cada execução grava seus artefatos em `reports/daily/<data_hora>/`, com um pacote `.zip` correspondente. Os artefatos de execução não são versionados; o dataset adaptado e o `read_data.py` gerado são, para preservar o histórico do que foi modelado.

## 2. Critérios de seleção dos datasets

| Critério | Regra aplicada |
|---|---|
| Fonte | Dados tabulares públicos; UCI Machine Learning Repository excluído |
| Recência | Publicação ou atualização em 2023 ou posterior |
| Amostras | Mais de 200 linhas válidas |
| Variáveis | Menos de 20 variáveis de entrada |
| Alvo | Variável numérica contínua, compatível com regressão |
| Novidade | Sem uso documentado em IA/ML, verificado por busca do nome do dataset associado a "machine learning", "benchmark", "prediction" e "regression" |
| Licença | Permite uso em pesquisa com atribuição |

São avaliados no mínimo cinco candidatos reais, registrados em tabela com URL, ano, dimensões, alvo, licença, evidência de novidade e motivo de inclusão ou exclusão. Apenas um é escolhido. Se nenhum atender ao conjunto completo de critérios, o processo não treina modelos: gera o relatório de busca, envia o e-mail informando a ausência e encerra.

## 3. Etapas executadas

### 3.1 Busca e triagem

Pesquisa em catálogos de dados, repositórios institucionais e portais de dados abertos. Cada candidato é verificado quanto a dimensões reais, tipo da variável-alvo e histórico de uso em aprendizado de máquina. O resultado é `relatorio_busca_datasets.md`.

### 3.2 Seleção de variáveis

Para o dataset escolhido, a seleção combina análise de correlação com o alvo e significado das variáveis. São definidas as variáveis de entrada e a variável de saída, com justificativa registrada em `dataset_metadata.json`.

### 3.3 Adaptação

O script `automation/prepare_dataset.py` valida a seleção, remove linhas com dados ausentes, descarta colunas constantes e grava `data/data.csv`, `data/dataset_metadata.json` e um `read_data.py` regenerado com a mesma interface consumida pelo restante do projeto.

### 3.4 Modelagem

`run_models.py` avalia quatro modelos — regressão linear, KNN, SVR com kernel RBF e Random Forest — em validação cruzada 5-fold repetida cinco vezes com sementes distintas, reportando R², RMSE, MAPE e MAE. Um conjunto holdout de 25% é reservado em cada repetição e nunca usado na validação cruzada.

### 3.5 Análise e relatório de desempenho

`report_performance.py` produz tabelas comparativas, três figuras em 300 dpi, teste de Friedman, comparações pareadas de Wilcoxon com correção de Holm e um índice composto (0–100) que agrega as quatro métricas com pesos iguais por ranking. O resultado é `relatorio_desempenho.md`, no formato adequado a um artigo.

### 3.6 Empacotamento e entrega

`automation/package_results.py` organiza a execução em `reports/daily/<stamp>/` e cria o `.zip`. O relatório diário consolida busca, escolha, protocolo, resultados e limitações. O envio é feito para **danieloliveirasilva061@gmail.com** com assunto `Benchmark diário — <dataset> — <data>` e anexos: pacote `.zip`, relatório diário, relatório de busca, relatório de desempenho e metadados do dataset.

## 4. Componentes entregues no repositório

| Arquivo | Função |
|---|---|
| `read_data.py` | Carregamento padronizado; regenerado a cada dataset |
| `run_models.py` | Protocolo de modelagem e métricas |
| `report_performance.py` | Análise estatística, figuras e relatório |
| `automation/prepare_dataset.py` | Adaptação de um CSV novo ao contrato do projeto |
| `automation/package_results.py` | Execução do protocolo, organização e empacotamento |
| `automation/send_email.py` | Composição e envio do e-mail com anexos |
| `automation/README.md` | Referência operacional do processo |

## 5. Configuração do agendamento

| Parâmetro | Valor |
|---|---|
| Título | Benchmark diário de modelos ML |
| Frequência | Diária, 08:00 |
| Fuso horário | America/Sao_Paulo |
| Modo | Reexecuta a tarefa atual, preservando o contexto |
| Conectores | GitHub e Gmail |
| Skills carregadas | deep-research, data-analysis, github-integration |
| Status | Ativo |

O agendamento pode ser pausado ou reativado nas configurações de tarefas agendadas. Como o limite é de um agendamento por tarefa, ajustes de horário ou de instrução são feitos por atualização, não por criação de um novo.

## 6. Validação realizada

O encadeamento técnico foi validado de ponta a ponta com o dataset já versionado (UCS Oil and Gas Well): adaptação, geração do `read_data.py`, execução dos quatro modelos em 5 × 5 folds, produção das figuras, análise estatística, relatório Markdown e empacotamento `.zip` (417 KB). O envio por e-mail depende da autorização do conector Gmail e é a única etapa que não pôde ser concluída no teste.

## 7. Limitações e cuidados

O critério de novidade é uma verificação por busca, não uma garantia de ineditismo absoluto: datasets podem ter uso não indexado. Folds de validação cruzada repetida compartilham dados de treino e produzem p-valores otimistas, o que o relatório explicita. MAPE é sensível a valores reais próximos de zero. O índice composto é relativo ao conjunto de modelos comparados e muda se o conjunto mudar. Por fim, a qualidade do resultado depende da adequação do dataset escolhido: um alvo com baixa relação com as entradas produzirá R² baixo, o que é um achado legítimo, não uma falha do protocolo.
