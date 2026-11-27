# Processo diário de benchmark de modelos

Automação diária que busca um dataset tabular novo, adapta ao contrato do projeto, executa o protocolo de modelagem e entrega o relatório por e-mail.

## Fluxo

```text
1. Busca de datasets  ->  reports/daily/<stamp>/relatorio_busca_datasets.md
2. Seleção e adaptação ->  data/data.csv + read_data.py + data/dataset_metadata.json
3. Modelagem           ->  results/run_models_results.json
4. Relatório           ->  reports/daily/<stamp>/relatorio_desempenho.md + figuras
5. Empacotamento       ->  reports/daily/<stamp>.zip
6. E-mail              ->  danieloliveirasilva061@gmail.com
```

## Critérios de seleção do dataset

| Critério | Regra |
|---|---|
| Domínio | Dados tabulares estruturados (CSV/Parquet/XLSX) |
| Fonte | Exclui UCI Machine Learning Repository |
| Recência | Publicação ou atualização em 2023 ou depois |
| Amostras | Mais de 200 linhas válidas |
| Variáveis | Menos de 20 variáveis de entrada |
| Alvo | Coluna numérica contínua (o protocolo é de regressão) |
| Novidade | Sem uso documentado em estudos de IA/ML (busca pelo nome + "machine learning", "benchmark", "prediction") |
| Licença | Permite uso em pesquisa, com atribuição |

Se nenhum candidato atender a todos os critérios, o processo **não treina modelos**: gera o relatório de busca, envia o e-mail informando a ausência e encerra.

## Comandos

### 1. Adaptar o dataset

```bash
python3 automation/prepare_dataset.py \
  --csv raw/dataset.csv \
  --target "nome_da_coluna_alvo" \
  --features "var1,var2,var3" \
  --dataset-name "Nome legível do dataset" \
  --source-url "https://origem" \
  --license "CC BY 4.0" \
  --why "Por que estas variáveis e este alvo são os mais relevantes"
```

O script valida tipos, remove linhas com dados ausentes, descarta colunas constantes e regenera `read_data.py` mantendo a API consumida por `run_models.py`.

### 2. Executar modelagem e relatório

```bash
python3 automation/package_results.py --project-dir .
```

Executa `run_models.py` (4 modelos × 5-fold × 5 sementes), `report_performance.py` (tabelas, figuras, Friedman, Wilcoxon-Holm, índice composto) e organiza a execução em `reports/daily/<stamp>/` com um `.zip` pronto para anexo.

### 3. Enviar por e-mail

```bash
python3 automation/send_email.py \
  --to danieloliveirasilva061@gmail.com \
  --subject "Benchmark diário — <dataset> — <data>" \
  --body-file reports/daily/<stamp>/corpo_email.md \
  --attach reports/daily/<stamp>.zip \
  --attach reports/daily/<stamp>/relatorio_desempenho.md \
  --send
```

Sem `--send`, o script grava o `.eml` em `reports/daily/` para verificação. O envio usa a Gmail API pelo `gws`, que exige o conector Gmail autorizado na sessão.

## Artefatos por execução

| Arquivo | Conteúdo |
|---|---|
| `relatorio_busca_datasets.md` | Candidatos avaliados, critérios e justificativa da escolha |
| `relatorio_diario.md` | Relato do processo completo daquele dia |
| `relatorio_desempenho.md` | Relatório de desempenho no formato de artigo |
| `run_models_results.json` | Métricas por fold, previsões e sementes |
| `analise_estatistica.json` | Friedman, Wilcoxon-Holm e índice composto |
| `dataset_metadata.json` | Proveniência, licença e seleção de variáveis |
| `figures/*.png` | Figuras a 300 dpi |
| `<stamp>.zip` | Pacote com todos os artefatos |

## Reprodutibilidade

As sementes são geradas a partir de uma semente mestre (`--seed`, padrão 42), registradas em `metadata.repeat_seeds`. O ambiente reporta as versões de Python, NumPy e scikit-learn usadas.
