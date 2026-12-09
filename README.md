# NBA 2025-26 — New York Knicks × Phoenix Suns

Projetos da disciplina **Laboratório de Ciência de Dados** (UFAPE, 2026.2). Os relatórios são um único **sistema web em
Python + Flask + Jinja** que apresenta, para cada item dos enunciados, os resultados (tabelas e gráficos interativos) e a
interpretação textual. Não há relatório em PDF separado: todo o conteúdo analítico está dentro do sistema.

Todos os projetos usam a mesma base e a mesma aplicação. A página inicial lista os projetos, e o menu lateral agrupa as
seções por projeto.

| Projeto | Tema | Endereço |
|---|---|---|
| 1 | Análise exploratória e qualidade dos dados | `/projeto-1/` |
| 2 | Clustering (K-Means, hierárquico, DBSCAN, GMM, espectral) | `/projeto-2/` |
| 3 | Seleção de variáveis (feature selection) para qualquer time e alvo | `/projeto-3/` |

Times do grupo: **New York Knicks (NYK)** e **Phoenix Suns (PHX)**.

## Execução local (comando único)

Pré-requisito: Python 3.10 ou superior.

```bash
pip install -r requirements.txt && python app.py
```

Depois, abra <http://127.0.0.1:5000> no navegador. A aplicação funciona sem internet (a biblioteca de gráficos é servida
pela própria aplicação; apenas a fonte tipográfica vem do Google Fonts, com alternativa local automática).

Recomendado usar um ambiente virtual:

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt && python app.py
```

Testes automatizados (opcionais):

```bash
pip install pytest && python -m pytest
```

## Hospedagem (link público)

O repositório já inclui `render.yaml` e `Procfile`. No [Render](https://render.com): *New → Blueprint* (ou *Web Service*)
apontando para este repositório; o serviço usa `pip install -r requirements.txt` no build e
`gunicorn app:app` para iniciar. Qualquer plataforma compatível com `Procfile` (Railway, Heroku, Fly.io) também funciona.
A porta é lida da variável de ambiente `PORT`, e `/saude` responde um JSON de verificação (útil para monitores de
disponibilidade). O servidor usa um único processo com 4 threads (os resultados em cache são compartilhados e a memória
cabe no plano gratuito) e tempo limite de 300 s, porque o primeiro cálculo de algumas páginas é pesado em máquinas lentas.

## Projeto 1 · Análise exploratória

| Seção | Rota | Conteúdo |
|---|---|---|
| 0 · Visão geral | `/projeto-1/` | Números da base, resumo e roteiro |
| 1 · Estrutura e tratamento | `/projeto-1/base` | Linhas, colunas, tipos de dados, tamanho, tratamento da data, renomeação, conversão de categóricas (WL, MATCHUP), colunas excluídas para ML |
| 2 · Dicionário de dados | `/projeto-1/dicionario` | Significado, tipo, escala e unidade de cada coluna original e derivada |
| 3.1 · Valores especiais | `/projeto-1/qualidade/especiais` | Zeros, negativos, duplicados, valores fora de domínio e 22 regras de consistência |
| 3.2 · Valores ausentes | `/projeto-1/qualidade/ausentes` | Contagem por coluna, MCAR/MAR/MNAR, testes de Little, Jamshidian-Jalal, Listing-Schlittgen e regressão logística de Fairclough, com laboratório de simulação interativo |
| 3.3 · Outliers | `/projeto-1/qualidade/outliers` | Z-score, Z-score robusto, IQR/Boxplot, Grubbs, ECOD (por coluna) e ECOD, K-NN, LOF, DBSCAN (multivariados), com teoria |
| 4.1 · Medidas e gráficos | `/projeto-1/descritiva` | Média, mediana, moda, mín., máx., amplitude, desvio padrão, variância, Q1, Q3, outliers; boxplot completo; barras comparativas (valores brutos e z-score) |
| 4.2 · Assimetria | `/projeto-1/assimetria` | G1 (Fisher-Pearson ajustado), g1, Bowley, classificação, histograma + KDE + boxplot |
| 4.3 · Coeficiente de variação | `/projeto-1/cv` | CV amostral em %, validade, CV robusto, comparação com Poisson, quadro-resumo |
| 4.4 · IQR | `/projeto-1/iqr` | Q1, Q3, IQR, comparação com amplitude e desvio padrão, regra 1,5 × IQR e 3 × IQR, quadro-resumo |
| 5 · Síntese | `/projeto-1/sintese` | Conclusões, perfil dos times, decisões metodológicas e limitações |

Os endereços antigos (por exemplo, `/descritiva`) redirecionam para os novos.

## Projeto 2 · Clustering

| Seção | Rota | Conteúdo |
|---|---|---|
| 0 · Visão geral | `/projeto-2/` | Perguntas, conjuntos de dados, padronização e convenções |
| 1.1 · K-Means | `/projeto-2/parte-1/kmeans` | K-Means nos jogos de Knicks e Suns: K de 2 a 6, cards e destaques de cada cluster, justificativa de `n_clusters`, `init`, `n_init` e `random_state`, dispersão, boxplot, radar, histograma, evolução na temporada, quantidade por cluster, silhouette e comparação entre K = 2, 3 e 4 |
| 1.2 · Teoria do K-Means | `/projeto-2/parte-1/teoria` | Centroide, distância euclidiana, atribuição, recálculo, convergência, função de custo e inicialização, com animação passo a passo |
| 2.1 · Outros algoritmos | `/projeto-2/parte-2/algoritmos` | Tudo da Parte 1 com hierárquico, DBSCAN, GMM e espectral (dendrograma, k-distância, probabilidades do GMM) |
| 2.2 · Comparação | `/projeto-2/parte-2/comparacao` | Quadro de decisão com os cinco algoritmos: silhouette, Davies-Bouldin, Calinski-Harabasz, ARI e ranking |
| 2.3 · Teoria dos algoritmos | `/projeto-2/parte-2/teoria` | Básico e matemática dos cinco algoritmos e das métricas de validação |
| 3.1 · Todos os times | `/projeto-2/parte-3/times` | Os cinco algoritmos aplicados aos 30 times (perfil médio) ou a todos os jogos da liga (composição por time) |
| 3.2 · Comparação na liga | `/projeto-2/parte-3/comparacao` | Quadro de decisão na liga |
| 4 · Respostas | `/projeto-2/conclusao` | Respostas às seis perguntas do enunciado e configuração recomendada |

Decisões do Projeto 2:

- As sete variáveis são padronizadas em z-score antes de qualquer algoritmo (a distância euclidiana seria dominada pelos
  pontos).
- K-Means com `init="k-means++"`, `n_init=100` (com 10 ou 20 repetições algumas configurações ficaram em mínimos locais) e
  `random_state=42`.
- Hierárquico com ligação de Ward; GMM com covariância diagonal (estável com poucas observações); espectral com grafo
  de k ≈ √n vizinhos; DBSCAN com `min_samples` = 2 × dimensões e `eps` no joelho do gráfico k-distância.
- Escolha de K: maior silhouette entre K = 2, 3 e 4; empates técnicos (diferença < 0,01) favorecem o K maior, desde que
  nenhum cluster tenha menos de 5% das observações.
- Clusters numerados pela média de pontos (Cluster 1 = maior pontuação) e nomeados automaticamente pelos desvios do
  centroide em relação à média geral.

## Projeto 3 · Seleção de variáveis

Funciona para **qualquer um dos 30 times** e **qualquer uma das 20 estatísticas** como variável alvo.

| Seção | Rota | Conteúdo |
|---|---|---|
| 0 · Contextualização | `/projeto-3/` | Variável dependente × independentes, enquadramento sem vazamento, candidatas, técnicas e pipeline; seleção × redução de dimensionalidade (PCA) |
| 1 · Rankings | `/projeto-3/selecao` | Escolha de time, alvo, janela e métodos; ranking por método e híbrido, TOP 3/5/10 de cada técnica, seleção definitiva e validação fora da amostra |
| 2 · Critérios de cada técnica | `/projeto-3/metodos` | Tabela de critérios (como define TOP 1, TOP 5, TOP 10), resultado completo, fórmula, gráficos e limitações de cada técnica |
| 3 · Problemas e tratamento | `/projeto-3/diagnostico` | Multicolinearidade, redundância, vazamento, overfitting, irrelevantes, baixa variabilidade, outliers, ausentes, assimetria, instabilidade (bootstrap), escalas e viés de seleção |
| 4 · Comparação entre times | `/projeto-3/times` | TOP 5 híbrido dos 30 times para o mesmo alvo, variáveis gerais × específicas e semelhança (Jaccard) |
| 5 · Relatório técnico | `/projeto-3/relatorio` | Critérios matemáticos, resultados, decisões e limitações |

Técnicas (um módulo independente cada, em `nba_analysis/projects/feature_selection/methods/`): correlação de Pearson,
correlação de Spearman, teste de significância (valor-p na regressão múltipla + eliminação backward), VIF, informação
mútua, importância do Random Forest, importância por permutação (técnica extra escolhida pelo grupo), LASSO e o ranking
híbrido (posição média nos métodos escolhidos).

Decisões do Projeto 3:

- **Enquadramento padrão "próximo jogo":** as variáveis independentes são médias dos jogos *anteriores* do time (janela
  de 1, 3, 5 ou 10 jogos, ou a temporada até o jogo) mais contexto conhecido antes da partida (mando, descanso, aproveitamento
  do time e do adversário, quanto o adversário costuma ceder do alvo). Nada do jogo-alvo entra nas variáveis, o que elimina
  o vazamento de dados. O modo "mesmo jogo" existe para análise explicativa e remove as identidades exatas do box score.
- **Antes dos rankings:** saem variáveis com vazamento, com o mesmo valor em ≥ 95% dos jogos e as que são combinação linear
  exata de outras (por exemplo, REB = OREB + DREB), ficando a mais relacionada ao alvo.
- **Seleção definitiva:** percorre o ranking híbrido aceitando apenas variáveis com |r| < 0,80 em relação às já escolhidas
  e VIF ≤ 5.
- **Validação temporal:** permutação, LASSO e a comparação final treinam em jogos anteriores e testam nos seguintes.
- Para os 30 times de uma vez (seção 4), o ranking híbrido usa um perfil rápido, sem a importância por permutação. Esse
  cálculo leva cerca de 15 s numa máquina de 4 núcleos e estouraria o tempo limite de um servidor pequeno, então os
  resultados de todas as combinações de alvo, enquadramento e janela vêm pré-calculados em
  `data/cache/feature_selection_cross_team.json`. Depois de alterar os métodos, regenere com
  `python -m nba_analysis.projects.feature_selection.precompute` (cerca de 30 min).

## Estrutura do código

```
app.py                         # ponto de entrada (Flask)
data/                          # CSV fornecido
nba_analysis/
  __init__.py                  # create_app: registra o núcleo e os blueprints dos projetos
  core.py                      # página inicial, /saude, plotly.js local e redirecionamentos antigos
  config.py                    # times, variáveis, rótulos e parâmetros comuns
  data.py, dictionary.py       # leitura e tratamento da base, dicionário de dados
  stats.py                     # medidas descritivas (compartilhadas)
  formatting.py, plotting.py   # formatação no padrão brasileiro e estilo comum dos gráficos
  projects/
    __init__.py                # lista de projetos exibidos na interface
    base.py                    # Project / NavGroup: metadados e menu de cada projeto
    exploratory/               # Projeto 1: rotas, qualidade, ausentes, outliers, gráficos e textos
    clustering/                # Projeto 2: conjuntos, algoritmos, perfis, avaliação, gráficos e textos
    feature_selection/         # Projeto 3: tabelas por time/alvo, pré-tratamento, seleção, gráficos e textos
      methods/                 # uma técnica de seleção por módulo (pearson.py, lasso.py, hybrid.py…)
  templates/
    base.html, home.html       # layout comum e página inicial
    exploratory/, clustering/, feature_selection/  # páginas de cada projeto
  static/                      # CSS e JS
tests/                         # testes automatizados
```

**Para adicionar um novo projeto:** crie `nba_analysis/projects/<nome>/` com um blueprint e um `PROJECT` (número, título,
descrição e menu), coloque os templates em `templates/<nome>/` e inclua o projeto na lista de
`nba_analysis/projects/__init__.py`. Ele aparece automaticamente na página inicial e no menu lateral.
