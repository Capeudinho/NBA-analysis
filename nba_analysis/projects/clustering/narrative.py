"""Data-driven interpretation texts for the clustering project (user-facing, in Portuguese)."""

import numpy as np

from ... import config
from ...formatting import integer, number, percent
from .algorithms import ALGORITHMS, COVARIANCES, KMEANS_N_INIT, LINKAGES, REQUIRED_K
from .datasets import DATASETS
from .evaluation import MAX_NOISE_SHARE, MIN_CLUSTER_SHARE, SILHOUETTE_TOLERANCE, silhouette_level
from .profiling import cluster_name


def _join(items):
    items = list(items)
    if not items:
        return ""
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " e " + items[-1]


def _inline(label):
    """Algorithm labels inside a sentence: 'Agrupamento hierárquico' -> 'agrupamento hierárquico'."""
    return label[0].lower() + label[1:] if label.split()[0] in ("Agrupamento", "Clustering") else label


def _strong(text):
    return f"<strong>{text}</strong>"


def _var(variable):
    return config.ANALYSIS_VARIABLES[variable]["label"].lower()


# ----------------------------------------------------------------------------
# Parameter justification (the "JUSTIFICAR" item of the assignment)
# ----------------------------------------------------------------------------

def params_justification(result, n_init_study=None, recommendation=None):
    p = result.params
    n = result.n
    d = len(result.variables)
    algorithm = result.algorithm
    rows = []
    if algorithm == "kmeans":
        study = ""
        if n_init_study:
            values = "; ".join(f"n_init = {r['n_init']}: {number(r['inertia'])}" for r in n_init_study)
            study = f" Inércia obtida neste conjunto: {values}."
        rows = [
            ("n_clusters", str(p["n_clusters"]),
             "Número de grupos escolhido pelo usuário (K = 2 a 6). A recomendação do relatório vem do silhouette na "
             "seção de comparação" + (f" (K = {recommendation['k']} para este conjunto)." if recommendation else ".")),
            ("init", "k-means++",
             "Escolhe o 1º centroide ao acaso e os seguintes com probabilidade proporcional ao quadrado da distância ao "
             "centroide mais próximo já escolhido. Os centroides iniciais ficam espalhados, o que acelera a convergência e "
             "reduz a chance de mínimos locais ruins em relação a init = random."),
            ("n_init", str(p["n_init"]),
             f"O algoritmo é executado {KMEANS_N_INIT} vezes com inicializações diferentes e fica a solução de menor inércia. "
             "Testamos 10, 20, 50 e 100: com poucas repetições algumas configurações ficaram presas em mínimos locais, e "
             "o custo de 100 repetições é de frações de segundo nesta base." + study),
            ("random_state", str(p["random_state"]),
             "Fixa a semente do gerador aleatório: a mesma entrada produz sempre os mesmos clusters, tornando o relatório "
             "reprodutível (o mesmo valor é usado em todo o projeto)."),
        ]
    elif algorithm == "hierarchical":
        rows = [
            ("n_clusters", str(p["n_clusters"]), "Altura em que o dendrograma é cortado para produzir K grupos."),
            ("linkage", p["linkage"], LINKAGES[p["linkage"]] + ". Ward é o padrão porque, a cada fusão, minimiza o "
             "aumento da soma dos quadrados intra-cluster — o mesmo critério do K-Means —, gerando grupos compactos e de "
             "tamanhos parecidos; as ligações simples e média tendem a formar um grupo gigante e grupos unitários."),
            ("metric", "euclidiana", "Obrigatória para o método de Ward e a mesma distância usada nos demais algoritmos."),
            ("init / n_init / random_state", "não se aplicam", "O algoritmo aglomerativo é determinístico: parte de cada "
             "observação isolada e funde sempre o par mais próximo, sem inicialização aleatória."),
        ]
    elif algorithm == "dbscan":
        rows = [
            ("eps", number(p["eps"]),
             ("Escolhido automaticamente no 'joelho' do gráfico k-distância (ponto de maior curvatura)."
              if p.get("eps_auto") else "Valor escolhido pelo usuário.")
             + " É o raio da vizinhança: pontos a menos de eps são considerados vizinhos."),
            ("min_samples", str(p["min_samples"]),
             (f"Regra prática: 2 × dimensões (2 × {d} = {2 * d}), limitada a ~10% das observações em bases pequenas "
              f"(n = {n})." if p.get("min_samples_auto") else "Valor escolhido pelo usuário.")
             + " Mínimo de vizinhos para um ponto ser núcleo de um grupo denso."),
            ("n_clusters", "emergente", "DBSCAN não recebe K: o número de grupos resulta da densidade dos dados. Para a "
             "comparação K = 2, 3, 4, buscamos as combinações de eps e min_samples que geram exatamente esses valores."),
            ("init / random_state", "não se aplicam", "O resultado é determinístico (exceto a ordem de pontos de borda)."),
        ]
    elif algorithm == "gmm":
        rows = [
            ("n_components", str(p["n_components"]), "Número de componentes gaussianos (clusters)."),
            ("covariance_type", p["covariance_type"], COVARIANCES[p["covariance_type"]] + ". O padrão diagonal equilibra "
             f"flexibilidade e número de parâmetros: com {n} observações e {d} variáveis, a covariância completa exige "
             f"{d * (d + 1) // 2} parâmetros por componente e fica instável."),
            ("init_params / n_init", f"k-means / {p['n_init']}", "Cada execução começa de uma partição do K-Means e o EM "
             "é repetido 10 vezes, mantendo a de maior verossimilhança (o EM também converge para máximos locais)."),
            ("random_state", str(p["random_state"]), "Reprodutibilidade, como nos demais algoritmos."),
        ]
    elif algorithm == "spectral":
        rows = [
            ("n_clusters", str(p["n_clusters"]), "Número de grupos procurados no espaço espectral."),
            ("affinity", f"vizinhos mais próximos (k = {p['n_neighbors']})", "Grafo de similaridade em que cada ponto se "
             f"liga aos seus k ≈ √n vizinhos ({p['n_neighbors']} para n = {n}). Com o kernel gaussiano padrão (gamma = 1) "
             "em 7 dimensões as similaridades ficam quase todas nulas."),
            ("assign_labels", "cluster_qr", "Extrai os grupos dos autovetores por decomposição QR: determinístico, sem a "
             "aleatoriedade de rodar K-Means no espaço espectral."),
            ("random_state", str(p["random_state"]), "Fixa a inicialização do solucionador de autovetores (reprodutibilidade)."),
        ]
    return [{"param": a, "value": b, "reason": c} for a, b, c in rows]


# ----------------------------------------------------------------------------
# Interpretation of one partition
# ----------------------------------------------------------------------------

def result_interpretation(result, rows, names):
    dataset = DATASETS[result.dataset_key]
    units = dataset.unit_plural
    clusters = [r for r in rows if r["cluster"] >= 0]
    texts = []
    if result.n_clusters < 2:
        noise = next((r for r in rows if r["cluster"] < 0), None)
        texts.append(
            f"<strong>Um único grupo denso.</strong> Com eps = {number(result.params.get('eps', 0))} e min_samples = "
            f"{result.params.get('min_samples')}, o DBSCAN encontrou {result.n_clusters} grupo e classificou "
            f"{noise['n'] if noise else 0} {units} como ruído. Isso significa que os dados formam uma nuvem contínua, sem "
            "regiões densas separadas por vazios — e o DBSCAN passa a funcionar como detector de anomalias: os pontos de "
            "ruído são os casos atípicos. Reduza o eps ou o min_samples para tentar separar subgrupos."
        )
        return texts
    level = silhouette_level(result.silhouette)
    texts.append(
        f"<strong>Qualidade da partição.</strong> O silhouette médio é {number(result.silhouette, 3)} — "
        f"{level} segundo Kaufman e Rousseeuw (&gt; 0,70 forte; 0,50–0,70 razoável; 0,25–0,50 fraca). Valores baixos "
        f"são esperados aqui: as estatísticas de {units} variam de forma contínua, então os clusters são cortes de uma "
        "nuvem única, e não grupos naturalmente isolados. Eles continuam úteis para <em>resumir perfis</em>, mas as "
        "fronteiras entre eles são difusas."
    )
    biggest = max(clusters, key=lambda r: r["n"])
    smallest = min(clusters, key=lambda r: r["n"])
    texts.append(
        f"<strong>Tamanhos.</strong> O maior grupo é o {cluster_name(biggest['cluster'])} ({biggest['n']} {units}, "
        f"{percent(biggest['share'])}) e o menor, o {cluster_name(smallest['cluster'])} ({smallest['n']}, "
        f"{percent(smallest['share'])})."
        + (f" O DBSCAN deixou {result.noise} {units} como ruído." if result.noise else "")
    )
    profile_parts = []
    for row in clusters:
        info = names[row["cluster"]]
        profile_parts.append(f"{_strong(cluster_name(row['cluster']))} — {info['title'].lower()}: {info['description'][0].lower() + info['description'][1:]}")
    texts.append("<strong>Perfis.</strong> " + " ".join(profile_parts))
    if result.dataset_key == "group_games":
        parts = []
        for row in clusters:
            counts = row["team_counts"]
            total = sum(counts.values())
            share = {team: counts[team] / total * 100 for team in config.TEAM_CODES}
            parts.append(
                f"{cluster_name(row['cluster'])}: {percent(share['NYK'], 0)} Knicks / {percent(share['PHX'], 0)} Suns"
            )
        texts.append(
            "<strong>Knicks × Suns.</strong> Composição de cada cluster — " + "; ".join(parts) + ". Como os dois times "
            "aparecem em todos os grupos, os clusters descrevem <em>tipos de jogo</em> que ambos produzem, e não os times "
            "em si; diferenças nas proporções mostram em qual perfil cada time passa mais tempo."
        )
    if dataset.is_team_level:
        parts = [f"{cluster_name(r['cluster'])}: {', '.join(r['teams'])}" for r in clusters]
        texts.append("<strong>Times em cada grupo.</strong> " + "; ".join(parts) + ".")
    ordered = sorted(clusters, key=lambda r: -r["win_rate"])
    gap = ordered[0]["win_rate"] - ordered[-1]["win_rate"]
    kind = "aproveitamento médio dos times" if dataset.is_team_level else "percentual de vitórias"
    texts.append(
        f"<strong>Fazem sentido no basquete?</strong> O {kind} vai de {percent(ordered[0]['win_rate'], 1)} no "
        f"{cluster_name(ordered[0]['cluster'])} a {percent(ordered[-1]['win_rate'], 1)} no "
        f"{cluster_name(ordered[-1]['cluster'])} (diferença de {number(gap, 1)} pontos percentuais). "
        + ("A variável resultado não entrou no agrupamento; mesmo assim os clusters separam bem vitórias de derrotas, o que "
           "indica que capturam diferenças reais de desempenho." if gap >= 15 else
           "A separação de resultados é modesta: os clusters refletem mais o estilo (ritmo, faltas, bola de 3) do que a "
           "eficiência, que define quem vence.")
    )
    return texts


# ----------------------------------------------------------------------------
# K comparison and the chosen configuration
# ----------------------------------------------------------------------------

def k_conclusion(rows, recommendation, algorithm, dataset_key):
    units = DATASETS[dataset_key].unit_plural
    label = ALGORITHMS[algorithm].short
    required = [r for r in rows if r["required"]]
    if not recommendation:
        return [f"Não foi possível calcular o silhouette para K = 2, 3 e 4 com o {label} neste conjunto."]
    listing = "; ".join(f"K = {r['k']}: {number(r['silhouette'], 3)}" for r in required)
    texts = [
        f"<strong>Silhouette por K ({label}).</strong> {listing}. "
        + ("O silhouette cai à medida que K aumenta" if required[0]["silhouette"] >= required[-1]["silhouette"] else
           "O silhouette não cai de forma monótona com K")
        + f": o melhor valor fica na faixa \"{silhouette_level(recommendation['best_silhouette'])}\", ou seja, os {units} "
        "não formam grupos bem separados."
    ]
    chosen = next(r for r in rows if r["k"] == recommendation["k"])
    sizes = ", ".join(str(s) for s in chosen["sizes"])
    reason = (
        f"tem o maior silhouette entre K = 2, 3 e 4 ({number(recommendation['silhouette'], 3)})"
        if recommendation["k"] == recommendation["best_k"] else
        f"fica a menos de {number(SILHOUETTE_TOLERANCE)} do melhor valor (K = {recommendation['best_k']}, "
        f"{number(recommendation['best_silhouette'], 3)}) — diferença desprezível — e oferece perfis mais detalhados"
    )
    texts.append(
        f"<strong>Configuração escolhida: K = {recommendation['k']}.</strong> Ela {reason}, com clusters de tamanhos "
        f"{sizes} (todos acima de {integer(MIN_CLUSTER_SHARE)}% das observações). Critério do grupo: maior silhouette "
        f"entre K = 2, 3 e 4; empates técnicos (&lt; {number(SILHOUETTE_TOLERANCE)}) favorecem o K maior, desde que nenhum "
        "cluster fique minúsculo."
    )
    if recommendation["k"] == 2:
        texts.append(
            "Com K = 2, a separação é essencialmente entre produção alta e baixa. Para descrever estilos de jogo (bola de 3, "
            "jogo físico, defesa), K = 3 ou 4 é mais informativo, ao custo de fronteiras ainda menos nítidas — use o seletor "
            "de K para comparar os perfis."
        )
    if algorithm == "kmeans":
        texts.append(
            "O gráfico do cotovelo reforça a leitura: a inércia diminui sempre com K (mais centroides sempre aproximam melhor "
            "os pontos), mas sem um 'cotovelo' nítido, sinal típico de dados sem agrupamentos naturais."
        )
    if algorithm == "gmm":
        best_bic = min(rows, key=lambda r: r["bic"])
        texts.append(f"Pelo BIC, que penaliza a complexidade, o melhor número de componentes é K = {best_bic['k']}.")
    return texts


def dbscan_k_conclusion(best_by_k, units):
    texts = []
    found = {k: v for k, v in best_by_k.items() if v}
    if not found:
        return [f"Nenhuma combinação de eps e min_samples gerou 2, 3 ou 4 clusters com menos de 50% de ruído: os {units} "
                "formam uma única região densa."]
    parts = []
    for k, best in found.items():
        parts.append(
            f"K = {k}: eps = {number(best['eps'])}, min_samples = {best['min_samples']}, silhouette = "
            f"{number(best['silhouette'], 3)}, tamanhos {best['sizes']} e {number(best['noise'], 1)}% de ruído"
        )
    texts.append("<strong>DBSCAN e K.</strong> Melhores configurações encontradas — " + "; ".join(parts) + ".")
    texts.append(
        "Em todos os casos há um grupo dominante e grupos minúsculos de poucas observações: o DBSCAN não encontra vários "
        "perfis densos, e um silhouette eventualmente alto vem justamente desses microgrupos isolados. A configuração "
        "recomendada para o DBSCAN é a automática (um grupo + ruído), usada como <em>detector de jogos atípicos</em>, e não "
        "para segmentar perfis."
    )
    return texts


# ----------------------------------------------------------------------------
# Comparison between algorithms
# ----------------------------------------------------------------------------

def comparison_conclusion(comparison, ranking, dataset_key, k):
    units = DATASETS[dataset_key].unit_plural
    rows = [r for r in comparison["rows"] if r["silhouette"] == r["silhouette"]]
    texts = []
    if rows:
        best = max(rows, key=lambda r: r["silhouette"])
        worst = min(rows, key=lambda r: r["silhouette"])
        texts.append(
            f"<strong>No mesmo K = {k}.</strong> O maior silhouette é do {_inline(best['label'])} ({number(best['silhouette'], 3)}) e "
            f"o menor, do {_inline(worst['label'])} ({number(worst['silhouette'], 3)}). Davies-Bouldin e Calinski-Harabasz apontam na "
            "mesma direção na maioria dos casos. As diferenças são pequenas, coerentes com uma nuvem de pontos sem grupos "
            "naturais: todos os algoritmos estão cortando um contínuo."
        )
    dbscan = next(r for r in comparison["rows"] if r["algorithm"] == "dbscan")
    texts.append(
        f"<strong>DBSCAN.</strong> Com os parâmetros automáticos, formou {dbscan['n_clusters']} "
        f"{'grupo' if dbscan['n_clusters'] == 1 else 'grupos'} e marcou "
        f"{number(dbscan['noise_share'], 1)}% dos {units} como ruído — o comportamento esperado de um método de densidade "
        "quando não há regiões densas separadas. Ele é o mais útil para apontar casos atípicos, não para segmentar perfis."
    )
    ari = comparison["ari"]
    pairs = [(a, b, ari[a][b]) for a in ari for b in ari if a < b and "dbscan" not in (a, b)]
    if pairs:
        most = max(pairs, key=lambda x: x[2])
        least = min(pairs, key=lambda x: x[2])
        texts.append(
            f"<strong>Concordância.</strong> As partições mais parecidas são {ALGORITHMS[most[0]].short} × "
            f"{ALGORITHMS[most[1]].short} (ARI = {number(most[2])}); as mais diferentes, {ALGORITHMS[least[0]].short} × "
            f"{ALGORITHMS[least[1]].short} (ARI = {number(least[2])}). ARI moderado significa que os algoritmos concordam "
            "no núcleo dos perfis, mas divergem nas observações de fronteira."
        )
    valid = [r for r in ranking if not r["degenerate"]]
    if valid:
        top = valid[0]
        texts.append(
            f"<strong>Recomendação para decisão.</strong> Entre todas as combinações algoritmo × K comparáveis (sem "
            f"cluster abaixo de {integer(MIN_CLUSTER_SHARE)}% das observações e, no DBSCAN, sem mais de "
            f"{integer(MAX_NOISE_SHARE)}% de ruído excluído do cálculo), a melhor é "
            f"{_strong(_inline(top['label']) + ' com K = ' + str(top['k']))} (silhouette {number(top['silhouette'], 3)}). Na prática, o "
            "K-Means é a escolha mais equilibrada: silhouette entre os melhores, centroides diretamente interpretáveis como "
            "'jogo típico' de cada perfil, resultado reprodutível e custo baixo. O GMM é a alternativa quando interessa a "
            "probabilidade de pertencimento; o hierárquico, quando se quer ver a estrutura aninhada (dendrograma)."
        )
    return texts


def comparison_table_notes():
    return (
        "Silhouette (−1 a 1, maior é melhor): coesão versus separação. Davies-Bouldin (≥ 0, menor é melhor): razão média "
        "entre dispersão interna e distância entre clusters. Calinski-Harabasz (maior é melhor): razão entre a variância "
        "entre clusters e a variância interna. ARI com o K-Means: concordância de partições corrigida pelo acaso."
    )


# ----------------------------------------------------------------------------
# Answers to the guiding questions
# ----------------------------------------------------------------------------

def answers(context):
    """context: values computed in the route (team clustering, correlations, quadrants...)."""
    texts = {}
    team_rows = context["team_rows"]
    team_names = context["team_names"]
    groups = "; ".join(
        f"{_strong(cluster_name(r['cluster']))} — {team_names[r['cluster']]['title'].lower()}: {', '.join(r['teams'])}"
        for r in team_rows if r["cluster"] >= 0
    )
    nyk = next(r["cluster"] for r in team_rows if "NYK" in r.get("teams", []))
    phx = next(r["cluster"] for r in team_rows if "PHX" in r.get("teams", []))
    same = nyk == phx
    texts["similar"] = [
        f"Agrupando os 30 times pelo perfil médio (K-Means, K = {context['team_k']}, escolhido pelo silhouette), os grupos "
        f"de equipes semelhantes são: {groups}.",
        f"Os times do grupo ficaram {'no mesmo cluster' if same else 'em clusters diferentes'}: Knicks no "
        f"{cluster_name(nyk)} e Suns no {cluster_name(phx)}. "
        + ("Ou seja, no conjunto da temporada eles têm perfis estatísticos parecidos." if same else
           "Ou seja, seus perfis estatísticos de temporada são distintos."),
        f"Isso é coerente com a Parte 1 (K-Means nos jogos, K = {context['group_k']}): "
        f"{percent(context['group_top_share']['NYK'], 1)} dos jogos dos Knicks e "
        f"{percent(context['group_top_share']['PHX'], 1)} dos jogos dos Suns caíram no cluster de maior pontuação.",
    ]
    off_rows = context["offense_rows"]
    off_names = context["offense_names"]
    texts["offense"] = [
        f"Repetindo o agrupamento só com as variáveis ofensivas (pontos, assistências e cestas de 3; K = "
        f"{context['offense_k']}), surgem grupos de equipes ofensivamente semelhantes: "
        + "; ".join(
            f"{_strong(cluster_name(r['cluster']))} — {off_names[r['cluster']]['title'].lower()}: {', '.join(r['teams'])}"
            for r in off_rows if r["cluster"] >= 0
        ) + ".",
        "O silhouette desse agrupamento ofensivo é " + number(context["offense_silhouette"], 3)
        + (", maior que o das 7 variáveis — com menos dimensões, os perfis ofensivos se separam melhor."
           if context["offense_silhouette"] > context["team_silhouette"] else
           ", semelhante ao das 7 variáveis."),
    ]
    corr = context["correlations"]
    texts["points_assists"] = [
        f"Sim, mas de forma moderada e dependente do nível de análise. Jogo a jogo, a correlação entre pontos e assistências é "
        f"r = {number(corr['group_games'])} nos jogos de Knicks e Suns e r = {number(corr['league_games'])} na liga: em jogos "
        "com muitos pontos há mais cestas e, portanto, mais assistências.",
        f"Entre times (médias da temporada), a correlação é r = {number(corr['league_teams'])}: "
        + ("ter ataque forte não implica jogar mais coletivamente — há times que pontuam muito com jogadas individuais e "
           "lances livres." if corr["league_teams"] < 0.5 else "os times que mais pontuam também são os que mais distribuem a bola."),
    ]
    rebounders = context["rebounders"]
    texts["rebounds"] = [
        ("Critério: rebotes pelo menos 0,5 desvio-padrão acima da média dos 30 times e pontuação que não se destaca "
         "(menos de 0,5 desvio-padrão acima da média). Atendem: "
         + _join(f"{_strong(t['team_name'])} ({number(t['rebounds'])} reb, {number(t['points'])} pts)" for t in rebounders)
         + f". Para comparação, a média da liga é {number(context['league_rebounds'])} rebotes e "
         f"{number(context['league_points'])} pontos por jogo.")
        if rebounders else "Nenhum time combina rebotes de destaque com pontuação comum.",
        "No gráfico de quadrantes, esses times estão bem à direita da linha média de rebotes, mas perto (ou abaixo) da linha "
        "de pontos: o volume de rebotes não se converte em uma pontuação de destaque. "
        + (f"O {cluster_name(context['rebound_cluster'])} do agrupamento dos times reúne justamente o perfil "
           "\"domínio dos rebotes\"." if context.get("rebound_cluster") is not None else ""),
    ]
    archetypes = context["archetypes"]
    texts["archetypes"] = [
        "Sim. Pela nomeação automática dos centroides (desvios em relação à média geral), os perfis encontrados foram: "
        + "; ".join(f"{_strong(name)} ({count})" for name, count in archetypes.items()) + ".",
        f"Características atípicas: o DBSCAN marcou {context['dbscan_noise']} times como ruído "
        f"({_join(context['dbscan_noise_teams']) or 'nenhum'}) — equipes cujo perfil não se parece com nenhum grupo denso.",
    ]
    win = context["team_win_by_cluster"]
    texts["sense"] = [
        "Em parte. Os agrupamentos são coerentes com o basquete: perfis ofensivos reúnem jogos com mais pontos, assistências "
        "e bolas de 3, e os jogos de baixa produção concentram derrotas. "
        + f"Nos jogos de Knicks e Suns (K-Means, K = {context['group_k']}), o percentual de vitórias por cluster vai de "
        f"{percent(context['group_win_min'], 1)} a {percent(context['group_win_max'], 1)}.",
        "Entre os times, o aproveitamento médio por cluster é " + "; ".join(
            f"{cluster_name(c)}: {percent(v, 1)}" for c, v in win.items()
        ) + ". A variável que mais se relaciona com vitórias é "
        + f"{_var(context['top_win_var'])} (r = {number(context['top_win_corr'])}).",
        "Por outro lado, os silhouettes baixos (≈ 0,1–0,2) mostram que não existem grupos naturalmente separados: os clusters "
        "são uma forma útil de resumir estilos, não categorias rígidas. Estatísticas de contagem dependem do ritmo de jogo "
        "(número de posses), e um time rápido pode parecer 'ofensivo' só por ter mais posses — uma limitação a tratar com "
        "estatísticas por 100 posses em análises futuras.",
    ]
    return texts


def general_conclusion(group_rec, team_rec, ranking_group, ranking_team):
    best_group = next((r for r in ranking_group if not r["degenerate"]), None)
    best_team = next((r for r in ranking_team if not r["degenerate"]), None)
    def tie(rec):
        if rec["k"] == rec["best_k"]:
            return ""
        return (f", empate técnico com K = {rec['best_k']} ({number(rec['best_silhouette'], 3)}), resolvido a favor do K "
                "mais informativo")

    texts = [
        f"<strong>Jogos de Knicks e Suns (Partes 1 e 2).</strong> K-Means com K = {group_rec['k']} (silhouette "
        f"{number(group_rec['silhouette'], 3)}{tie(group_rec)})"
        + (f"; entre todos os algoritmos, o melhor foi {_inline(best_group['label'])} com K = {best_group['k']} "
           f"({number(best_group['silhouette'], 3)})." if best_group else "."),
        f"<strong>Times da liga (Parte 3).</strong> K-Means com K = {team_rec['k']} (silhouette "
        f"{number(team_rec['silhouette'], 3)}{tie(team_rec)})"
        + (f"; entre todos os algoritmos, o melhor foi {_inline(best_team['label'])} com K = {best_team['k']} "
           f"({number(best_team['silhouette'], 3)})." if best_team else "."),
        "Em todos os conjuntos, os silhouettes ficaram abaixo de 0,25. A conclusão metodológica é que as estatísticas de jogo "
        "formam um contínuo: o clustering é valioso para descrever perfis típicos e comparar times, mas deve ser lido como "
        "segmentação descritiva, não como descoberta de classes naturais.",
    ]
    return texts


def required_k_text():
    return ", ".join(f"K = {k}" for k in REQUIRED_K)


def safe_mean(values):
    values = [v for v in values if v == v]
    return float(np.mean(values)) if values else float("nan")
