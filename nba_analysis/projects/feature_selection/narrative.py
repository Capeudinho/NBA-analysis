"""Data-driven interpretation texts for the feature-selection project (user-facing, in Portuguese)."""

import numpy as np
from scipy import stats as sps

from ...formatting import number, percent
from .methods import METHODS
from .variables import STATS


def _join(items):
    items = list(items)
    if not items:
        return ""
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " e " + items[-1]


def _b(text):
    return f"<strong>{text}</strong>"


def method_agreement(ranks):
    """Spearman correlation between the rank vectors of every pair of chosen methods."""
    keys = list(ranks.columns)
    pairs = []
    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            rho = sps.spearmanr(ranks[a], ranks[b])[0]
            pairs.append((a, b, float(rho)))
    return pairs


def explorer_texts(analysis, hybrid_table, ranks, final, evaluation, top_n):
    frame = analysis.frame
    label = analysis.label
    target = STATS[frame.target]["label"].lower()
    texts = []
    consensus = [f for f in hybrid_table.index if hybrid_table.loc[f, "consensus"]][:top_n]
    leaders = list(hybrid_table.index[:3])
    texts.append(
        f"{_b('Consenso.')} No ranking híbrido de {len(ranks.columns)} métodos, as três primeiras variáveis para prever "
        f"{target} do {frame.team_name} são {_join(_b(label(f)) for f in leaders)} (posições médias "
        f"{_join(number(hybrid_table.loc[f, 'mean_rank'], 1) for f in leaders)}). "
        + (f"Estão no TOP 5 de pelo menos metade dos métodos: {_join(label(f) for f in consensus)}." if consensus else
           "Nenhuma variável aparece no TOP 5 de metade dos métodos: os métodos discordam bastante, sinal de relações fracas.")
    )
    pairs = method_agreement(ranks)
    if pairs:
        best = max(pairs, key=lambda p: p[2])
        worst = min(pairs, key=lambda p: p[2])
        mean = np.mean([p[2] for p in pairs])
        texts.append(
            f"{_b('Concordância entre métodos.')} A correlação média entre os rankings é {number(mean)}. Os mais parecidos são "
            f"{METHODS[best[0]].short} e {METHODS[best[1]].short} (ρ = {number(best[2])}); os mais diferentes, "
            f"{METHODS[worst[0]].short} e {METHODS[worst[1]].short} (ρ = {number(worst[2])}). Métodos univariados (correlações, "
            "informação mútua) avaliam cada variável isoladamente; os multivariados (valor-p, LASSO, Random Forest, permutação) "
            "avaliam a contribuição na presença das outras — por isso divergem quando há redundância."
        )
    linear = [f for f in hybrid_table.index[:10] if "pearson" in ranks and ranks.loc[f, "pearson"] <= 5]
    nonlinear = [
        f for f in hybrid_table.index[:10]
        if "pearson" in ranks and ranks.loc[f, "pearson"] > 8
        and any(k in ranks and ranks.loc[f, k] <= 5 for k in ("mutual_info", "random_forest", "permutation"))
    ]
    if nonlinear:
        texts.append(
            f"{_b('Relações não lineares.')} {_join(label(f) for f in nonlinear)} "
            f"{'fica' if len(nonlinear) == 1 else 'ficam'} longe do topo no Pearson, mas no TOP 5 de algum método não linear "
            "(informação mútua, Random Forest ou permutação): a relação com o alvo existe, mas não é uma reta."
        )
    elif linear:
        texts.append(
            f"{_b('Relações lineares.')} As variáveis bem posicionadas no híbrido também lideram no Pearson "
            f"({_join(label(f) for f in linear[:4])}): a relação com o alvo é essencialmente linear."
        )
    skipped = final["skipped"]
    texts.append(
        f"{_b('Seleção definitiva.')} Percorrendo o ranking híbrido e aceitando só variáveis não redundantes "
        f"(|r| &lt; 0,80 com as já escolhidas e VIF ≤ 5), ficaram: {_join(_b(label(f)) for f in final['features'])}."
        + (" Foram puladas: " + _join(
            f"{label(s['feature'])} ({'redundante com ' + label(s['partner']) + ', |r| = ' + number(s['value']) if s['reason'] == 'redundante' else 'VIF = ' + number(s['value'], 1)})"
            for s in skipped) + "." if skipped else " Nenhuma variável precisou ser pulada por redundância.")
    )
    baseline = evaluation[0]
    final_row = next(r for r in evaluation if r["kind"] == "final")
    best = min((r for r in evaluation if r["kind"] != "baseline"), key=lambda r: r["mae"])
    unit = STATS[frame.target]["unit"]
    if frame.mode == "next":
        if final_row["r2"] <= 0.05:
            verdict = (
                "Nenhum conjunto explica bem o próximo jogo: R² fora da amostra perto de zero (ou negativo) significa que a "
                "previsão é pouco melhor que usar a média dos jogos anteriores. Com cerca de 70 jogos por time, o desempenho de "
                "uma partida depende muito do acaso, do adversário e de fatores ausentes da base (escalação, lesões, ritmo)."
            )
        else:
            verdict = "A seleção melhora a previsão em relação à média, mas o ganho é moderado — típico de previsão esportiva jogo a jogo."
        texts.append(
            f"{_b('Avaliação fora da amostra.')} Prevendo jogos que o modelo não viu, a seleção definitiva tem MAE de "
            f"{number(final_row['mae'])} {unit} (R² = {number(final_row['r2'])}), contra {number(baseline['mae'])} da referência "
            f"sem variáveis. O melhor conjunto foi “{best['label']}” (MAE {number(best['mae'])}). {verdict} Usar todas as "
            f"variáveis piora o erro ({number(evaluation[-1]['mae'])}), evidência direta de overfitting."
        )
    else:
        texts.append(
            f"{_b('Avaliação fora da amostra.')} No modo explicativo, a seleção definitiva atinge R² = {number(final_row['r2'])} "
            f"(MAE {number(final_row['mae'])} {unit}), contra MAE de {number(baseline['mae'])} da referência. O valor alto é "
            "esperado: tentativas e aproveitamentos do mesmo jogo reconstroem o alvo quase por definição (por exemplo, "
            "FGA × FG_PCT = FGM). Isso descreve como o alvo é formado, mas não permite prever o jogo antes de ele acontecer — "
            "para previsão, use o modo “Próximo jogo”."
        )
    texts.append(
        f"{_b('Por que outro time teria outras variáveis?')} O mesmo alvo depende do estilo de cada equipe (ritmo, bola de 3, "
        "rebote ofensivo) e do calendário de adversários. A seção 4 repete a seleção para os 30 times e mostra quais variáveis "
        "são gerais e quais são específicas."
    )
    return texts


def cutoff_texts(result, method, labels, top_n):
    table = result.table.sort_values("rank")
    score = result.score_column
    formatters = {
        "abs_r": lambda v: f"|r| = {number(v, 3)}",
        "abs_rho": lambda v: f"|ρ| = {number(v, 3)}",
        "order_score": None,
        "vif_initial": lambda v: f"VIF = {number(v, 1)}",
        "mi": lambda v: f"IM = {number(v, 3)} nat",
        "importance": lambda v: f"importância = {number(v)}%",
        "increase": lambda v: f"aumento do MAE = {number(v, 3)}",
        "abs_coef": lambda v: f"|β| = {number(v, 3)}",
    }
    fmt = formatters.get(score)
    rows = []
    for k in (1, 3, 5, 10):
        if k > len(table):
            continue
        feature = table.index[k - 1]
        value = table.iloc[k - 1][score]
        if method.key == "significance":
            detail = table.iloc[k - 1]["status"]
        elif method.key == "vif":
            detail = f"{table.iloc[k - 1]['status']} (VIF inicial {number(value, 1)}, |ρ| com o alvo {number(table.iloc[k - 1]['relevance'])})"
        elif method.key == "lasso":
            detail = (f"|β| = {number(value, 3)}" if table.iloc[k - 1]["selected"]
                      else f"zerada; entraria no modelo com λ = {number(table.iloc[k - 1]['entry_alpha'], 4)}")
        else:
            detail = fmt(value) if fmt else number(value)
        rows.append({"position": k, "feature": labels[feature], "detail": detail})
    return rows


def method_summary(result, method, analysis, top_n):
    label = analysis.label
    table = result.table.sort_values("rank")
    top = [label(f) for f in table.index[:top_n]]
    texts = [f"{_b('Resultado.')} TOP {top_n} pelo critério do método: {_join(top)}."]
    texts += [f"{note}" for note in result.notes]
    if method.key in ("pearson", "spearman"):
        column = "r" if method.key == "pearson" else "rho"
        strong = table[(table[column].abs() >= 0.5) & (table["p_value"] < 0.05)]
        none = table[table["p_value"] >= 0.05]
        texts.append(
            f"Relação {'linear' if method.key == 'pearson' else 'monotônica'} forte (|coef.| ≥ 0,50 e p &lt; 0,05): "
            f"{_join(label(f) for f in strong.index) or 'nenhuma variável'}. Sem relação significativa: {len(none)} de "
            f"{len(table)} variáveis."
        )
    if method.key == "significance":
        texts.append(
            "Repare que o modelo completo e o modelo final podem discordar: com variáveis correlacionadas, os erros-padrão "
            "do modelo completo ficam inflados e variáveis relevantes aparecem como não significativas; ao eliminar as "
            "redundantes, elas recuperam a significância."
        )
    if method.key == "vif":
        texts.append(
            "O VIF não mede relação com o alvo: o TOP desta técnica lista as variáveis que <em>podem coexistir</em> num modelo "
            "linear sem multicolinearidade, ordenadas pela relação com o alvo. Por isso ele é usado como filtro na seleção "
            "definitiva e, por padrão, não vota no ranking híbrido."
        )
    return texts


def cross_team_texts(cross, team, target):
    tops = cross["tops"]
    labels = cross["labels"]
    frequency = cross["frequency"]
    general = [labels[f] for f in frequency.index[:3]]
    unique = [labels[f] for f in tops[team] if frequency[f] == 1]
    similar = sorted(
        ((other, len(set(tops[team]) & set(tops[other])) / len(set(tops[team]) | set(tops[other]))) for other in tops if other != team),
        key=lambda x: -x[1],
    )
    best_other, best_score = similar[0]
    worst_other, worst_score = similar[-1]
    distinct_sets = len({tuple(sorted(v)) for v in tops.values()})
    texts = [
        f"{_b('As variáveis mudam de time para time.')} Para prever {STATS[target]['label'].lower()}, os 30 times produziram "
        f"{distinct_sets} conjuntos de TOP 5 diferentes. As variáveis mais gerais são {_join(general)}, presentes no TOP 5 de "
        f"{_join(str(int(frequency.iloc[i])) for i in range(min(3, len(frequency))))} times, respectivamente.",
        f"{_b(cross['teams'][team])}: TOP 5 = {_join(labels[f] for f in tops[team])}. "
        + (f"Exclusivas deste time (não aparecem no TOP 5 de nenhum outro): {_join(unique)}. " if unique else "")
        + f"O time mais parecido é {cross['teams'][best_other]} (Jaccard {number(best_score)}) e o mais diferente, "
        f"{cross['teams'][worst_other]} (Jaccard {number(worst_score)}).",
        "Isso confirma a OBS-2 do enunciado: mesmo com o mesmo alvo, cada time tem o seu conjunto de variáveis independentes. "
        "Variáveis de contexto (o que o adversário costuma ceder, a força do adversário) são as mais universais; as estatísticas "
        "do próprio time variam com o estilo de jogo.",
    ]
    return texts


def jaccard_note():
    return "Índice de Jaccard = |A ∩ B| / |A ∪ B| entre os TOP 5 de dois times (1 = mesmas variáveis, 0 = nenhuma em comum)."


def diagnostics_summary(checks):
    attention = [c["problem"] for c in checks if c["status"] == "atenção"]
    treated = [c["problem"] for c in checks if c["status"] == "tratado"]
    ok = [c["problem"] for c in checks if c["status"] == "ok"]
    return [
        f"{_b('Resumo.')} Dos {len(checks)} problemas verificados, {len(attention)} exigem atenção "
        f"({_join(a.lower() for a in attention) or 'nenhum'}), {len(treated)} foram tratados automaticamente "
        f"({_join(t.lower() for t in treated) or 'nenhum'}) e {len(ok)} não ocorreram ({_join(o.lower() for o in ok) or 'nenhum'}).",
    ]


def share_text(value):
    return percent(value, 0)
