"""Runs the techniques for a team/target, builds the hybrid ranking, the final selection, the
out-of-sample comparison, the stability study, the problem checklist and the cross-team view."""

import json
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats as sps
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Lasso, Ridge

from .dataset import team_choices
from .methods import DEFAULT_HYBRID, FAST_METHODS, MODULES, hybrid
from ... import config
from ...formatting import number
from .methods.base import MethodContext, temporal_cv
from .preprocessing import build_pool, relevance, vif_table
from .variables import DEFAULT_WINDOW, REDUNDANCY_THRESHOLD, SIGNIFICANCE, VIF_MODERATE, VIF_SEVERE

EVAL_SPLITS = 4
RIDGE_ALPHA = 1.0
BOOTSTRAP = 25
CURVE_MAX = 15
STABILITY_TREES = 50
# Precomputed 30-team rankings (see precompute.py): the cross-team page must not depend on host CPU.
CROSS_TEAM_CACHE = config.BASE_DIR / "data" / "cache" / "feature_selection_cross_team.json"


@dataclass
class Analysis:
    pool: object
    context: MethodContext
    results: dict

    @property
    def frame(self):
        return self.pool.frame

    def label(self, feature):
        return self.frame.features[feature]["abbr"]

    def long_label(self, feature):
        return self.frame.features[feature]["label"]


@lru_cache(maxsize=256)
def analyse(team, target, mode="next", window="5", fast=False):
    pool = build_pool(team, target, mode, window)
    context = MethodContext(
        X=pool.X, y=pool.y, labels={f: pool.frame.features[f]["abbr"] for f in pool.features}, fast=fast,
    )
    keys = FAST_METHODS if fast else list(MODULES)
    results = {key: MODULES[key].run(context) for key in keys}
    return Analysis(pool=pool, context=context, results=results)


def hybrid_ranking(analysis, keys):
    keys = [k for k in keys if k in analysis.results] or [k for k in DEFAULT_HYBRID if k in analysis.results]
    return hybrid.combine(analysis.results, keys)


# ----------------------------------------------------------------------------
# Final selection: hybrid order + redundancy filter + VIF check
# ----------------------------------------------------------------------------

def final_selection(analysis, hybrid_table, n):
    X = analysis.pool.X
    corr = X.corr().abs()
    chosen, skipped = [], []
    for feature in hybrid_table.index:
        if len(chosen) == n:
            break
        partner = next((c for c in chosen if corr.loc[feature, c] >= REDUNDANCY_THRESHOLD), None)
        if partner:
            skipped.append({"feature": feature, "reason": "redundante", "partner": partner,
                            "value": float(corr.loc[feature, partner])})
            continue
        trial = chosen + [feature]
        if len(trial) > 1:
            vif = vif_table(X[trial])
            if vif[feature] > VIF_MODERATE:
                skipped.append({"feature": feature, "reason": "vif", "partner": None, "value": float(vif[feature])})
                continue
        chosen.append(feature)
    final_vif = vif_table(X[chosen]) if len(chosen) > 1 else pd.Series(1.0, index=chosen)
    return {"features": chosen, "skipped": skipped, "vif": final_vif}


# ----------------------------------------------------------------------------
# Out-of-sample comparison of feature sets
# ----------------------------------------------------------------------------

def _cv_predictions(X, y, splits=EVAL_SPLITS):
    """Ridge regression on standardized variables, trained on earlier games and tested on later ones."""
    predictions = np.full(len(y), np.nan)
    for train, test in temporal_cv(len(y), splits).split(X):
        if X.shape[1] == 0:
            predictions[test] = y.iloc[train].mean()
            continue
        mean = X.iloc[train].mean()
        std = X.iloc[train].std(ddof=0).replace(0, 1)
        model = Ridge(alpha=RIDGE_ALPHA).fit((X.iloc[train] - mean) / std, y.iloc[train])
        predictions[test] = model.predict((X.iloc[test] - mean) / std)
    return predictions


def _scores(y, predictions):
    mask = ~np.isnan(predictions)
    errors = y[mask] - predictions[mask]
    ss_tot = float(((y[mask] - y[mask].mean()) ** 2).sum())
    return {
        "mae": float(np.abs(errors).mean()),
        "rmse": float(np.sqrt((errors**2).mean())),
        "r2": 1 - float((errors**2).sum()) / ss_tot if ss_tot else 0.0,
        "n_test": int(mask.sum()),
    }


def evaluate_sets(analysis, sets):
    """sets: list of (label, kind, features). Returns MAE, RMSE and R² on the validation games."""
    X, y = analysis.pool.X, analysis.pool.y
    rows = []
    baseline = _scores(y.to_numpy(), _cv_predictions(X[[]], y))
    rows.append({"label": "Referência: média dos jogos anteriores", "kind": "baseline", "features": [], **baseline})
    target_lag = f"{analysis.frame.target}_prev"
    if target_lag in analysis.frame.X.columns:
        naive = analysis.frame.X[target_lag].to_numpy()
        mask = ~np.isnan(_cv_predictions(X[[]], y))
        rows.append({"label": "Referência: repetir a média móvel do próprio alvo", "kind": "baseline", "features": [],
                     **_scores(y.to_numpy(), np.where(mask, naive, np.nan))})
    for label, kind, features in sets:
        rows.append({"label": label, "kind": kind, "features": features,
                     **_scores(y.to_numpy(), _cv_predictions(X[features], y))})
    return rows


def complexity_curve(analysis, order):
    """In-sample versus out-of-sample R² as variables are added in the hybrid order (overfitting check)."""
    X, y = analysis.pool.X, analysis.pool.y
    rows = []
    for k in range(1, min(CURVE_MAX, len(order)) + 1):
        features = order[:k]
        Z = (X[features] - X[features].mean()) / X[features].std(ddof=0).replace(0, 1)
        fitted = Ridge(alpha=RIDGE_ALPHA).fit(Z, y).predict(Z)
        ss_tot = float(((y - y.mean()) ** 2).sum())
        in_sample = 1 - float(((y - fitted) ** 2).sum()) / ss_tot
        out = _scores(y.to_numpy(), _cv_predictions(X[features], y))
        rows.append({"k": k, "feature": features[-1], "r2_train": in_sample, "r2_cv": out["r2"], "mae_cv": out["mae"]})
    return rows


# ----------------------------------------------------------------------------
# Stability: how often each variable reaches the TOP 5 in bootstrap resamples
# ----------------------------------------------------------------------------

@lru_cache(maxsize=64)
def stability(team, target, mode="next", window="5", top=5, resamples=BOOTSTRAP):
    analysis = analyse(team, target, mode, window)
    X, y = analysis.pool.X, analysis.pool.y
    alpha = analysis.results["lasso"].extra["alpha"]
    rng = np.random.default_rng(42)
    counts = {key: pd.Series(0, index=X.columns, dtype=float) for key in ("spearman", "lasso", "random_forest")}
    for b in range(resamples):
        idx = rng.integers(0, len(y), len(y))
        Xb, yb = X.iloc[idx].reset_index(drop=True), y.iloc[idx].reset_index(drop=True)
        rho = Xb.apply(lambda c: abs(sps.spearmanr(c, yb)[0]) if c.std() > 0 else 0).fillna(0)
        counts["spearman"][rho.nlargest(top).index] += 1
        Z = (Xb - Xb.mean()) / Xb.std(ddof=0).replace(0, 1)
        coef = pd.Series(np.abs(Lasso(alpha=alpha, max_iter=20000).fit(Z, yb).coef_), index=X.columns)
        counts["lasso"][coef[coef > 0].nlargest(top).index] += 1
        forest = RandomForestRegressor(n_estimators=STABILITY_TREES, max_features=1 / 3, min_samples_leaf=3,
                                       random_state=b, n_jobs=-1)
        importance = pd.Series(forest.fit(Xb, yb).feature_importances_, index=X.columns)
        counts["random_forest"][importance.nlargest(top).index] += 1
    table = pd.DataFrame({key: value / resamples * 100 for key, value in counts.items()})
    table["mean"] = table.mean(axis=1)
    return table.sort_values("mean", ascending=False)


# ----------------------------------------------------------------------------
# Problem checklist ("Sempre verifique")
# ----------------------------------------------------------------------------

def _robust_outliers(values):
    values = np.asarray(values, dtype=float)
    median = np.median(values)
    mad = np.median(np.abs(values - median))
    if mad == 0:
        return 0
    return int((np.abs(0.6745 * (values - median) / mad) > 3.5).sum())


def diagnostics(analysis, hybrid_table, final, curve, stability_table=None):
    frame, pool = analysis.frame, analysis.pool
    X, y = pool.X, pool.y
    label = analysis.label
    removed = pd.DataFrame(pool.removed) if pool.removed else pd.DataFrame(columns=["feature", "stage", "reason"])
    vif = analysis.results["vif"].table["vif_initial"]
    corr = X.corr().abs()
    pairs = [
        (a, b, float(corr.loc[a, b])) for i, a in enumerate(X.columns) for b in X.columns[i + 1:]
        if corr.loc[a, b] >= REDUNDANCY_THRESHOLD
    ]
    checks = []

    def add(problem, check, result, status, treatment, features=()):
        checks.append({"problem": problem, "check": check, "result": result, "status": status,
                       "treatment": treatment, "features": [label(f) if f in frame.features else f for f in features]})

    severe = vif[vif > VIF_SEVERE].index.tolist()
    add("Multicolinearidade", "VIF de cada variável em relação às demais (VIF > 10 = severa).",
        f"{len(severe)} variável(is) com VIF > 10; maior VIF = {number(vif.max(), 1)}." if len(vif) else "—",
        "atenção" if severe else "ok",
        "Mantidas nos rankings univariados; na seleção definitiva, só entram variáveis com VIF ≤ 5 em relação às já escolhidas.",
        severe)
    add("Redundância de variáveis", f"Pares com |r| ≥ {number(REDUNDANCY_THRESHOLD)} entre independentes; dependências lineares exatas.",
        f"{len(pairs)} par(es) muito correlacionados; {int((removed['stage'] == 'Dependência linear exata').sum())} variável(is) removida(s) por "
        "dependência exata.", "atenção" if pairs else "ok",
        "Dependências exatas removidas antes da seleção (fica a mais relacionada ao alvo); nos pares redundantes, a seleção "
        "definitiva mantém só a melhor posicionada no ranking híbrido.",
        sorted({p[1] for p in pairs})[:8])
    leaked = removed[removed["stage"] == "Vazamento de dados"]["feature"].tolist()
    if frame.mode == "next":
        add("Data leakage (vazamento)", "Toda variável usa só jogos anteriores (janelas deslocadas) ou contexto conhecido antes do jogo.",
            "Nenhuma informação do jogo-alvo entra nas variáveis; registros acumulados (W, L, W_PCT) do próprio jogo excluídos.",
            "ok", "Construção temporal: deslocamento de 1 jogo antes de qualquer média; aproveitamento usado é o de antes do jogo.")
    else:
        add("Data leakage (vazamento)", "Identidades do box score e correlação ≥ 0,95 com o alvo no mesmo jogo.",
            f"{len(leaked)} variável(is) revelavam o alvo e foram removidas.", "tratado" if leaked else "ok",
            "Removidas antes da seleção. Mesmo assim, este modo é explicativo: as estatísticas do jogo só existem depois dele.",
            leaked)
    n, p = len(y), X.shape[1]
    best = max(curve, key=lambda r: r["r2_cv"]) if curve else None
    gap = (curve[-1]["r2_train"] - curve[-1]["r2_cv"]) if curve else 0
    add("Overfitting", "Razão observações/variáveis e diferença entre R² no treino e R² fora da amostra.",
        f"n = {n} jogos para {p} variáveis ({number(n / max(p, 1), 1)} por variável). Com {len(curve)} variáveis, R² treino − "
        f"R² validação = {number(gap)}.", "atenção" if n / max(p, 1) < 10 or gap > 0.3 else "ok",
        f"Validação temporal em todos os métodos que treinam modelos; regularização (LASSO, Ridge); seleção definitiva "
        f"limitada a poucas variáveis (o melhor R² fora da amostra na curva ocorre com {best['k'] if best else '—'} variável(is)).")
    irrelevant = [
        f for f in X.columns
        if analysis.results["spearman"].table.loc[f, "p_value"] >= SIGNIFICANCE
        and analysis.results["mutual_info"].table.loc[f, "irrelevant"]
        and not analysis.results["lasso"].table.loc[f, "selected"]
    ]
    add("Variáveis irrelevantes", "Sem associação monotônica significativa, informação mútua ≈ 0 e coeficiente LASSO zerado.",
        f"{len(irrelevant)} variável(is) irrelevante(s) pelos três critérios ao mesmo tempo.", "atenção" if irrelevant else "ok",
        "Ficam no fim dos rankings e não entram na seleção definitiva (o híbrido as empurra para baixo).", irrelevant)
    low = removed[removed["stage"] == "Baixa variabilidade"]["feature"].tolist()
    add("Baixa variabilidade", "Variável constante ou com o mesmo valor em ≥ 95% dos jogos.",
        f"{len(low)} variável(is) removida(s).", "tratado" if low else "ok",
        "Removidas antes da seleção: não podem explicar variações do alvo.", low)
    outliers = {f: _robust_outliers(X[f]) for f in X.columns}
    flagged = [f for f, count in outliers.items() if count > 0]
    target_out = _robust_outliers(y)
    add("Outliers", "Z-score robusto (mediana e MAD) com |z*| > 3,5 em cada variável e no alvo.",
        f"{len(flagged)} variável(is) com outliers; alvo com {target_out} jogo(s) atípico(s).", "atenção" if flagged or target_out else "ok",
        "Mantidos (são jogos reais, ver Projeto 1). Métodos robustos a outliers (Spearman, informação mútua, Random Forest) "
        "entram no híbrido junto com os sensíveis (Pearson, valor-p, LASSO).", flagged[:8])
    imputed = sum(frame.imputed.values())
    add("Dados ausentes", "Linhas sem histórico suficiente para as janelas móveis e valores pré-jogo inexistentes.",
        f"{frame.rows_dropped} jogo(s) iniciais descartados (sem jogos anteriores suficientes); {imputed} valor(es) "
        "pré-jogo imputados (adversário estreando: aproveitamento 0,5 e média da liga).", "tratado" if frame.rows_dropped or imputed else "ok",
        "Descarte das linhas iniciais (não há como calcular uma média de jogos que ainda não ocorreram) e imputação neutra "
        "documentada; a base original não tem ausentes.")
    skewed = [f for f in X.columns if abs(sps.skew(X[f])) >= 1]
    target_skew = float(sps.skew(y))
    add("Distribuições assimétricas", "Coeficiente de assimetria |g1| ≥ 1 nas variáveis e no alvo.",
        f"{len(skewed)} variável(is) com assimetria forte; alvo com g1 = {number(target_skew)}.",
        "atenção" if skewed or abs(target_skew) >= 1 else "ok",
        "Spearman, informação mútua e Random Forest não supõem normalidade; para o valor-p, a assimetria é uma limitação "
        "registrada (sem transformação, para manter as variáveis interpretáveis).", skewed)
    if stability_table is not None:
        top = hybrid_table.index[:5]
        unstable = [f for f in top if stability_table.loc[f, "mean"] < 50]
        add("Instabilidade das variáveis", f"Frequência no TOP 5 em {BOOTSTRAP} reamostragens bootstrap (Spearman, LASSO e Random Forest).",
            f"{len(unstable)} das 5 primeiras do híbrido aparecem no TOP 5 em menos de 50% das reamostragens.",
            "atenção" if unstable else "ok",
            "Ranking híbrido (combina métodos) e frequência de seleção exibida ao lado; preferir variáveis estáveis.", unstable)
    else:
        add("Instabilidade das variáveis", "Frequência no TOP 5 em reamostragens bootstrap.",
            "Calculada na página de diagnóstico.", "info", "Ver seção 3.")
    stds = X.std()
    add("Variáveis com escalas diferentes", "Razão entre o maior e o menor desvio-padrão das variáveis.",
        f"Desvios de {number(stds.min(), 3)} a {number(stds.max(), 1)} (razão de {number(stds.max() / max(stds.min(), 1e-12), 0)}×).",
        "tratado", "Padronização (z-score) antes de LASSO, regressão/valor-p, VIF, informação mútua e Ridge; Random Forest, "
        "Pearson e Spearman não dependem da escala.")
    add("Viés de seleção", "Composição da amostra.",
        f"Só os {n} jogos do {frame.team_name} na temporada 2025-26 (até 29/03/2026), em ordem cronológica.",
        "atenção", "Validação temporal (treina no passado, testa no futuro) evita escolher variáveis olhando o futuro; "
        "as conclusões valem para este time e esta temporada e devem ser revalidadas com mais jogos.")
    return checks


# ----------------------------------------------------------------------------
# Cross-team comparison (fast profile of the methods)
# ----------------------------------------------------------------------------

def _team_top(team, target, mode, window, top):
    analysis = analyse(team, target, mode, window, fast=True)
    table, _ = hybrid_ranking(analysis, FAST_METHODS)
    return team, list(table.index[:top]), analysis


def cache_key(target, mode, window, top):
    return f"{target}|{mode}|{DEFAULT_WINDOW if mode == 'same' else window}|{top}"


def compute_cross_team(target, mode="next", window="5", top=5):
    """Hybrid TOP of every team (fast profile). About 15 s on 4 cores: slow hosts use the shipped cache."""
    teams = [code for code, _ in team_choices()]
    outputs = Parallel(n_jobs=-1, prefer="threads")(delayed(_team_top)(t, target, mode, window, top) for t in teams)
    tops = {team: features for team, features, _ in outputs}
    labels = {f: analysis.label(f) for _, features, analysis in outputs for f in features}
    return {"tops": tops, "labels": labels}


@lru_cache(maxsize=1)
def _cross_team_cache():
    try:
        with open(CROSS_TEAM_CACHE, encoding="utf-8") as handle:
            return json.load(handle).get("entries", {})
    except (OSError, ValueError):
        return {}


@lru_cache(maxsize=32)
def cross_team(target, mode="next", window="5", top=5):
    entry = _cross_team_cache().get(cache_key(target, mode, window, top))
    source = "cache"
    if entry is None:
        entry = compute_cross_team(target, mode, window, top)
        source = "live"
    tops = entry["tops"]
    counts = pd.Series([f for features in tops.values() for f in features]).value_counts()
    # Deterministic order: most frequent first, ties by label.
    order = sorted(counts.index, key=lambda f: (-counts[f], entry["labels"][f]))
    return {
        "tops": tops,
        "frequency": counts[order],
        "labels": entry["labels"],
        "teams": dict(team_choices()),
        "source": source,
    }


def jaccard(a, b):
    a, b = set(a), set(b)
    return len(a & b) / len(a | b) if a | b else 1.0


def relevance_table(analysis):
    return relevance(analysis.pool.X, analysis.pool.y)
