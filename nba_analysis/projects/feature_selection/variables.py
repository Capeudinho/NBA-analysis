"""Candidate variables, targets and known identities used by the feature-selection project."""

# Game statistics of the team (renamed columns). They can be targets and, depending on the
# mode, candidate independent variables.
STATS = {
    "points": {"label": "Pontos", "abbr": "PTS", "unit": "pontos"},
    "rebounds": {"label": "Rebotes", "abbr": "REB", "unit": "rebotes"},
    "offensive_rebounds": {"label": "Rebotes ofensivos", "abbr": "OREB", "unit": "rebotes"},
    "defensive_rebounds": {"label": "Rebotes defensivos", "abbr": "DREB", "unit": "rebotes"},
    "assists": {"label": "Assistências", "abbr": "AST", "unit": "assistências"},
    "steals": {"label": "Roubos de bola", "abbr": "STL", "unit": "roubos"},
    "blocks": {"label": "Tocos", "abbr": "BLK", "unit": "tocos"},
    "turnovers": {"label": "Erros (turnovers)", "abbr": "TOV", "unit": "erros"},
    "personal_fouls": {"label": "Faltas pessoais", "abbr": "PF", "unit": "faltas"},
    "field_goals_made": {"label": "Arremessos de quadra convertidos", "abbr": "FGM", "unit": "cestas"},
    "field_goals_attempted": {"label": "Arremessos de quadra tentados", "abbr": "FGA", "unit": "arremessos"},
    "field_goal_pct": {"label": "Aproveitamento de quadra", "abbr": "FG_PCT", "unit": "proporção"},
    "three_pointers_made": {"label": "Cestas de 3 convertidas", "abbr": "FG3M", "unit": "cestas"},
    "three_pointers_attempted": {"label": "Arremessos de 3 tentados", "abbr": "FG3A", "unit": "arremessos"},
    "three_point_pct": {"label": "Aproveitamento de 3", "abbr": "FG3_PCT", "unit": "proporção"},
    "free_throws_made": {"label": "Lances livres convertidos", "abbr": "FTM", "unit": "lances livres"},
    "free_throws_attempted": {"label": "Lances livres tentados", "abbr": "FTA", "unit": "lances livres"},
    "free_throw_pct": {"label": "Aproveitamento de lances livres", "abbr": "FT_PCT", "unit": "proporção"},
    "opp_points": {"label": "Pontos sofridos", "abbr": "OPP_PTS", "unit": "pontos"},
    "plus_minus": {"label": "Saldo de pontos (+/−)", "abbr": "PLUS_MINUS", "unit": "pontos"},
}
# Also a candidate variable (never a target): number of overtimes, derived from minutes.
EXTRA_STATS = {"overtime_periods": {"label": "Prorrogações", "abbr": "OT", "unit": "prorrogações"}}
FEATURE_STATS = {**STATS, **EXTRA_STATS}

# Information known before tip-off (never leaks the result of the game being predicted).
CONTEXT = {
    "is_home": {"label": "Jogo em casa", "abbr": "CASA", "unit": "0/1"},
    "days_since_previous_game": {"label": "Dias desde o jogo anterior", "abbr": "DESCANSO", "unit": "dias"},
    "is_back_to_back": {"label": "Jogo em dias seguidos", "abbr": "B2B", "unit": "0/1"},
    "game_number": {"label": "Nº do jogo na temporada", "abbr": "JOGO_N", "unit": "jogo"},
    "win_pct_prior": {"label": "Aproveitamento do time antes do jogo", "abbr": "W_PCT_ANT", "unit": "proporção"},
    "opp_win_pct_prior": {"label": "Aproveitamento do adversário antes do jogo", "abbr": "OPP_W_PCT", "unit": "proporção"},
    "opp_allowed_prior": {"label": "Média do alvo cedida pelo adversário", "abbr": "OPP_CEDE", "unit": "unid. do alvo"},
}

TARGETS = list(STATS)
DEFAULT_TARGET = "points"

MODES = {
    "next": "Próximo jogo — variáveis só com informação anterior ao jogo (previsão)",
    "same": "Mesmo jogo — estatísticas do próprio jogo (análise explicativa)",
}
WINDOWS = {
    "1": "Jogo anterior",
    "3": "Média dos 3 jogos anteriores",
    "5": "Média dos 5 jogos anteriores",
    "10": "Média dos 10 jogos anteriores",
    "season": "Média da temporada até o jogo",
}
DEFAULT_WINDOW = "5"
SEASON_MIN_GAMES = 3

# Exact identities of the box score: in "same game" mode these variables reveal the target.
LEAKAGE_IDENTITIES = {
    "points": {
        "vars": ["field_goals_made", "three_pointers_made", "free_throws_made", "plus_minus"],
        "rule": "PTS = 2·FGM + FG3M + FTM e PLUS_MINUS = PTS − OPP_PTS",
    },
    "rebounds": {"vars": ["offensive_rebounds", "defensive_rebounds"], "rule": "REB = OREB + DREB"},
    "offensive_rebounds": {"vars": ["rebounds"], "rule": "OREB = REB − DREB"},
    "defensive_rebounds": {"vars": ["rebounds"], "rule": "DREB = REB − OREB"},
    "field_goals_made": {"vars": ["field_goal_pct", "points"], "rule": "FGM = FG_PCT · FGA e FGM = (PTS − FG3M − FTM) / 2"},
    "field_goals_attempted": {"vars": ["field_goal_pct"], "rule": "FGA = FGM / FG_PCT"},
    "field_goal_pct": {"vars": ["field_goals_made"], "rule": "FG_PCT = FGM / FGA"},
    "three_pointers_made": {"vars": ["three_point_pct", "points"], "rule": "FG3M = FG3_PCT · FG3A e FG3M = PTS − 2·FGM − FTM"},
    "three_pointers_attempted": {"vars": ["three_point_pct"], "rule": "FG3A = FG3M / FG3_PCT"},
    "three_point_pct": {"vars": ["three_pointers_made"], "rule": "FG3_PCT = FG3M / FG3A"},
    "free_throws_made": {"vars": ["free_throw_pct", "points"], "rule": "FTM = FT_PCT · FTA e FTM = PTS − 2·FGM − FG3M"},
    "free_throws_attempted": {"vars": ["free_throw_pct"], "rule": "FTA = FTM / FT_PCT"},
    "free_throw_pct": {"vars": ["free_throws_made"], "rule": "FT_PCT = FTM / FTA"},
    "opp_points": {"vars": ["plus_minus"], "rule": "OPP_PTS = PTS − PLUS_MINUS"},
    "plus_minus": {"vars": ["opp_points"], "rule": "PLUS_MINUS = PTS − OPP_PTS"},
}

# Columns of the original base that are never candidates (identifiers, the result itself and
# season counters that already include the result of the game).
EXCLUDED_BY_DESIGN = [
    ("team_id, game_id, team_name, matchup", "Identificadores ou texto: não descrevem desempenho."),
    ("game_date", "Usada para ordenar os jogos e derivar descanso, nº do jogo e as janelas móveis."),
    ("win (WL)", "É o resultado do jogo: usá-lo para prever estatísticas do mesmo jogo seria vazamento."),
    ("season_wins, season_losses, season_win_pct", "Contam o próprio jogo: substituídos pelo aproveitamento antes do jogo."),
    ("minutes", "Substituída por overtime_periods (nº de prorrogações)."),
]

SIGNIFICANCE = 0.05
LOW_VARIANCE_SHARE = 0.95
REDUNDANCY_THRESHOLD = 0.80
VIF_MODERATE = 5.0
VIF_SEVERE = 10.0
LEAKAGE_CORRELATION = 0.95
TOP_OPTIONS = [3, 5, 10]


def stat_label(stat):
    return FEATURE_STATS.get(stat, CONTEXT.get(stat, {"label": stat}))["label"]


def stat_abbr(stat):
    return FEATURE_STATS.get(stat, CONTEXT.get(stat, {"abbr": stat}))["abbr"]
