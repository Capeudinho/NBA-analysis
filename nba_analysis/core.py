"""Routes shared by every project: home page, vendored assets, health check and legacy URLs."""

from functools import lru_cache

import plotly
from flask import Blueprint, Response, jsonify, redirect, render_template, request

from . import config, data

bp = Blueprint("core", __name__)

# Project 1 pages lived at the root before the app hosted several projects.
LEGACY_PROJECT1_PATHS = [
    "/base",
    "/dicionario",
    "/qualidade/especiais",
    "/qualidade/ausentes",
    "/qualidade/outliers",
    "/descritiva",
    "/assimetria",
    "/cv",
    "/iqr",
    "/sintese",
]


@bp.route("/")
def home():
    from .projects import PROJECTS

    df = data.get_dataset()
    numbers = {
        "rows": len(df),
        "games": df["game_id"].nunique(),
        "teams": df["team"].nunique(),
        "team_games": {team: int((df["team"] == team).sum()) for team in config.TEAM_CODES},
    }
    return render_template("home.html", projects=PROJECTS, numbers=numbers)


@lru_cache(maxsize=1)
def _plotly_js():
    return plotly.offline.get_plotlyjs()


@bp.route("/vendor/plotly.min.js")
def plotly_js():
    response = Response(_plotly_js(), mimetype="application/javascript")
    response.headers["Cache-Control"] = "public, max-age=604800"
    return response


@bp.route("/saude")
def health():
    """Health check: confirms the app booted and the dataset loaded correctly.

    Useful for uptime monitors (ex.: UptimeRobot) that keep a free Render
    instance awake, and to verify quickly after a deploy that the CSV was
    found and treated without errors, without having to open a full page.
    """
    try:
        df = data.get_dataset()
        payload = {
            "status": "ok",
            "linhas": int(df.shape[0]),
            "colunas": int(df.shape[1]),
            "times_do_grupo": config.TEAM_CODES,
        }
        return jsonify(payload), 200
    except Exception as exc:  # pragma: no cover - defensive: surface the failure instead of a bare 500
        return jsonify({"status": "erro", "detalhe": str(exc)}), 500


def _legacy_redirect():
    query = request.query_string.decode()
    return redirect("/projeto-1" + request.path + (f"?{query}" if query else ""), code=301)


for _path in LEGACY_PROJECT1_PATHS:
    bp.add_url_rule(_path, endpoint="legacy" + _path.replace("/", "_"), view_func=_legacy_redirect)
