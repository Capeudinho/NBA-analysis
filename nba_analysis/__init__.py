"""NBA analysis web report (Flask + Jinja) hosting every course project."""

from flask import Flask, request

from .formatting import register_filters


def create_app():
    app = Flask(__name__)
    app.config["JSON_AS_ASCII"] = False
    register_filters(app)

    from . import config
    from .core import bp as core_bp
    from .projects import PROJECTS, project_for_blueprint

    app.register_blueprint(core_bp)
    for project in PROJECTS:
        app.register_blueprint(project.blueprint)

    @app.context_processor
    def inject_globals():
        project = project_for_blueprint(request.blueprint) if request else None
        return {
            "TEAMS": config.TEAMS,
            "TEAM_CODES": config.TEAM_CODES,
            "VARIABLES": config.ANALYSIS_VARIABLES,
            "VARIABLE_KEYS": config.VARIABLE_KEYS,
            "DECIMALS": config.DECIMALS,
            "PROJECTS": PROJECTS,
            "current_project": project,
            "current_endpoint": request.endpoint if request else None,
        }

    return app
