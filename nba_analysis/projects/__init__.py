"""All course projects hosted by the application, in the order they appear in the interface."""

from .clustering import PROJECT as CLUSTERING
from .exploratory import PROJECT as EXPLORATORY
from .feature_selection import PROJECT as FEATURE_SELECTION

PROJECTS = [EXPLORATORY, CLUSTERING, FEATURE_SELECTION]
BY_BLUEPRINT = {project.blueprint.name: project for project in PROJECTS}


def project_for_blueprint(name):
    return BY_BLUEPRINT.get(name)
