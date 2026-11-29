"""Project registry primitives.

Every project of the course (Projeto 1, Projeto 2, ...) is a Flask blueprint plus the
metadata needed to show it in the shared interface: title, description and the list
of sections that appear in the sidebar. Adding a new project means creating a package
under ``nba_analysis/projects`` that exposes a ``PROJECT`` and listing it in
``nba_analysis/projects/__init__.py``.
"""

from dataclasses import dataclass, field

from flask import Blueprint


@dataclass(frozen=True)
class NavItem:
    endpoint: str
    number: str
    label: str


@dataclass(frozen=True)
class NavGroup:
    title: str
    items: tuple


@dataclass(frozen=True)
class Project:
    number: int
    slug: str
    title: str
    summary: str
    description: str
    overview_endpoint: str
    blueprint: Blueprint
    nav: tuple = field(default_factory=tuple)
    highlights: tuple = field(default_factory=tuple)

    @property
    def label(self):
        return f"Projeto {self.number}"

    @property
    def endpoints(self):
        return {item.endpoint for group in self.nav for item in group.items}

    @property
    def section_count(self):
        return len(self.endpoints)

    def section_number(self, endpoint):
        for group in self.nav:
            for item in group.items:
                if item.endpoint == endpoint:
                    return item.number
        return None


def nav(*groups):
    """Small helper: nav(("Group", [(endpoint, number, label), ...]), ...)."""
    return tuple(
        NavGroup(title, tuple(NavItem(endpoint, number, label) for endpoint, number, label in items))
        for title, items in groups
    )
