"""Registry of the selection techniques. Each one is an independent module with ``METHOD`` and ``run``."""

from . import hybrid, lasso, mutual_info, pearson, permutation, random_forest, significance, spearman, vif

MODULES = {
    module.METHOD.key: module
    for module in (pearson, spearman, significance, vif, mutual_info, random_forest, permutation, lasso)
}
METHODS = {key: module.METHOD for key, module in MODULES.items()}
HYBRID = hybrid.METHOD
RELEVANCE_METHODS = [key for key, meta in METHODS.items() if meta.relevance]
DEFAULT_HYBRID = RELEVANCE_METHODS
FAST_METHODS = ["pearson", "spearman", "significance", "mutual_info", "random_forest", "lasso"]
