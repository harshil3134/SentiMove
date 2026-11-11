"""One file per model. `REGISTRY` maps a model's name to its file."""

from sentimove.models import elastic_net, lightgbm_model, random_forest, ridge

REGISTRY = {module.NAME: module for module in (ridge, elastic_net, lightgbm_model, random_forest)}
