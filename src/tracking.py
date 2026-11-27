"""Shared Weights & Biases setup, so every run lands in the same project with the same naming."""

import wandb

from src.enums import Dataset, Model, check

ENTITY = "aau-ai-ml-26w"
PROJECT = "home-credit-default"


def init_run(model, dataset, what, config=None, **kwargs):
    """Start a W&B run named "<model>-<dataset>-<what>", tagged with model and dataset, grouped by model.

    Example: run = init_run(Model.MLP, Dataset.BASE, "baseline", config={"lr": 1e-3})
    Further keyword arguments go to wandb.init (e.g. mode="offline").
    """
    model, dataset = check(Model, model), check(Dataset, dataset)
    return wandb.init(
        entity=ENTITY,
        project=PROJECT,
        name=f"{model}-{dataset}-{what}",
        tags=[str(model), str(dataset)],
        group=str(model),
        config=config,
        **kwargs,
    )
