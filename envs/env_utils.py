import numpy as np
import ogbench

from utils.datasets import Dataset


def make_env_and_datasets(dataset_name, dataset_path, dataset_only=False, cur_env=None):
    """Make the environment and datasets.

    Supports the standard OGBench tasks plus the two CALVIN variants used in the
    paper:

    * ``calvin``        -- state-based CALVIN (21-d observations, 7-d actions),
                           full-observation goals.
    * ``calvin_pixel``  -- pixel CALVIN, 128x128 static camera; the agent applies
                           its own learned visual encoder (``--agent.encoder``).

    Anything else is forwarded to ``ogbench.make_env_and_datasets``.

    Args:
        dataset_name: Name of the environment (dataset).
        dataset_path: Path to the dataset file (``None`` uses the default).
        dataset_only: Whether to return only the datasets.
        cur_env: Current environment (only used when `dataset_only` is True).

    Returns:
        A tuple of the environment (if `dataset_only` is False), training
        dataset, and validation dataset.
    """
    if dataset_name == "calvin_pixel":
        from envs.calvin_pixel_utils import load_calvin_pixel_dataset, make_calvin_pixel_env

        train_d, val_d = load_calvin_pixel_dataset()
        train_dataset = Dataset.create(**train_d)
        val_dataset = Dataset.create(**val_d)
        if dataset_only:
            return train_dataset, val_dataset
        env = make_calvin_pixel_env()
        return env, train_dataset, val_dataset

    if dataset_name == "calvin":
        from envs.calvin_utils import load_calvin_dataset, make_calvin_env

        train_d, val_d = load_calvin_dataset(dataset_path)  # None -> default .gz
        train_dataset = Dataset.create(**train_d)
        val_dataset = Dataset.create(**val_d)
        if dataset_only:
            return train_dataset, val_dataset
        base_observation = np.asarray(train_dataset["observations"][0])
        env = make_calvin_env(base_observation=base_observation)
        return env, train_dataset, val_dataset

    # ---- OGBench ----------------------------------------------------------
    if dataset_only:
        train_dataset, val_dataset = ogbench.make_env_and_datasets(
            dataset_name,
            dataset_path=dataset_path,
            compact_dataset=True,
            dataset_only=dataset_only,
            cur_env=cur_env,
        )
    else:
        env, train_dataset, val_dataset = ogbench.make_env_and_datasets(
            dataset_name,
            dataset_path=dataset_path,
            compact_dataset=True,
            dataset_only=dataset_only,
            cur_env=cur_env,
        )

    train_dataset = Dataset.create(**train_dataset)
    val_dataset = Dataset.create(**val_dataset)

    # Clip dataset actions.
    eps = 1e-5
    train_dataset = train_dataset.copy(
        add_or_replace=dict(actions=np.clip(train_dataset["actions"], -1 + eps, 1 - eps))
    )
    val_dataset = val_dataset.copy(
        add_or_replace=dict(actions=np.clip(val_dataset["actions"], -1 + eps, 1 - eps))
    )

    if dataset_only:
        return train_dataset, val_dataset
    env.reset()
    return env, train_dataset, val_dataset
