"""Rejection-sampling evaluation for pixel-based OGBench (paper Table 16).

The pixel-based OGBench numbers for DCRL and TRL use rejection sampling: a
goal-conditioned flow BC actor (GCFBC) proposes N candidate actions, and the
learned critic picks the one with the highest Q value. This script grafts the
actor of a trained GCFBC run into a trained critic run and evaluates it.

Pass ``--table16_trl`` to replay the archived TRL checkpoint selection and
candidate sweeps with mean-Q action ranking. For other runs, evaluation uses
the critic configuration in ``flags.json`` unless ``--ensemble_op`` is set.

Usage:
    python eval_rerank_pixel.py \
        --env_name=visual-cube-single-play-v0 \
        --critic_dir=exp/<group>/<critic-run> \
        --actor_dir=exp/<group>/<gcfbc-run> \
        --restore_epochs=300000,400000,500000 \
        --num_samples=8
"""

import json
import os
import pickle
import random

import flax
import ml_collections
import numpy as np
from absl import app, flags

from agents import agents
from agents.n_trl import get_config as get_trl_config
from envs.env_utils import make_env_and_datasets
from utils.datasets import ConquerTRLDataset, Dataset, GCDataset, NStepTRLDataset
from utils.evaluation import evaluate

FLAGS = flags.FLAGS
flags.DEFINE_string("env_name", "visual-cube-single-play-v0", "Environment name.")
flags.DEFINE_string("critic_dir", None, "Run directory of the trained critic (DCRL or TRL).")
flags.DEFINE_string("actor_dir", None, "Run directory of the trained GCFBC actor.")
flags.DEFINE_string("restore_epochs", "300000,400000,500000", "Comma-separated checkpoints to evaluate.")
flags.DEFINE_string("num_samples", "8", "Comma-separated candidate counts N (the paper uses 8).")
flags.DEFINE_integer("eval_episodes", 50, "Episodes per evaluation task.")
flags.DEFINE_integer("seed", 0, "Evaluation seed.")
flags.DEFINE_enum("ensemble_op", None, ["min", "mean"], "Override the checkpoint's Q reduction for action ranking.")
flags.DEFINE_bool("table16_trl", False, "Use the archived Table 16 TRL checkpoint and ranking protocol.")
flags.DEFINE_string("output", None, "Optional JSON file to write results to.")

DATASET_CLASSES = {
    "GCDataset": GCDataset,
    "ConquerTRLDataset": ConquerTRLDataset,
    "NStepTRLDataset": NStepTRLDataset,
}


def load_params(run_dir, epoch):
    with open(os.path.join(run_dir, f"params_{epoch}.pkl"), "rb") as f:
        return pickle.load(f)


def table16_trl_plan(env_name, seed):
    manipulation = {
        "visual-cube-single-play-v0", "visual-cube-double-play-v0",
        "visual-cube-triple-play-v0", "visual-scene-play-v0",
        "visual-puzzle-3x3-play-v0", "visual-puzzle-4x4-play-v0", "visual-puzzle-4x5-play-v0",
    }
    locomotion = {
        "visual-antmaze-medium-navigate-v0", "visual-antmaze-large-navigate-v0",
        "visual-antmaze-giant-navigate-v0",
    }
    if env_name not in manipulation | locomotion or seed not in (100001, 200002, 300003, 400004):
        raise ValueError(f"No archived Table 16 TRL evaluation for {env_name}, seed {seed}")

    steps = (300000, 400000, 500000)
    if env_name == "visual-cube-triple-play-v0":
        steps = {200002: (500000,), 400004: (300000,)}.get(seed, steps)
    counts = (2, 4, 8) if seed == 100001 and env_name in manipulation else (4, 8)
    return [(step, counts) for step in steps]


def archived_trl_config(trained_config):
    if trained_config.agent_name != "n_trl" or trained_config.chunk_size != 1:
        raise ValueError("Table 16 requires a visual TRL critic trained with chunk_size=1")
    # The historical evaluator started from the agent defaults and set these
    # architecture flags and discount independently of the training flags.
    config = get_trl_config()
    config.batch_size = 256
    config.actor_hidden_dims = (512, 512, 512)
    config.value_hidden_dims = (512, 512, 512)
    config.encoder = "impala_small"
    config.chunk_size = trained_config.chunk_size
    config.discount = 0.99
    return config


def build_agent(train_data, config, seed):
    config.pe_type = "frs"

    dataset = DATASET_CLASSES[config["dataset"]["dataset_class"]](Dataset.create(**train_data), config)
    example_batch = dataset.sample(1)
    return agents[config["agent_name"]].create(seed, example_batch, config)


def graft(agent, critic_dir, actor_dir, epoch):
    """Load the critic run and replace its actor with the GCFBC flow actor."""
    critic = load_params(critic_dir, epoch)
    actor = load_params(actor_dir, epoch)
    params = critic["agent"]["network"]["params"]
    params["modules_actor"] = actor["agent"]["network"]["params"]["modules_actor_flow"]
    # The critic run's optimizer state is shaped for its own actor; use a fresh one.
    critic["agent"]["network"]["opt_state"] = flax.serialization.to_state_dict(agent)["network"]["opt_state"]
    return flax.serialization.from_state_dict(agent, critic["agent"])


def main(_):
    with open(os.path.join(FLAGS.critic_dir, "flags.json")) as f:
        config = ml_collections.ConfigDict(json.load(f)["agent"])
    if FLAGS.table16_trl:
        plan = table16_trl_plan(FLAGS.env_name, FLAGS.seed)
        config = archived_trl_config(config)
        ensemble_op = "mean"
        episodes = 50
    else:
        counts = [int(n) for n in FLAGS.num_samples.split(",")]
        plan = [(int(step), counts) for step in FLAGS.restore_epochs.split(",")]
        ensemble_op = FLAGS.ensemble_op or config["ensemble_op"]
        episodes = FLAGS.eval_episodes

    results = {}
    for epoch, counts in plan:
        # Each historical checkpoint was evaluated in its own process. Reset
        # the environment and RNGs before consuming its candidate sweep.
        env, train_data, _ = make_env_and_datasets(FLAGS.env_name, dataset_path=None)
        random.seed(FLAGS.seed)
        np.random.seed(FLAGS.seed)
        base = build_agent(train_data, config, FLAGS.seed)
        agent = graft(base, FLAGS.critic_dir, FLAGS.actor_dir, epoch)
        task_infos = getattr(env.unwrapped, "task_infos", None) or env.task_infos
        for n in counts:
            cfg = dict(agent.config)
            cfg["frs"] = dict(cfg["frs"], num_samples=n)
            cfg["ensemble_op"] = ensemble_op
            ag = agent.replace(config=cfg)
            per_task = []
            for task_id in range(1, len(task_infos) + 1):
                info, _, _ = evaluate(
                    agent=ag, env=env, env_name=FLAGS.env_name, goal_conditioned=True,
                    task_id=task_id, config=ag.config, num_eval_episodes=episodes,
                    num_video_episodes=0, eval_temperature=0,
                )
                per_task.append(float(info.get("success", 0.0)))
            results[f"epoch{epoch}_N{n}"] = per_task
            print(f"epoch {epoch} | N={n:<3} | overall {100 * np.mean(per_task):5.1f}% | "
                  + " ".join(f"{100 * p:.0f}" for p in per_task), flush=True)
        env.close()

    if FLAGS.output:
        with open(FLAGS.output, "w") as f:
            json.dump(results, f, indent=2)


if __name__ == "__main__":
    flags.mark_flags_as_required(["critic_dir", "actor_dir"])
    app.run(main)
