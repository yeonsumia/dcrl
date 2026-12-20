import glob
import io
import json
import os
import random
import time
from collections import defaultdict

import jax
import jax.numpy as jnp
import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import PIL.Image
import tqdm
import wandb
from absl import app, flags
from ml_collections import config_flags

from agents import agents
from envs.env_utils import make_env_and_datasets
from utils.datasets import ConquerTRLDataset, Dataset, GCDataset, NStepTRLDataset
from utils.evaluation import evaluate
from utils.flax_utils import restore_actor_only, restore_agent, save_agent
from utils.log_utils import (
    CsvLogger,
    get_exp_name,
    get_flag_dict,
    get_wandb_video,
    setup_wandb,
)

FLAGS = flags.FLAGS

flags.DEFINE_string("run_group", "Debug", "Run group.")
flags.DEFINE_string("run_name", None, "Run name.")
flags.DEFINE_string("run_name_suffix", None, "Optional string to append to the run name.")
flags.DEFINE_integer("seed", 0, "Random seed.")
flags.DEFINE_string(
    "env_name", "scene-play-oraclerep-v0", "Environment (dataset) name."
)
flags.DEFINE_string("dataset_dir", None, "Dataset directory.")
flags.DEFINE_integer("dataset_replace_interval", 1000, "Dataset replace interval.")
flags.DEFINE_integer("schedule_rebuild_interval", 0, "DCRL-max: rebuild the critic-scored recursion schedule every N steps (0=off; needed for single-file datasets, where dataset_replace never fires).")
flags.DEFINE_integer("num_datasets", None, "Number of datasets to use.")
flags.DEFINE_string("save_dir", "exp/", "Save directory.")
flags.DEFINE_string("restore_path", None, "Restore path.")
flags.DEFINE_integer("restore_epoch", None, "Restore epoch.")
flags.DEFINE_string("restore_actor_path", None, "Path to checkpoint dir to load actor params from (for critic-isolation experiments). Pair with --agent.freeze_actor=True.")
flags.DEFINE_integer("restore_actor_epoch", None, "Epoch of the actor checkpoint to load.")
flags.DEFINE_string("restore_actor_src_module", None, "Module key in the source checkpoint (default: 'actor'). Use 'actor_bc' when loading from a DQC checkpoint.")

flags.DEFINE_integer("offline_steps", 1000000, "Number of offline steps.")
flags.DEFINE_integer("log_interval", 10000, "Logging interval.")
flags.DEFINE_integer(
    "finite_check_interval",
    0,
    "Abort when an update metric is non-finite at this interval; 0 disables.",
)
flags.DEFINE_integer("eval_interval", 250000, "Evaluation interval.")
flags.DEFINE_integer("save_interval", 5000000, "Saving interval.")
flags.DEFINE_integer("viz_value_interval", 100000, "Value map visualization interval (0=off).")

flags.DEFINE_integer("eval_episodes", 15, "Number of episodes for each task.")
flags.DEFINE_float("eval_temperature", 0, "Actor temperature for evaluation.")
flags.DEFINE_float("eval_gaussian", None, "Action Gaussian noise for evaluation.")
flags.DEFINE_integer("video_episodes", 1, "Number of video episodes for each task.")
flags.DEFINE_integer("video_frame_skip", 3, "Frame skip for videos.")

config_flags.DEFINE_config_file("agent", "agents/mrl.py", lock_config=False)


GIANT_MAP = np.array([
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    [1, 0, 1, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 1],
    [1, 0, 1, 0, 1, 1, 0, 1, 0, 1, 0, 0, 1, 1, 0, 1],
    [1, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1],
    [1, 0, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 0, 1, 0, 1],
    [1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 1],
    [1, 1, 1, 0, 1, 0, 1, 0, 0, 1, 0, 1, 0, 1, 1, 1],
    [1, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1],
    [1, 0, 1, 0, 1, 0, 1, 1, 1, 1, 1, 1, 0, 1, 0, 1],
    [1, 0, 1, 1, 1, 0, 0, 0, 1, 0, 0, 0, 1, 1, 0, 1],
    [1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 1],
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
])


def _draw_maze(ax, maze_map, maze_unit=4.0, offset_x=4.0, offset_y=4.0):
    for i in range(maze_map.shape[0]):
        for j in range(maze_map.shape[1]):
            if maze_map[i, j] == 1:
                ax.add_patch(patches.Rectangle(
                    (j * maze_unit - offset_x - maze_unit / 2,
                     i * maze_unit - offset_y - maze_unit / 2),
                    maze_unit, maze_unit, linewidth=0, facecolor="#dddddd",
                ))


def _fig_to_pil(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=100)
    buf.seek(0)
    return PIL.Image.open(buf).copy()


def visualize_value_maps(agent, dataset, env, step, value_module="value", is_q=False, max_obs=30000, batch_size=4096):
    """Plot V(s,g) or Q(s,a=0,g) scatter maps for each task goal; return dict of wandb.Image."""
    if not hasattr(dataset.dataset, "__getitem__"):
        return {}
    raw = dataset.dataset
    if "oracle_reps" not in raw:
        return {}

    obs_all_full = np.array(raw["observations"])
    xy_all_full = np.array(raw["oracle_reps"])

    # Subsample for scatter plot display only
    if len(obs_all_full) > max_obs:
        idx = np.random.choice(len(obs_all_full), max_obs, replace=False)
        obs_all = obs_all_full[idx]
        xy_all = xy_all_full[idx]
    else:
        obs_all = obs_all_full
        xy_all = xy_all_full

    task_infos = (
        env.unwrapped.task_infos if hasattr(env.unwrapped, "task_infos") else env.task_infos
    )

    @jax.jit
    def eval_v(obs_batch, goal_obs):
        goals = jnp.broadcast_to(goal_obs[None], (obs_batch.shape[0], goal_obs.shape[0]))
        if is_q:
            # Create dummy zero actions for Q evaluation
            action_dim = agent.config.get("action_dim", 2)
            # Map module to its corresponding chunk size key
            key = "backup_chunk_size" if value_module in ["critic", "q_trans"] else "policy_chunk_size"
            c_size = agent.config.get("chunk_size", agent.config.get(key, 1))
            
            actions = jnp.zeros((obs_batch.shape[0], c_size * action_dim))
            logits = agent.network.select(value_module)(obs_batch, goals=goals, actions=actions)
        else:
            # Value network doesn't require actions
            logits = agent.network.select(value_module)(obs_batch, goals=goals)
        v = jax.nn.sigmoid(logits)
        return v.mean(axis=0) if v.ndim == 2 else v

    images = {}
    for i, task_info in enumerate(task_infos):
        tid = task_info.get("task_name", task_info.get("task_id", i + 1))
        task_id = i + 1
        _, info = env.reset(options=dict(task_id=task_id, render_goal=False))
        goal_xy = info.get("goal")
        if goal_xy is None:
            continue
        goal_xy = np.array(goal_xy, dtype=np.float32)

        # V was trained with full obs as goals — find the dataset observation
        # whose oracle_rep is closest to the task goal oracle_rep.
        # However, oracle_critic (student) expects the compact goal directly.
        oracle_mode = agent.config.get("oracle_distill", False)
        use_oracle_rep_goals = agent.config.get("use_oracle_rep_goals", False)
        use_compact_goal = (value_module in ["oracle_critic", "action_critic"]) or (not oracle_mode) or use_oracle_rep_goals

        dists = np.linalg.norm(xy_all_full - goal_xy[None], axis=-1)
        if use_compact_goal:
            goal_obs = xy_all_full[np.argmin(dists)]
        else:
            goal_obs = obs_all_full[np.argmin(dists)]

        v_vals = []
        for start in range(0, len(obs_all), batch_size):
            ob = jnp.array(obs_all[start:start + batch_size])
            v_vals.append(np.array(eval_v(ob, jnp.array(goal_obs))))
        v_vals = np.concatenate(v_vals)

        fig, ax = plt.subplots(figsize=(10, 7))
        _draw_maze(ax, GIANT_MAP)
        sc = ax.scatter(xy_all[:, 0], xy_all[:, 1], c=v_vals, cmap="viridis",
                        s=4, alpha=0.6, vmin=0.0, vmax=max(v_vals.max(), 1e-3))
        prefix = "q_map" if is_q else "value_map"
        plt.colorbar(sc, ax=ax, label=f"{'Q(s, a=0, g)' if is_q else 'V(s, g)'}")
        ax.scatter(goal_xy[0], goal_xy[1], marker="*", s=400, c="crimson", zorder=10)
        ax.set_aspect("equal")
        ax.set_title(f"{prefix} — step {step} — task {tid}  ({'Q' if is_q else 'V'}∈[{v_vals.min():.2f},{v_vals.max():.2f}])")
        plt.tight_layout()
        images[f"{prefix}/task_{tid}"] = wandb.Image(_fig_to_pil(fig))
        plt.close(fig)

    return images


def main(_):
    if FLAGS.run_name is not None:
        exp_name = FLAGS.run_name
    else:
        exp_name = get_exp_name(FLAGS.seed)
    
    if FLAGS.run_name_suffix is not None:
        exp_name += FLAGS.run_name_suffix

    project = "mrl"
    setup_wandb(project=project, group=FLAGS.run_group, name=exp_name, mode=os.environ.get("WANDB_MODE", "online"))

    FLAGS.save_dir = os.path.join(
        FLAGS.save_dir, project, FLAGS.run_group, exp_name
    )
    os.makedirs(FLAGS.save_dir, exist_ok=True)
    flag_dict = get_flag_dict()
    with open(os.path.join(FLAGS.save_dir, "flags.json"), "w") as f:
        json.dump(flag_dict, f)

    config = FLAGS.agent
    if FLAGS.dataset_dir is None:
        datasets = [None]
    elif os.path.isfile(FLAGS.dataset_dir):
        datasets = [FLAGS.dataset_dir]
    else:
        datasets = [
            file
            for file in sorted(glob.glob(f"{FLAGS.dataset_dir}/*.npz"))
            if "-val.npz" not in file
        ]
    if FLAGS.num_datasets is not None:
        datasets = datasets[: FLAGS.num_datasets]
    dataset_idx = 0
    env, train_dataset, val_dataset = make_env_and_datasets(
        FLAGS.env_name, dataset_path=datasets[dataset_idx]
    )

    random.seed(FLAGS.seed)
    np.random.seed(FLAGS.seed)
    dataset_class_dict = {
        "GCDataset": GCDataset,
        "ConquerTRLDataset": ConquerTRLDataset,
        "NStepTRLDataset": NStepTRLDataset,
    }
    dataset_class = dataset_class_dict[config["dataset"]["dataset_class"]]
    train_dataset = dataset_class(Dataset.create(**train_dataset), config)
    val_dataset = dataset_class(Dataset.create(**val_dataset), config)

    example_batch = train_dataset.sample(1)

    agent_class = agents[config["agent_name"]]
    agent = agent_class.create(
        FLAGS.seed,
        example_batch,
        config,
    )

    if FLAGS.restore_path is not None:
        agent = restore_agent(agent, FLAGS.restore_path, FLAGS.restore_epoch)

    if FLAGS.restore_actor_path is not None:
        agent = restore_actor_only(
            agent, FLAGS.restore_actor_path, FLAGS.restore_actor_epoch,
            src_module_name=FLAGS.restore_actor_src_module,
        )

    # DCRL-max scores candidate subgoals with the live critic while building its
    # recursion tree. example_batch above was sampled before the agent existed
    # (midpoint fallback); set_agent discards that schedule so the first real
    # batch is built from the initialized critic.
    if hasattr(train_dataset, "set_agent"):
        train_dataset.set_agent(agent)

    train_logger = CsvLogger(os.path.join(FLAGS.save_dir, "train.csv"))
    eval_logger = CsvLogger(os.path.join(FLAGS.save_dir, "eval.csv"))
    first_time = time.time()
    last_time = time.time()

    if FLAGS.save_interval != 0:
        save_agent(agent, FLAGS.save_dir, 0)

    for i in tqdm.tqdm(
        range(1, FLAGS.offline_steps + 1), smoothing=0.1, dynamic_ncols=True
    ):
        batch = train_dataset.sample(config["batch_size"])
        agent, update_info = agent.update(batch)

        if FLAGS.finite_check_interval and i % FLAGS.finite_check_interval == 0:
            checked_metrics = jax.device_get(update_info)
            nonfinite_metrics = [
                name
                for name, value in checked_metrics.items()
                if not np.all(np.isfinite(np.asarray(value)))
            ]
            if nonfinite_metrics:
                raise FloatingPointError(
                    f"Non-finite training metrics at step {i}: "
                    + ", ".join(nonfinite_metrics)
                )

        if i % FLAGS.log_interval == 0:
            train_metrics = {f"training/{k}": v for k, v in update_info.items()}

            val_batch = val_dataset.sample(config["batch_size"])
            _, val_info = agent.total_loss(val_batch, grad_params=None)
            train_metrics.update({f"validation/{k}": v for k, v in val_info.items()})

            train_metrics["time/epoch_time"] = (
                time.time() - last_time
            ) / FLAGS.log_interval
            train_metrics["time/total_time"] = time.time() - first_time
            last_time = time.time()
            wandb.log(train_metrics, step=i)
            train_logger.log(train_metrics, step=i)

        if FLAGS.eval_interval != 0 and i % FLAGS.eval_interval == 0:
            renders = []
            eval_metrics = {}
            overall_metrics = defaultdict(list)
            if hasattr(env.unwrapped, "task_infos"):
                task_infos = env.unwrapped.task_infos
            elif hasattr(env, "task_infos"):
                task_infos = env.task_infos
            else:
                task_infos = None
            
            if task_infos is None:
                print(f"Skipping evaluation at step {i} because env lacks task_infos (e.g. DummyFurnitureEnv).")
            else:
                num_tasks = len(task_infos)
                for task_id in tqdm.trange(1, num_tasks + 1):
                    task_name = task_infos[task_id - 1]["task_name"]
                    eval_info, trajs, cur_renders = evaluate(
                        agent=agent,
                        env=env,
                        env_name=FLAGS.env_name,
                        goal_conditioned=True,
                        task_id=task_id,
                        config=config,
                        num_eval_episodes=FLAGS.eval_episodes,
                        num_video_episodes=FLAGS.video_episodes,
                        video_frame_skip=FLAGS.video_frame_skip,
                        eval_temperature=FLAGS.eval_temperature,
                        eval_gaussian=FLAGS.eval_gaussian,
                    )
                    renders.extend(cur_renders)
                    metric_names = [
                        "success",
                        "episode.success",
                        "episode.final_reward",
                        "episode.return",
                        "episode.length",
                        "episode.duration",
                    ]
                    eval_metrics.update(
                        {
                            f"evaluation/{task_name}_{k}": v
                            for k, v in eval_info.items()
                            if k in metric_names
                        }
                    )
                    for k, v in eval_info.items():
                        if k in metric_names:
                            overall_metrics[k].append(v)
                for k, v in overall_metrics.items():
                    eval_metrics[f"evaluation/overall_{k}"] = np.mean(v)
                if FLAGS.video_episodes > 0:
                    video = get_wandb_video(renders=renders, n_cols=5)
                    eval_metrics["video"] = video
    
                wandb.log(eval_metrics, step=i)
                eval_logger.log(eval_metrics, step=i)

        if FLAGS.viz_value_interval != 0 and i % FLAGS.viz_value_interval == 0:
            agent_params = agent.network.params
            viz_images = {}
            
            if "modules_value" in agent_params:
                v_images = visualize_value_maps(agent, train_dataset, env, step=i, value_module="value")
                viz_images.update(v_images)
                
            if "modules_critic" in agent_params:
                q_images = visualize_value_maps(agent, train_dataset, env, step=i, value_module="critic", is_q=True)
                viz_images.update(q_images)

            if "modules_oracle_critic" in agent_params:
                oq_images = visualize_value_maps(agent, train_dataset, env, step=i, value_module="oracle_critic", is_q=True)
                viz_images.update({f"oracle_{k}": v for k, v in oq_images.items()})

            if "modules_v_trans" in agent_params:
                v_trans_images = visualize_value_maps(agent, train_dataset, env, step=i, value_module="v_trans")
                viz_images.update({f"trans_{k}": v for k, v in v_trans_images.items()})

            if "modules_q_trans" in agent_params:
                q_trans_images = visualize_value_maps(agent, train_dataset, env, step=i, value_module="q_trans", is_q=True)
                viz_images.update({f"trans_q_{k}": v for k, v in q_trans_images.items()})

            if "modules_q_policy" in agent_params:
                q_policy_images = visualize_value_maps(agent, train_dataset, env, step=i, value_module="q_policy", is_q=True)
                viz_images.update({f"policy_q_{k}": v for k, v in q_policy_images.items()})
                
            if viz_images:
                wandb.log(viz_images, step=i)

        if i % FLAGS.save_interval == 0:
            save_agent(agent, FLAGS.save_dir, i)

        if (
            FLAGS.dataset_replace_interval != 0
            and i % FLAGS.dataset_replace_interval == 0
            and len(datasets) > 1
        ):
            dataset_idx = (dataset_idx + 1) % len(datasets)
            train_dataset, val_dataset = make_env_and_datasets(
                FLAGS.env_name,
                dataset_path=datasets[dataset_idx],
                dataset_only=True,
                cur_env=env,
            )
            train_dataset = dataset_class(Dataset.create(**train_dataset), config)
            val_dataset = dataset_class(Dataset.create(**val_dataset), config)
            # DCRL-max builds its recursion tree with the live critic; re-attach
            # after every dataset rebuild so the splits track the current Q.
            if hasattr(train_dataset, "set_agent"):
                train_dataset.set_agent(agent)

        # DCRL-max: refresh the critic-scored schedule on a fixed cadence, even
        # for single-file datasets (where the replace block above never fires).
        # Without this, the argmax schedule is built once with the untrained
        # critic and frozen for the whole run. set_agent invalidates the cached
        # schedule; it is rebuilt lazily on the next sample() with the current Q.
        if (
            FLAGS.schedule_rebuild_interval != 0
            and i > 0
            and i % FLAGS.schedule_rebuild_interval == 0
            and hasattr(train_dataset, "set_agent")
        ):
            train_dataset.set_agent(agent)

    # Final Save
    save_agent(agent, FLAGS.save_dir, FLAGS.offline_steps)
    
    train_logger.close()
    eval_logger.close()


if __name__ == "__main__":
    app.run(main)
