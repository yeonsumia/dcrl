import functools
import glob
import os
import pickle
from typing import Any, Dict, Mapping, Sequence

import flax
import flax.linen as nn
import jax
import jax.numpy as jnp
import optax
import sys
import numpy.core

# Numpy 2.0 compatibility for pickle loading in numpy 1.x environments
if 'numpy._core' not in sys.modules:
    sys.modules['numpy._core'] = sys.modules['numpy.core']
if 'numpy._core.multiarray' not in sys.modules:
    sys.modules['numpy._core.multiarray'] = sys.modules['numpy.core.multiarray']
if 'numpy._core.numeric' not in sys.modules:
    sys.modules['numpy._core.numeric'] = sys.modules['numpy.core.numeric']

nonpytree_field = functools.partial(flax.struct.field, pytree_node=False)


class ModuleDict(nn.Module):
    """A dictionary of modules.

    This allows sharing parameters between modules and provides a convenient way to access them.

    Attributes:
        modules: Dictionary of modules.
    """

    modules: Dict[str, nn.Module]

    @nn.compact
    def __call__(self, *args, name=None, **kwargs):
        """Forward pass.

        For initialization, call with `name=None` and provide the arguments for each module in `kwargs`.
        Otherwise, call with `name=<module_name>` and provide the arguments for that module.
        """
        if name is None:
            if kwargs.keys() != self.modules.keys():
                raise ValueError(
                    f"When `name` is not specified, kwargs must contain the arguments for each module. "
                    f"Got kwargs keys {kwargs.keys()} but module keys {self.modules.keys()}"
                )
            out = {}
            for key, value in kwargs.items():
                if isinstance(value, Mapping):
                    out[key] = self.modules[key](**value)
                elif isinstance(value, Sequence):
                    out[key] = self.modules[key](*value)
                else:
                    out[key] = self.modules[key](value)
            return out

        return self.modules[name](*args, **kwargs)


class TrainState(flax.struct.PyTreeNode):
    """Custom train state for models.

    Attributes:
        step: Counter to keep track of the training steps. It is incremented by 1 after each `apply_gradients` call.
        apply_fn: Apply function of the model.
        model_def: Model definition.
        params: Parameters of the model.
        tx: optax optimizer.
        opt_state: Optimizer state.
    """

    step: int
    apply_fn: Any = nonpytree_field()
    model_def: Any = nonpytree_field()
    params: Any
    tx: Any = nonpytree_field()
    opt_state: Any

    @classmethod
    def create(cls, model_def, params, tx=None, **kwargs):
        """Create a new train state."""
        if tx is not None:
            opt_state = tx.init(params)
        else:
            opt_state = None

        return cls(
            step=1,
            apply_fn=model_def.apply,
            model_def=model_def,
            params=params,
            tx=tx,
            opt_state=opt_state,
            **kwargs,
        )

    def __call__(self, *args, params=None, method=None, **kwargs):
        """Forward pass.

        When `params` is not provided, it uses the stored parameters.

        The typical use case is to set `params` to `None` when you want to *stop* the gradients, and to pass the current
        traced parameters when you want to flow the gradients. In other words, the default behavior is to stop the
        gradients, and you need to explicitly provide the parameters to flow the gradients.

        Args:
            *args: Arguments to pass to the model.
            params: Parameters to use for the forward pass. If `None`, it uses the stored parameters, without flowing
                the gradients.
            method: Method to call in the model. If `None`, it uses the default `apply` method.
            **kwargs: Keyword arguments to pass to the model.
        """
        if params is None:
            params = self.params
        variables = {"params": params}
        if method is not None:
            method_name = getattr(self.model_def, method)
        else:
            method_name = None

        return self.apply_fn(variables, *args, method=method_name, **kwargs)

    def select(self, name):
        """Helper function to select a module from a `ModuleDict`."""
        return functools.partial(self, name=name)

    def apply_gradients(self, grads, **kwargs):
        """Apply the gradients and return the updated state."""
        updates, new_opt_state = self.tx.update(grads, self.opt_state, self.params)
        new_params = optax.apply_updates(self.params, updates)

        return self.replace(
            step=self.step + 1,
            params=new_params,
            opt_state=new_opt_state,
            **kwargs,
        )

    def apply_loss_fn(self, loss_fn):
        """Apply the loss function and return the updated state and info.

        It additionally computes the gradient statistics and adds them to the dictionary.
        """
        grads, info = jax.grad(loss_fn, has_aux=True)(self.params)

        grad_max = jax.tree_util.tree_map(jnp.max, grads)
        grad_min = jax.tree_util.tree_map(jnp.min, grads)
        grad_norm = jax.tree_util.tree_map(jnp.linalg.norm, grads)

        grad_max_flat = jnp.concatenate(
            [jnp.reshape(x, -1) for x in jax.tree_util.tree_leaves(grad_max)], axis=0
        )
        grad_min_flat = jnp.concatenate(
            [jnp.reshape(x, -1) for x in jax.tree_util.tree_leaves(grad_min)], axis=0
        )
        grad_norm_flat = jnp.concatenate(
            [jnp.reshape(x, -1) for x in jax.tree_util.tree_leaves(grad_norm)], axis=0
        )

        final_grad_max = jnp.max(grad_max_flat)
        final_grad_min = jnp.min(grad_min_flat)
        final_grad_norm = jnp.linalg.norm(grad_norm_flat, ord=1)

        info.update(
            {
                "grad/max": final_grad_max,
                "grad/min": final_grad_min,
                "grad/norm": final_grad_norm,
            }
        )

        return self.apply_gradients(grads=grads), info


def save_agent(agent, save_dir, epoch):
    """Save the agent to a file.

    Args:
        agent: Agent.
        save_dir: Directory to save the agent.
        epoch: Epoch number.
    """

    save_dict = dict(
        agent=flax.serialization.to_state_dict(agent),
    )
    save_path = os.path.join(save_dir, f"params_{epoch}.pkl")
    with open(save_path, "wb") as f:
        pickle.dump(save_dict, f)

    print(f"Saved to {save_path}")


def restore_agent(agent, restore_path, restore_epoch):
    """Restore the agent from a file.

    Args:
        agent: Agent.
        restore_path: Path to the directory containing the saved agent.
        restore_epoch: Epoch number.
    """
    candidates = glob.glob(restore_path)

    assert len(candidates) == 1, f"Found {len(candidates)} candidates: {candidates}"

    restore_path = candidates[0] + f"/params_{restore_epoch}.pkl"

    with open(restore_path, "rb") as f:
        load_dict = pickle.load(f)

    agent = flax.serialization.from_state_dict(agent, load_dict["agent"])

    print(f"Restored from {restore_path}")

    return agent


def restore_actor_only(agent, restore_path, restore_epoch, module_name="actor",
                        src_module_name=None):
    """Restore only the actor module's params from a checkpoint.

    Used for critic-isolation experiments: load a pretrained actor (frozen
    via agent.config.freeze_actor=True), train only the critic from scratch.
    Other modules in `agent` (critic, target_critic, oracle_critic, etc.)
    keep their fresh init.

    Args:
        src_module_name: Key in the source checkpoint (default: same as module_name).
            Use "actor_bc" when loading from a DQC checkpoint into a ConquerTRL agent.
    """
    src_key = src_module_name if src_module_name is not None else module_name

    candidates = glob.glob(restore_path)
    assert len(candidates) == 1, f"Found {len(candidates)} candidates: {candidates}"
    restore_path = candidates[0] + f"/params_{restore_epoch}.pkl"

    with open(restore_path, "rb") as f:
        load_dict = pickle.load(f)

    loaded_module_params = (
        load_dict["agent"]["network"]["params"][f"modules_{src_key}"]
    )

    current_state = flax.serialization.to_state_dict(agent)
    current_state["network"]["params"][f"modules_{module_name}"] = loaded_module_params
    agent = flax.serialization.from_state_dict(agent, current_state)

    print(f"Restored '{src_key}' → '{module_name}' params from {restore_path}")
    return agent


def _prefix_mask(tree, prefixes, path=()):
    """Boolean mask tree selecting leaves whose top-level module is in `prefixes`."""
    if isinstance(tree, dict):
        return {
            key: _prefix_mask(value, prefixes, path + (key,))
            for key, value in tree.items()
        }
    return bool(path and path[0] in prefixes)


def add_grad_clip(config, network_tx, network_params,
                  critic_prefixes=("modules_critic",),
                  actor_prefixes=("modules_actor",)):
    """Wrap `network_tx` with global-norm gradient clipping.

    Mirrors the clipping built inline in agents/dcrl_nstep.py so baselines and
    DCRL share an identical optimizer structure:

      critic_only_grad_clip=False -> chain(clip_all, tx)
      critic_only_grad_clip=True,  actor_grad_clip_norm=0
                                  -> chain(masked(clip, critic), tx)
      critic_only_grad_clip=True,  actor_grad_clip_norm>0
                                  -> chain(masked(clip, critic),
                                           masked(clip, actor), tx)
    """
    # clip_by_global_norm propagates NaN (a NaN global norm scales everything to
    # NaN), so clipping alone cannot contain a diverged loss.  zero_nans turns a
    # poisoned gradient into a no-op update, keeping params finite.  Note it does
    # NOT stop main.py's finite_check from aborting on a NaN *metric* -- that
    # guard is deliberate; this only prevents parameter corruption.
    pre = [optax.zero_nans()] if config.get("zero_nan_grads", False) else []

    if config.get("grad_clip_norm", 0.0) <= 0:
        return optax.chain(*pre, network_tx) if pre else network_tx

    clip_tx = optax.clip_by_global_norm(config["grad_clip_norm"])
    if not config.get("critic_only_grad_clip", False):
        return optax.chain(*pre, clip_tx, network_tx)

    # Clip the online critic (encoder + head) as one group.  target_critic is
    # updated only by EMA and stays outside every transform.
    clip_tx = optax.masked(clip_tx, _prefix_mask(network_params, critic_prefixes))

    actor_clip_norm = config.get("actor_grad_clip_norm", 0.0)
    if actor_clip_norm > 0:
        actor_clip_tx = optax.masked(
            optax.clip_by_global_norm(actor_clip_norm),
            _prefix_mask(network_params, actor_prefixes),
        )
        return optax.chain(*pre, clip_tx, actor_clip_tx, network_tx)

    return optax.chain(*pre, clip_tx, network_tx)
