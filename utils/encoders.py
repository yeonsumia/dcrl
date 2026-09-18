import functools
from typing import Sequence

import flax.linen as nn
import jax
import jax.numpy as jnp

from utils.networks import MLP


class ResnetStack(nn.Module):
    """ResNet stack module."""

    num_features: int
    num_blocks: int
    max_pooling: bool = True

    @nn.compact
    def __call__(self, x):
        initializer = nn.initializers.xavier_uniform()
        conv_out = nn.Conv(
            features=self.num_features,
            kernel_size=(3, 3),
            strides=1,
            kernel_init=initializer,
            padding="SAME",
        )(x)

        if self.max_pooling:
            conv_out = nn.max_pool(
                conv_out,
                window_shape=(3, 3),
                padding="SAME",
                strides=(2, 2),
            )

        for _ in range(self.num_blocks):
            block_input = conv_out
            conv_out = nn.relu(conv_out)
            conv_out = nn.Conv(
                features=self.num_features,
                kernel_size=(3, 3),
                strides=1,
                padding="SAME",
                kernel_init=initializer,
            )(conv_out)

            conv_out = nn.relu(conv_out)
            conv_out = nn.Conv(
                features=self.num_features,
                kernel_size=(3, 3),
                strides=1,
                padding="SAME",
                kernel_init=initializer,
            )(conv_out)
            conv_out += block_input

        return conv_out


class ImpalaEncoder(nn.Module):
    """IMPALA encoder."""

    width: int = 1
    stack_sizes: tuple = (16, 32, 32)
    num_blocks: int = 2
    dropout_rate: float = None
    mlp_hidden_dims: Sequence[int] = (512,)
    layer_norm: bool = False

    def setup(self):
        stack_sizes = self.stack_sizes
        self.stack_blocks = [
            ResnetStack(
                num_features=stack_sizes[i] * self.width,
                num_blocks=self.num_blocks,
            )
            for i in range(len(stack_sizes))
        ]
        if self.dropout_rate is not None:
            self.dropout = nn.Dropout(rate=self.dropout_rate)

    @nn.compact
    def __call__(self, x, train=True, cond_var=None):
        x = x.astype(jnp.float32) / 255.0

        conv_out = x

        for idx in range(len(self.stack_blocks)):
            conv_out = self.stack_blocks[idx](conv_out)
            if self.dropout_rate is not None:
                conv_out = self.dropout(conv_out, deterministic=not train)

        conv_out = nn.relu(conv_out)
        if self.layer_norm:
            conv_out = nn.LayerNorm()(conv_out)
        out = conv_out.reshape((*x.shape[:-3], -1))

        out = MLP(
            self.mlp_hidden_dims, activate_final=True, layer_norm=self.layer_norm
        )(out)

        return out


class GCEncoder(nn.Module):
    """Helper module to handle inputs to goal-conditioned networks.

    It takes in observations (s) and goals (g) and returns the concatenation of `state_encoder(s)`, `goal_encoder(g)`,
    and `concat_encoder([s, g])`. It ignores the encoders that are not provided. This way, the module can handle both
    early and late fusion (or their variants) of state and goal information.
    """

    state_encoder: nn.Module = None
    goal_encoder: nn.Module = None
    concat_encoder: nn.Module = None

    @nn.compact
    def __call__(self, observations, goals=None, goal_encoded=False):
        """Returns the representations of observations and goals.

        If `goal_encoded` is True, `goals` is assumed to be already encoded representations. In this case, either
        `goal_encoder` or `concat_encoder` must be None.
        """
        reps = []
        if self.state_encoder is not None:
            reps.append(self.state_encoder(observations))
        if goals is not None:
            if goal_encoded:
                # Can't have both goal_encoder and concat_encoder in this case.
                assert self.goal_encoder is None or self.concat_encoder is None
                reps.append(goals)
            else:
                if self.goal_encoder is not None:
                    reps.append(self.goal_encoder(goals))
                if self.concat_encoder is not None:
                    reps.append(
                        self.concat_encoder(
                            jnp.concatenate([observations, goals], axis=-1)
                        )
                    )
        reps = jnp.concatenate(reps, axis=-1)
        return reps


class ImpalaStaticGCEncoder(nn.Module):
    """Single-camera (static-only) IMPALA GC encoder.

    Single trainable IMPALA trunk over the static camera: input layout
    (each of obs/goal is flat ``[ static(SH*SW*3, 0..255 fp16) | proprio(P) ]``)
    and identical output contract (``concat([obs_feat(512), obs_proprio(P),
    goal_feat(512), goal_proprio(P)])``), so every downstream dimension is
    unchanged and checkpoints differ only in the encoder subtree.

    Motivation: a deep ImageNet backbone carries ~21M trainable params and the
    pixel-CALVIN actor overfits hard (val/train 7-9x, vs 1.06x on state).
    Freezing it removed the overfitting but destroyed control (seq_1 0.95 ->
    0.56), i.e. too little capacity.  IMPALA-small sits between, and is the
    encoder DCRL already solves visual OGBench with.

    ImpalaEncoder normalizes /255 internally and there is no ImageNet
    pretraining to match, so no mean/std normalization here -- CALVIN renders
    are synthetic, not natural photographs.

    Note on resolution: OGBench feeds this backbone 64x64, giving 8x8 final
    feature maps; CALVIN's 128x128 gives 16x16, so the post-conv MLP is larger
    (8192->512 rather than 2048->512), at ~5x fewer params than a ResNet-34.
    """
    static_h: int = 128
    static_w: int = 128
    img_c: int = 3
    proprio_dim: int = 15
    num_blocks: int = 1                      # matches impala_small
    stack_sizes: tuple = (16, 32, 32)

    @nn.compact
    def __call__(self, x):
        s_flat = self.static_h * self.static_w * self.img_c
        D = s_flat + self.proprio_dim
        obs, goal = x[..., :D], x[..., D:2 * D]
        # One backbone instance, called twice -> shared params across obs/goal,
        # exactly as the static-camera layout requires.
        backbone = ImpalaEncoder(
            num_blocks=self.num_blocks, stack_sizes=self.stack_sizes
        )

        def enc(v):
            s = v[..., :s_flat].reshape(
                *v.shape[:-1], self.static_h, self.static_w, self.img_c
            )
            return backbone(s), v[..., s_flat:]

        of, op = enc(obs)
        gf, gp = enc(goal)
        return jnp.concatenate([of, op, gf, gp], axis=-1)


class ImpalaStaticStateEncoder(nn.Module):
    """Single-observation IMPALA encoder (no goal).

    Takes ONE flat ``[ static(SH*SW*3, 0..255) | proprio(P) ]`` vector and returns
    ``concat([feat(512), proprio(P)])``.  ImpalaStaticGCEncoder is a
    ``concat_encoder``: it consumes ``concat([obs, goal])`` and cannot encode a
    lone observation or a lone goal.

    Needed for HIQL with latent subgoals.  GCEncoder's ``goal_encoded=True`` path
    appends the (already-encoded) goal and SKIPS concat_encoder, so a network
    that must accept a latent goal has to obtain its observation representation
    from ``state_encoder`` instead.  This is also the module that defines the
    goal representation phi(g) the high-level actor predicts.
    """
    static_h: int = 128
    static_w: int = 128
    img_c: int = 3
    proprio_dim: int = 15
    num_blocks: int = 1
    stack_sizes: tuple = (16, 32, 32)

    @nn.compact
    def __call__(self, x):
        s_flat = self.static_h * self.static_w * self.img_c
        img = x[..., :s_flat].reshape(
            *x.shape[:-1], self.static_h, self.static_w, self.img_c)
        feat = ImpalaEncoder(
            num_blocks=self.num_blocks, stack_sizes=self.stack_sizes)(img)
        return jnp.concatenate([feat, x[..., s_flat:]], axis=-1)


encoder_modules = {
    "impala": ImpalaEncoder,
    "impala_static": ImpalaStaticGCEncoder,
    "impala_static_state": ImpalaStaticStateEncoder,
    "impala_debug": functools.partial(ImpalaEncoder, num_blocks=1, stack_sizes=(4, 4)),
    "impala_small": functools.partial(ImpalaEncoder, num_blocks=1),
    "impala_large": functools.partial(
        ImpalaEncoder, stack_sizes=(64, 128, 128), mlp_hidden_dims=(1024,)
    ),
}
