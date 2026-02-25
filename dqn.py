"""
Double DQN Agent for Snake
==========================

Production-quality Deep Q-Network implementation designed to train against
the ``SnakeGameEnv`` defined in ``snake.py``.

Key design decisions
--------------------
* **Rich ray-cast observation** — 8-directional rays report normalised
  distances to walls, body segments, and food.  Gives the agent spatial
  awareness far beyond the immediate neighbourhood (32 features vs. the
  legacy 11).  See ``SnakeGameEnv.get_rich_observation()``.
* **Double DQN** — decouples action *selection* (policy net) from action
  *evaluation* (target net), reducing overestimation bias that plagues
  vanilla DQN (van Hasselt et al., 2016).
* **Polyak (soft) target updates** — smoother than periodic hard copies;
  ``θ_target ← τ·θ_policy + (1−τ)·θ_target`` every gradient step.
* **Huber (Smooth-L1) loss** — clips gradient magnitude for large TD
  errors, preventing destructive updates.
* **LayerNorm** instead of BatchNorm — RL mini-batch statistics are
  non-stationary; LayerNorm normalises per-sample, keeping training stable.
* **Orthogonal initialisation** — preserves gradient norms through deep
  networks (Saxe et al., 2014).
* **Pre-allocated NumPy replay buffer** — O(1) push, vectorised batch
  sampling; avoids per-transition Python-object overhead.

Usage
-----
    Train:   ``python dqn.py train [--steps N] [--lr F] ...``
    Watch:   ``python dqn.py watch checkpoints/best.pt [--fps 15]``

All hyperparameters are in ``DQNConfig`` and overridable via CLI flags.
"""

from __future__ import annotations

import argparse
import dataclasses
import logging
import math
import os
import random
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from snake import SnakeGameEnv

# ── Module logger ──────────────────────────────────────────────────────────
logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════════════
# Reproducibility & Hardware
# ═══════════════════════════════════════════════════════════════════════════

def set_global_seed(seed: int) -> None:
    """Lock every RNG source for full reproducibility.

    Parameters
    ----------
    seed : int
        The seed value applied to ``random``, ``numpy``, and ``torch``.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    # Deterministic CUDA kernels (may reduce throughput).
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    """Auto-detect the best available accelerator: CUDA → MPS → CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# ═══════════════════════════════════════════════════════════════════════════
# Configuration
# ═══════════════════════════════════════════════════════════════════════════

@dataclass(frozen=True)
class DQNConfig:
    """Immutable bag of every hyperparameter.

    Frozen so that a config cannot be silently mutated mid-training.
    Serialised into every checkpoint for full experiment traceability.
    """

    # ── Environment ────────────────────────────────────────────────────
    grid_width: int = 20
    grid_height: int = 15

    # ── Network architecture ───────────────────────────────────────────
    obs_dim: int = 32          # len(SnakeGameEnv.get_rich_observation())
    action_dim: int = 4        # UP, RIGHT, DOWN, LEFT
    hidden_dim: int = 256
    num_hidden_layers: int = 3 # Deeper torso for 32-dim ray-cast input

    # ── Optimisation ───────────────────────────────────────────────────
    total_steps: int = 500_000
    batch_size: int = 64
    learning_rate: float = 5e-4
    gamma: float = 0.99        # Discount factor
    tau: float = 5e-3          # Polyak averaging coefficient
    grad_clip_norm: float = 10.0

    # ── Replay buffer ──────────────────────────────────────────────────
    buffer_capacity: int = 100_000
    min_buffer_size: int = 1_000   # Warm-up transitions before training

    # ── Exploration (exponential ε-decay) ──────────────────────────────
    eps_start: float = 1.0
    eps_end: float = 0.01
    eps_decay_steps: int = 200_000

    # ── LR schedule (StepLR) ──────────────────────────────────────────
    lr_step_size: int = 100_000    # Decay every N *gradient* steps
    lr_gamma: float = 0.5

    # ── Checkpointing & logging ────────────────────────────────────────
    checkpoint_dir: str = "checkpoints"
    log_interval: int = 50         # Log every N *episodes*
    checkpoint_interval: int = 10_000   # Save every N *env* steps
    eval_interval: int = 10_000         # Evaluate every N *env* steps
    eval_episodes: int = 10

    # ── AMP (Automatic Mixed Precision) ────────────────────────────────
    use_amp: bool = False   # Marginal benefit for a small MLP; opt-in.

    # ── Seed ───────────────────────────────────────────────────────────
    seed: int = 42


# ═══════════════════════════════════════════════════════════════════════════
# Replay Buffer
# ═══════════════════════════════════════════════════════════════════════════

class ReplayBuffer:
    """Fixed-capacity circular buffer backed by pre-allocated NumPy arrays.

    Why NumPy arrays instead of a Python ``deque`` of tuples?
      * One contiguous allocation per field — no per-transition object header.
      * Batch sampling is a single ``np.random.randint`` + fancy indexing
        operation, which is fully vectorised (no Python loop).

    Parameters
    ----------
    capacity : int
        Maximum number of transitions stored.
    obs_dim : int
        Dimensionality of the observation vector.
    """

    def __init__(self, capacity: int, obs_dim: int) -> None:
        self.capacity: int = capacity
        self.size: int = 0
        self._pos: int = 0

        # Pre-allocate storage.
        self._obs: np.ndarray = np.zeros((capacity, obs_dim), dtype=np.float32)
        self._actions: np.ndarray = np.zeros(capacity, dtype=np.int64)
        self._rewards: np.ndarray = np.zeros(capacity, dtype=np.float32)
        self._next_obs: np.ndarray = np.zeros((capacity, obs_dim), dtype=np.float32)
        self._dones: np.ndarray = np.zeros(capacity, dtype=np.float32)

    # ── Public API ─────────────────────────────────────────────────────

    def push(
        self,
        obs: np.ndarray,
        action: int,
        reward: float,
        next_obs: np.ndarray,
        done: bool,
    ) -> None:
        """Store one transition, overwriting the oldest if at capacity.

        Parameters
        ----------
        obs : np.ndarray
            Observation *before* the action, shape ``[obs_dim]``.
        action : int
            Action taken.
        reward : float
            Scalar reward received.
        next_obs : np.ndarray
            Observation *after* the action, shape ``[obs_dim]``.
        done : bool
            Whether the episode terminated.
        """
        idx = self._pos
        self._obs[idx] = obs
        self._actions[idx] = action
        self._rewards[idx] = reward
        self._next_obs[idx] = next_obs
        self._dones[idx] = float(done)

        self._pos = (idx + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(
        self, batch_size: int
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Uniformly sample a random mini-batch.

        Returns
        -------
        obs : np.ndarray        — ``[batch_size, obs_dim]``
        actions : np.ndarray    — ``[batch_size]``
        rewards : np.ndarray    — ``[batch_size]``
        next_obs : np.ndarray   — ``[batch_size, obs_dim]``
        dones : np.ndarray      — ``[batch_size]``  (1.0 if terminal)
        """
        indices = np.random.randint(0, self.size, size=batch_size)
        return (
            self._obs[indices],
            self._actions[indices],
            self._rewards[indices],
            self._next_obs[indices],
            self._dones[indices],
        )

    def __len__(self) -> int:
        return self.size


# ═══════════════════════════════════════════════════════════════════════════
# Q-Network
# ═══════════════════════════════════════════════════════════════════════════

class DQNetwork(nn.Module):
    """Multi-layer perceptron Q-network.

    Architecture
    ------------
        Input(obs_dim)
          → [Linear → LayerNorm → ReLU] × ``num_hidden_layers``
          → Linear(action_dim)

    LayerNorm is chosen over BatchNorm because RL batch statistics are
    non-stationary and batch sizes can be small.  LayerNorm normalises
    *across features within each sample*, providing consistent gradients
    regardless of batch composition.

    Parameters
    ----------
    obs_dim : int
        Observation vector length.
    action_dim : int
        Number of discrete actions (= output neurons).
    hidden_dim : int
        Width of every hidden layer.
    num_hidden_layers : int
        Depth of the torso (excluding the output projection).
    """

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        hidden_dim: int = 256,
        num_hidden_layers: int = 2,
    ) -> None:
        super().__init__()

        layers: List[nn.Module] = []
        in_dim = obs_dim

        for _ in range(num_hidden_layers):
            layers.extend(
                [
                    nn.Linear(in_dim, hidden_dim),
                    nn.LayerNorm(hidden_dim),
                    nn.ReLU(inplace=True),
                ]
            )
            in_dim = hidden_dim

        layers.append(nn.Linear(in_dim, action_dim))

        self.net: nn.Sequential = nn.Sequential(*layers)
        self._init_weights()

    # ── Initialisation ─────────────────────────────────────────────────

    def _init_weights(self) -> None:
        """Apply orthogonal init (Saxe et al.) for stable gradient flow."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.orthogonal_(module.weight, gain=math.sqrt(2))
                nn.init.zeros_(module.bias)

    # ── Forward ────────────────────────────────────────────────────────

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute Q-values for every action.

        Parameters
        ----------
        x : torch.Tensor
            Batch of observations, shape ``[batch_size, obs_dim]``.

        Returns
        -------
        torch.Tensor
            Q-values, shape ``[batch_size, action_dim]``.
        """
        return self.net(x)


# ═══════════════════════════════════════════════════════════════════════════
# DQN Agent
# ═══════════════════════════════════════════════════════════════════════════

class DQNAgent:
    """Double-DQN agent with soft target updates.

    Core algorithm per gradient step
    ---------------------------------
    1. Sample mini-batch ``(s, a, r, s', d)`` from replay buffer.
    2. **Policy net** selects the greedy next action:
       ``a* = argmax_a  Q_policy(s', a)``
    3. **Target net** evaluates it:
       ``y = r + γ · (1 − d) · Q_target(s', a*)``          ← Double-DQN target
    4. Minimise Huber loss between ``Q_policy(s, a)`` and ``y``.
    5. Polyak-average the target net towards the policy net.

    Parameters
    ----------
    config : DQNConfig
        Full hyperparameter specification.
    device : torch.device
        Compute device (auto-detected by caller).
    """

    def __init__(self, config: DQNConfig, device: torch.device) -> None:
        self.config = config
        self.device = device

        # ── Networks ───────────────────────────────────────────────────
        self.policy_net: DQNetwork = DQNetwork(
            config.obs_dim,
            config.action_dim,
            config.hidden_dim,
            config.num_hidden_layers,
        ).to(device)

        self.target_net: DQNetwork = DQNetwork(
            config.obs_dim,
            config.action_dim,
            config.hidden_dim,
            config.num_hidden_layers,
        ).to(device)

        # Initialise target ≡ policy.
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()  # Never trained directly.

        # ── Optimiser ──────────────────────────────────────────────────
        self.optimizer: optim.Optimizer = optim.AdamW(
            self.policy_net.parameters(),
            lr=config.learning_rate,
            amsgrad=True,  # More stable for non-stationary RL objectives.
        )

        # LR decays every ``lr_step_size`` *gradient* updates.
        self.scheduler: optim.lr_scheduler.LRScheduler = optim.lr_scheduler.StepLR(
            self.optimizer,
            step_size=config.lr_step_size,
            gamma=config.lr_gamma,
        )

        # ── Loss ───────────────────────────────────────────────────────
        self.loss_fn: nn.Module = nn.SmoothL1Loss()  # Huber loss

        # ── AMP (opt-in) ──────────────────────────────────────────────
        self.scaler: torch.amp.GradScaler = torch.amp.GradScaler(
            enabled=config.use_amp,
        )
        # float16 on CUDA; bfloat16 elsewhere (CPU/MPS).
        self._amp_dtype: torch.dtype = (
            torch.float16 if device.type == "cuda" else torch.bfloat16
        )

        # ── Replay buffer ──────────────────────────────────────────────
        self.replay_buffer: ReplayBuffer = ReplayBuffer(
            config.buffer_capacity, config.obs_dim
        )

        # ── Internal bookkeeping ───────────────────────────────────────
        self._gradient_steps: int = 0

    # ── Action selection ───────────────────────────────────────────────

    def select_action(self, obs: np.ndarray, epsilon: float) -> int:
        """ε-greedy action selection.

        Parameters
        ----------
        obs : np.ndarray
            Current observation, shape ``[obs_dim]``.
        epsilon : float
            Probability of choosing a random action (exploration).

        Returns
        -------
        int
            Chosen action index ∈ {0, 1, 2, 3}.
        """
        if random.random() < epsilon:
            return random.randint(0, self.config.action_dim - 1)

        with torch.no_grad():
            obs_t = torch.from_numpy(obs).unsqueeze(0).to(self.device)
            q_values: torch.Tensor = self.policy_net(obs_t)
            return int(q_values.argmax(dim=1).item())

    # ── Training step ──────────────────────────────────────────────────

    def train_step(self) -> Optional[float]:
        """Sample one batch and perform a single gradient update.

        Returns
        -------
        float or None
            The scalar loss (detached via ``.item()``), or ``None`` if the
            replay buffer has not yet reached ``min_buffer_size``.
        """
        cfg = self.config

        if len(self.replay_buffer) < cfg.min_buffer_size:
            return None

        # ── Sample & transfer to device (one CPU→GPU copy per tensor) ──
        obs_np, act_np, rew_np, nobs_np, done_np = self.replay_buffer.sample(
            cfg.batch_size
        )

        obs_t = torch.from_numpy(obs_np).to(self.device)        # [B, obs_dim]
        act_t = torch.from_numpy(act_np).to(self.device)        # [B]
        rew_t = torch.from_numpy(rew_np).to(self.device)        # [B]
        nobs_t = torch.from_numpy(nobs_np).to(self.device)      # [B, obs_dim]
        done_t = torch.from_numpy(done_np).to(self.device)      # [B]

        with torch.amp.autocast(
            device_type=self.device.type,
            dtype=self._amp_dtype,
            enabled=cfg.use_amp,
        ):
            # ── Current Q(s, a) for actions actually taken ─────────────
            q_all: torch.Tensor = self.policy_net(obs_t)                     # [B, A]
            q_sa: torch.Tensor = q_all.gather(
                1, act_t.unsqueeze(1)
            ).squeeze(1)                                                      # [B]

            # ── Double-DQN target ──────────────────────────────────────
            with torch.no_grad():
                # Policy net selects the best next action …
                next_q_policy: torch.Tensor = self.policy_net(nobs_t)        # [B, A]
                best_next_act: torch.Tensor = next_q_policy.argmax(
                    dim=1, keepdim=True
                )                                                             # [B, 1]

                # … target net evaluates it.
                next_q_target: torch.Tensor = self.target_net(nobs_t)        # [B, A]
                next_q: torch.Tensor = next_q_target.gather(
                    1, best_next_act
                ).squeeze(1)                                                  # [B]

                # Bellman target:  y = r + γ · Q_target(s', a*) · (1 − done)
                target: torch.Tensor = (
                    rew_t + cfg.gamma * next_q * (1.0 - done_t)
                )                                                             # [B]

            loss: torch.Tensor = self.loss_fn(q_sa, target)

        # ── Backward pass (AMP-safe even when AMP is disabled) ─────────
        self.optimizer.zero_grad(set_to_none=True)
        self.scaler.scale(loss).backward()

        # Un-scale before clipping so the threshold is in true-gradient scale.
        self.scaler.unscale_(self.optimizer)
        torch.nn.utils.clip_grad_norm_(
            self.policy_net.parameters(), cfg.grad_clip_norm
        )

        self.scaler.step(self.optimizer)
        self.scaler.update()
        self.scheduler.step()

        # ── Soft-update target network ─────────────────────────────────
        self._soft_update()

        self._gradient_steps += 1
        return loss.item()  # .item() detaches — safe for metric tracking.

    # ── Target-network synchronisation ─────────────────────────────────

    def _soft_update(self) -> None:
        """Polyak-average: θ_target ← τ·θ_policy + (1−τ)·θ_target."""
        tau = self.config.tau
        for tp, pp in zip(
            self.target_net.parameters(), self.policy_net.parameters()
        ):
            tp.data.mul_(1.0 - tau).add_(pp.data, alpha=tau)

    # ── Epsilon schedule ───────────────────────────────────────────────

    def get_epsilon(self, step: int) -> float:
        """Exponential ε-decay.

        Formula
        -------
        ``ε = ε_end + (ε_start − ε_end) · exp(−step / λ)``

        where ``λ = eps_decay_steps / 5`` so that ε is within 0.7 % of
        ``ε_end`` at ``step = eps_decay_steps`` (five time-constants).
        """
        cfg = self.config
        lam = cfg.eps_decay_steps / 5.0
        return cfg.eps_end + (cfg.eps_start - cfg.eps_end) * math.exp(-step / lam)

    # ── Checkpointing ──────────────────────────────────────────────────

    def save_checkpoint(
        self,
        path: str,
        step: int,
        episode: int,
        best_score: float,
    ) -> None:
        """Persist full training state for deterministic resumption.

        Saved keys: ``policy_net``, ``target_net``, ``optimizer``,
        ``scheduler``, ``scaler``, ``step``, ``episode``,
        ``best_score``, ``gradient_steps``, ``config``.
        """
        torch.save(
            {
                "step": step,
                "episode": episode,
                "best_score": best_score,
                "gradient_steps": self._gradient_steps,
                "policy_net": self.policy_net.state_dict(),
                "target_net": self.target_net.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "scheduler": self.scheduler.state_dict(),
                "scaler": self.scaler.state_dict(),
                "config": dataclasses.asdict(self.config),
            },
            path,
        )
        logger.info(
            "Checkpoint saved → %s  (step=%s, ep=%d)",
            path,
            f"{step:,}",
            episode,
        )

    def load_checkpoint(self, path: str) -> Dict[str, Any]:
        """Restore training state from *path*.

        Returns
        -------
        dict
            The full checkpoint dict (caller can read ``step``, etc.).
        """
        ckpt: Dict[str, Any] = torch.load(
            path, map_location=self.device, weights_only=False
        )
        self.policy_net.load_state_dict(ckpt["policy_net"])
        self.target_net.load_state_dict(ckpt["target_net"])
        self.optimizer.load_state_dict(ckpt["optimizer"])
        self.scheduler.load_state_dict(ckpt["scheduler"])
        self.scaler.load_state_dict(ckpt["scaler"])
        self._gradient_steps = ckpt.get("gradient_steps", 0)

        logger.info("Checkpoint loaded ← %s  (step=%s)", path, f"{ckpt['step']:,}")
        return ckpt


# ═══════════════════════════════════════════════════════════════════════════
# Trainer
# ═══════════════════════════════════════════════════════════════════════════

class DQNTrainer:
    """Orchestrates the full DQN training loop.

    Responsibilities
    ----------------
    * Runs the env-agent interaction loop (collect → store → sample → learn).
    * Periodically evaluates the greedy policy (ε = 0) and checkpoints the
      best model.
    * Logs rolling statistics with the ``logging`` module.

    Parameters
    ----------
    config : DQNConfig
        Hyperparameter specification.
    """

    def __init__(self, config: DQNConfig) -> None:
        self.config = config
        self.device: torch.device = get_device()

        set_global_seed(config.seed)

        # Environment (headless — no renderer during training).
        self.env: SnakeGameEnv = SnakeGameEnv(
            grid_width=config.grid_width,
            grid_height=config.grid_height,
        )

        # Agent.
        self.agent: DQNAgent = DQNAgent(config, self.device)

        # Rolling metrics.
        self._ep_scores: List[float] = []
        self._ep_lengths: List[int] = []
        self._losses: List[float] = []
        self._best_mean_score: float = -float("inf")

        # Ensure checkpoint directory exists.
        Path(config.checkpoint_dir).mkdir(parents=True, exist_ok=True)

        n_params = sum(p.numel() for p in self.agent.policy_net.parameters())
        logger.info("DQN Trainer initialised")
        logger.info("  Device       : %s", self.device)
        logger.info("  Grid         : %d × %d", config.grid_width, config.grid_height)
        logger.info("  Total steps  : %s", f"{config.total_steps:,}")
        logger.info("  Batch size   : %d", config.batch_size)
        logger.info("  Network      : %s params", f"{n_params:,}")
        logger.info("  Replay cap.  : %s", f"{config.buffer_capacity:,}")
        logger.info("  AMP          : %s", config.use_amp)

    # ── Main loop ──────────────────────────────────────────────────────

    def train(self, resume_path: Optional[str] = None) -> None:
        """Run the training loop from step 0 (or resume from checkpoint).

        Parameters
        ----------
        resume_path : str, optional
            Path to a ``.pt`` checkpoint to resume from.
        """
        cfg = self.config
        agent = self.agent
        env = self.env

        global_step: int = 0
        episode: int = 0

        # ── Resume? ───────────────────────────────────────────────────
        if resume_path and os.path.exists(resume_path):
            meta = agent.load_checkpoint(resume_path)
            global_step = meta["step"]
            episode = meta["episode"]
            self._best_mean_score = meta["best_score"]
            logger.info(
                "Resuming from step %s, episode %d",
                f"{global_step:,}",
                episode,
            )

        t_start = time.monotonic()

        # ── Outer loop: episodes ──────────────────────────────────────
        while global_step < cfg.total_steps:
            state = env.reset()
            obs: np.ndarray = env.get_rich_observation()
            ep_reward: float = 0.0
            ep_steps: int = 0
            done: bool = False

            # ── Inner loop: steps within one episode ──────────────────
            while not done and global_step < cfg.total_steps:
                epsilon = agent.get_epsilon(global_step)
                action = agent.select_action(obs, epsilon)

                state, reward, done = env.step(action)
                next_obs: np.ndarray = env.get_rich_observation()

                agent.replay_buffer.push(obs, action, reward, next_obs, done)

                loss = agent.train_step()
                if loss is not None:
                    self._losses.append(loss)

                obs = next_obs
                ep_reward += reward
                ep_steps += 1
                global_step += 1

                # Periodic checkpoint.
                if global_step % cfg.checkpoint_interval == 0:
                    ckpt_path = os.path.join(
                        cfg.checkpoint_dir, f"step_{global_step}.pt"
                    )
                    agent.save_checkpoint(
                        ckpt_path, global_step, episode, self._best_mean_score
                    )

                # Periodic evaluation.
                if global_step % cfg.eval_interval == 0:
                    mean_score = self._evaluate(cfg.eval_episodes)
                    logger.info(
                        "EVAL  step=%s  mean_score=%.2f  best=%.2f",
                        f"{global_step:,}",
                        mean_score,
                        self._best_mean_score,
                    )
                    if mean_score > self._best_mean_score:
                        self._best_mean_score = mean_score
                        best_path = os.path.join(cfg.checkpoint_dir, "best.pt")
                        agent.save_checkpoint(
                            best_path, global_step, episode, self._best_mean_score
                        )

            # ── End of episode bookkeeping ─────────────────────────────
            episode += 1
            self._ep_scores.append(float(state["score"]))
            self._ep_lengths.append(ep_steps)

            if episode % cfg.log_interval == 0:
                self._log_progress(global_step, episode, epsilon, t_start)

        # ── Final save ─────────────────────────────────────────────────
        final_path = os.path.join(cfg.checkpoint_dir, "final.pt")
        agent.save_checkpoint(final_path, global_step, episode, self._best_mean_score)

        elapsed = time.monotonic() - t_start
        logger.info(
            "Training complete — %s steps, %d episodes in %.1f s (%.0f steps/s)",
            f"{global_step:,}",
            episode,
            elapsed,
            global_step / max(elapsed, 1e-9),
        )

    # ── Greedy evaluation ──────────────────────────────────────────────

    def _evaluate(self, num_episodes: int) -> float:
        """Run *num_episodes* greedy (ε = 0) episodes; return mean score."""
        eval_env = SnakeGameEnv(
            grid_width=self.config.grid_width,
            grid_height=self.config.grid_height,
        )
        scores: List[float] = []

        for _ in range(num_episodes):
            eval_env.reset()
            obs = eval_env.get_rich_observation()
            done = False

            while not done:
                action = self.agent.select_action(obs, epsilon=0.0)
                state, _, done = eval_env.step(action)
                obs = eval_env.get_rich_observation()

            scores.append(float(state["score"]))

        return float(np.mean(scores))

    # ── Logging ────────────────────────────────────────────────────────

    def _log_progress(
        self,
        step: int,
        episode: int,
        epsilon: float,
        t_start: float,
    ) -> None:
        """Emit a structured log line with rolling statistics."""
        window = 50
        scores = self._ep_scores[-window:]
        lengths = self._ep_lengths[-window:]
        losses = self._losses[-200:] if self._losses else [0.0]

        elapsed = time.monotonic() - t_start
        sps = step / max(elapsed, 1e-9)
        lr = self.agent.optimizer.param_groups[0]["lr"]

        logger.info(
            "ep=%-6d  step=%-10s  ε=%.3f  lr=%.1e  "
            "score=%.1f±%.1f  len=%.0f  loss=%.4f  "
            "buf=%s  %.0f sps",
            episode,
            f"{step:,}",
            epsilon,
            lr,
            float(np.mean(scores)),
            float(np.std(scores)),
            float(np.mean(lengths)),
            float(np.mean(losses)),
            f"{len(self.agent.replay_buffer):,}",
            sps,
        )


# ═══════════════════════════════════════════════════════════════════════════
# Visualisation — watch a trained agent play
# ═══════════════════════════════════════════════════════════════════════════

def watch_agent(
    checkpoint_path: str,
    episodes: int = 5,
    fps: int = 15,
) -> None:
    """Load a trained checkpoint and render the greedy policy in Pygame.

    Parameters
    ----------
    checkpoint_path : str
        Path to a ``.pt`` file saved by ``DQNAgent.save_checkpoint``.
    episodes : int
        Number of games to play.
    fps : int
        Rendering frame rate.
    """
    from snake import SnakeRenderer

    device = get_device()

    # Reconstruct config from checkpoint.
    ckpt: Dict[str, Any] = torch.load(
        checkpoint_path, map_location=device, weights_only=False
    )
    config = DQNConfig(**ckpt["config"]) if "config" in ckpt else DQNConfig()

    agent = DQNAgent(config, device)
    agent.policy_net.load_state_dict(ckpt["policy_net"])
    agent.policy_net.eval()

    env = SnakeGameEnv(
        grid_width=config.grid_width, grid_height=config.grid_height
    )
    renderer = SnakeRenderer(cell_size=32)

    for ep in range(1, episodes + 1):
        state = env.reset()
        obs: np.ndarray = env.get_rich_observation()
        done = False

        while not done:
            action = agent.select_action(obs, epsilon=0.0)
            state, _, done = env.step(action)
            obs = env.get_rich_observation()
            renderer.render(state, fps=fps)

        logger.info(
            "Episode %d — Score: %d, Steps: %d",
            ep,
            state["score"],
            state["step_count"],
        )
        time.sleep(1.5)

    renderer.close()


# ═══════════════════════════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════════════════════════

def _build_parser() -> argparse.ArgumentParser:
    """Construct the CLI argument parser."""
    parser = argparse.ArgumentParser(
        description="Double-DQN Agent for Snake",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # ── train ──────────────────────────────────────────────────────────
    tp = sub.add_parser("train", help="Train the DQN agent")
    tp.add_argument("--steps", type=int, default=500_000, help="Total env steps")
    tp.add_argument("--lr", type=float, default=5e-4, help="Initial learning rate")
    tp.add_argument("--batch-size", type=int, default=64)
    tp.add_argument("--hidden-dim", type=int, default=256)
    tp.add_argument("--gamma", type=float, default=0.99, help="Discount factor")
    tp.add_argument("--buffer-size", type=int, default=100_000, help="Replay capacity")
    tp.add_argument("--grid-width", type=int, default=20)
    tp.add_argument("--grid-height", type=int, default=15)
    tp.add_argument("--seed", type=int, default=42)
    tp.add_argument("--checkpoint-dir", type=str, default="checkpoints")
    tp.add_argument("--resume", type=str, default=None, help="Checkpoint to resume")
    tp.add_argument("--amp", action="store_true", help="Enable mixed precision")

    # ── watch ──────────────────────────────────────────────────────────
    wp = sub.add_parser("watch", help="Watch a trained agent play")
    wp.add_argument("checkpoint", type=str, help="Path to .pt checkpoint")
    wp.add_argument("--episodes", type=int, default=5)
    wp.add_argument("--fps", type=int, default=15)

    return parser


def main() -> None:
    """CLI entry point."""
    args = _build_parser().parse_args()

    if args.command == "train":
        config = DQNConfig(
            grid_width=args.grid_width,
            grid_height=args.grid_height,
            hidden_dim=args.hidden_dim,
            total_steps=args.steps,
            batch_size=args.batch_size,
            learning_rate=args.lr,
            gamma=args.gamma,
            buffer_capacity=args.buffer_size,
            seed=args.seed,
            checkpoint_dir=args.checkpoint_dir,
            use_amp=args.amp,
        )
        trainer = DQNTrainer(config)
        trainer.train(resume_path=args.resume)

    elif args.command == "watch":
        watch_agent(
            args.checkpoint,
            episodes=args.episodes,
            fps=args.fps,
        )


# ═══════════════════════════════════════════════════════════════════════════
# Entry point
# ═══════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s │ %(levelname)-5s │ %(message)s",
        datefmt="%H:%M:%S",
    )
    main()
