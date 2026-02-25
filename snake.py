"""
Snake Game — Reinforcement-Learning-Friendly Pygame Implementation
==================================================================

A clean, elegant Snake game inspired by Google Snake, designed with a clear
separation between game logic and rendering so that an RL agent can interact
with the environment without any Pygame dependency.

Architecture
------------
    SnakeGameEnv   — Pure game logic. No rendering. Gym-like interface
                     (reset, step, get_state). Fully deterministic given a seed.
    SnakeRenderer  — All Pygame drawing. Receives a game state snapshot and
                     renders it. Can be disabled entirely for headless training.
    HumanController— Thin wrapper that maps keyboard input to actions.

Usage
-----
    Human play:     python snake.py
    Random agent:   python snake.py --demo
    DQN training:   python dqn.py train [--steps N] [--lr F] ...
    Watch DQN:      python dqn.py watch checkpoints/best.pt

Actions (absolute)
------------------
    0 = UP,  1 = RIGHT,  2 = DOWN,  3 = LEFT

State (for RL)
--------------
    A dict containing:
        "snake"       : list of (row, col) tuples, head-first
        "direction"   : int (0-3)
        "food"        : (row, col)
        "score"       : int
        "alive"       : bool
        "grid_width"  : int
        "grid_height" : int
        "step_count"  : int

    Convenience methods:
      - ``get_observation()``      → 11-element binary vector (legacy, simple agents).
      - ``get_rich_observation()`` → 32-element continuous vector with 8-directional
        ray-cast distances to walls/body/food, head position, and snake length.
        This is the **recommended** observation for DQN and other neural agents.
"""

from __future__ import annotations

import enum
import random
import sys
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple


# ---------------------------------------------------------------------------
# Optional imports — numpy is used only when available (for RL observations).
# Pygame is imported lazily inside the renderer so headless training works.
# ---------------------------------------------------------------------------
try:
    import numpy as np

    HAS_NUMPY = True
except ImportError:  # pragma: no cover
    HAS_NUMPY = False


# ═══════════════════════════════════════════════════════════════════════════
# Constants
# ═══════════════════════════════════════════════════════════════════════════

class Direction(enum.IntEnum):
    """Cardinal directions used as action indices."""

    UP = 0
    RIGHT = 1
    DOWN = 2
    LEFT = 3


# Movement deltas indexed by Direction value: (delta_row, delta_col).
_DIRECTION_DELTA: Dict[int, Tuple[int, int]] = {
    Direction.UP: (-1, 0),
    Direction.RIGHT: (0, 1),
    Direction.DOWN: (1, 0),
    Direction.LEFT: (0, -1),
}

# Opposite direction lookup — the snake cannot reverse into itself.
_OPPOSITE: Dict[int, int] = {
    Direction.UP: Direction.DOWN,
    Direction.RIGHT: Direction.LEFT,
    Direction.DOWN: Direction.UP,
    Direction.LEFT: Direction.RIGHT,
}

# Default grid dimensions (in cells).
DEFAULT_GRID_WIDTH = 20
DEFAULT_GRID_HEIGHT = 15

# 8 ray-cast directions (ordered clockwise from UP) for rich observation.
# Each entry is (delta_row, delta_col).
_RAY_DIRECTIONS: List[Tuple[int, int]] = [
    (-1,  0),   # UP
    (-1,  1),   # UP-RIGHT
    ( 0,  1),   # RIGHT
    ( 1,  1),   # DOWN-RIGHT
    ( 1,  0),   # DOWN
    ( 1, -1),   # DOWN-LEFT
    ( 0, -1),   # LEFT
    (-1, -1),   # UP-LEFT
]

# Number of features produced by get_rich_observation().
RICH_OBS_DIM: int = 32  # 8 rays × 3 features + 4 direction + 2 position + 1 length + 1 food dist

# Reward schema — easy to tune for different RL experiments.
REWARD_FOOD = 10.0
REWARD_DEATH = -10.0
REWARD_STEP = -0.01  # Small penalty to discourage aimless wandering.

# Maximum steps without eating before the episode is forcefully terminated.
# Prevents infinite loops during training.  Scales with grid area.
MAX_STEPS_WITHOUT_FOOD_FACTOR = 4  # max_steps = factor * grid_area


# ═══════════════════════════════════════════════════════════════════════════
# Game Environment (pure logic — no Pygame)
# ═══════════════════════════════════════════════════════════════════════════

@dataclass
class SnakeGameEnv:
    """Pure game-logic environment with a Gym-like interface.

    Parameters
    ----------
    grid_width : int
        Number of columns in the grid.
    grid_height : int
        Number of rows in the grid.
    seed : int | None
        Optional RNG seed for reproducibility.
    """

    grid_width: int = DEFAULT_GRID_WIDTH
    grid_height: int = DEFAULT_GRID_HEIGHT
    seed: Optional[int] = None

    # ── Internal state (initialised in reset) ──────────────────────────
    snake: deque = field(default_factory=deque, init=False, repr=False)
    direction: int = field(default=Direction.RIGHT, init=False)
    food: Tuple[int, int] = field(default=(0, 0), init=False)
    score: int = field(default=0, init=False)
    alive: bool = field(default=True, init=False)
    step_count: int = field(default=0, init=False)
    _steps_since_food: int = field(default=0, init=False)
    _rng: random.Random = field(default_factory=random.Random, init=False, repr=False)
    _max_steps_without_food: int = field(default=0, init=False)

    # ── Public API ─────────────────────────────────────────────────────

    def reset(self, seed: Optional[int] = None) -> Dict[str, Any]:
        """Reset the environment to start a new episode.

        Returns the initial state dict.
        """
        effective_seed = seed if seed is not None else self.seed
        if effective_seed is not None:
            self._rng.seed(effective_seed)
        else:
            self._rng.seed()

        self._max_steps_without_food = (
            MAX_STEPS_WITHOUT_FOOD_FACTOR * self.grid_width * self.grid_height
        )

        # Place snake in the centre, three cells long, facing right.
        mid_row = self.grid_height // 2
        mid_col = self.grid_width // 2
        self.snake = deque(
            [
                (mid_row, mid_col),          # head
                (mid_row, mid_col - 1),      # body
                (mid_row, mid_col - 2),      # tail
            ]
        )
        self.direction = Direction.RIGHT
        self.score = 0
        self.alive = True
        self.step_count = 0
        self._steps_since_food = 0

        self._place_food()
        return self.get_state()

    def step(self, action: int) -> Tuple[Dict[str, Any], float, bool]:
        """Advance the game by one tick.

        Parameters
        ----------
        action : int
            One of 0 (UP), 1 (RIGHT), 2 (DOWN), 3 (LEFT).

        Returns
        -------
        state : dict   — The new state after the action.
        reward : float — Scalar reward for this transition.
        done : bool    — Whether the episode has ended.
        """
        if not self.alive:
            return self.get_state(), 0.0, True

        # -- Validate and apply direction (ignore 180° reversals) ----------
        action = int(action) % 4
        if action != _OPPOSITE.get(self.direction, -1):
            self.direction = action

        # -- Compute new head position -------------------------------------
        dr, dc = _DIRECTION_DELTA[self.direction]
        head_r, head_c = self.snake[0]
        new_head = (head_r + dr, head_c + dc)

        # -- Collision detection -------------------------------------------
        wall_hit = (
            new_head[0] < 0
            or new_head[0] >= self.grid_height
            or new_head[1] < 0
            or new_head[1] >= self.grid_width
        )
        body_hit = new_head in self.snake  # O(n) but n is small for Snake.

        if wall_hit or body_hit:
            self.alive = False
            self.step_count += 1
            return self.get_state(), REWARD_DEATH, True

        # -- Move snake ----------------------------------------------------
        self.snake.appendleft(new_head)
        ate_food = new_head == self.food

        if ate_food:
            self.score += 1
            self._steps_since_food = 0
            self._place_food()
            reward = REWARD_FOOD
        else:
            self.snake.pop()  # Remove tail — no growth.
            self._steps_since_food += 1
            reward = REWARD_STEP

        self.step_count += 1

        # -- Timeout guard (prevent infinite episodes during training) -----
        if self._steps_since_food >= self._max_steps_without_food:
            self.alive = False
            return self.get_state(), REWARD_DEATH, True

        return self.get_state(), reward, not self.alive

    def get_state(self) -> Dict[str, Any]:
        """Return a serialisable snapshot of the current game state."""
        return {
            "snake": list(self.snake),
            "direction": self.direction,
            "food": self.food,
            "score": self.score,
            "alive": self.alive,
            "grid_width": self.grid_width,
            "grid_height": self.grid_height,
            "step_count": self.step_count,
        }

    def get_observation(self) -> List[int]:
        """Return a compact feature vector suitable for simple RL agents.

        The 11-element vector contains:
            [0]  danger straight
            [1]  danger right
            [2]  danger left
            [3]  direction up
            [4]  direction right
            [5]  direction down
            [6]  direction left
            [7]  food up
            [8]  food right
            [9]  food down
            [10] food left

        All values are 0 or 1.  If numpy is available, returns np.ndarray.
        """
        head_r, head_c = self.snake[0]

        # Direction vectors: straight, right-turn, left-turn (relative).
        dir_straight = _DIRECTION_DELTA[self.direction]
        dir_right = _DIRECTION_DELTA[(self.direction + 1) % 4]
        dir_left = _DIRECTION_DELTA[(self.direction - 1) % 4]

        def _is_danger(dr: int, dc: int) -> int:
            nr, nc = head_r + dr, head_c + dc
            if nr < 0 or nr >= self.grid_height or nc < 0 or nc >= self.grid_width:
                return 1
            if (nr, nc) in self.snake:
                return 1
            return 0

        obs = [
            # Danger
            _is_danger(*dir_straight),
            _is_danger(*dir_right),
            _is_danger(*dir_left),
            # Current direction (one-hot)
            int(self.direction == Direction.UP),
            int(self.direction == Direction.RIGHT),
            int(self.direction == Direction.DOWN),
            int(self.direction == Direction.LEFT),
            # Food relative position
            int(self.food[0] < head_r),   # food is up
            int(self.food[1] > head_c),   # food is right
            int(self.food[0] > head_r),   # food is down
            int(self.food[1] < head_c),   # food is left
        ]

        if HAS_NUMPY:
            return np.array(obs, dtype=np.float32)
        return obs

    def get_rich_observation(self) -> Any:
        """Return a 32-element continuous feature vector via ray casting.

        This observation gives the agent spatial awareness at arbitrary
        distances in 8 directions (the 4 cardinals + 4 diagonals),
        plus supplementary state features.  All values are normalised
        to approximately [0, 1] so no further scaling is needed.

        Feature layout (32 total)
        -------------------------
        For each of the 8 ray directions (UP, UP-RIGHT, …, UP-LEFT):
            [i*3 + 0]   Normalised distance to wall (0 = adjacent, →1 = far).
            [i*3 + 1]   Normalised distance to nearest body segment along
                        this ray (1.0 if no body in this direction).
            [i*3 + 2]   1.0 if food lies somewhere along this ray, else 0.0.

        Supplementary (indices 24-31):
            [24-27]  Current direction one-hot  (UP / RIGHT / DOWN / LEFT).
            [28]     head_row / (grid_height − 1)   — normalised Y position.
            [29]     head_col / (grid_width  − 1)   — normalised X position.
            [30]     snake_length / grid_area        — body fill ratio.
            [31]     Manhattan distance to food / (grid_w + grid_h).

        Returns
        -------
        np.ndarray (float32) of shape ``[32]``  if NumPy is available,
        otherwise ``list[float]``.
        """
        head_r, head_c = self.snake[0]
        max_dim: int = max(self.grid_width, self.grid_height)
        body_set: set = set(self.snake)

        ray_features: List[float] = []

        for dr, dc in _RAY_DIRECTIONS:
            r, c = head_r, head_c
            steps: int = 0
            body_dist_steps: int = 0
            body_found: bool = False
            food_found: bool = False

            while True:
                r += dr
                c += dc
                steps += 1

                # Hit a wall → record wall distance and stop.
                if r < 0 or r >= self.grid_height or c < 0 or c >= self.grid_width:
                    break

                # First body segment along this ray.
                if not body_found and (r, c) in body_set:
                    body_dist_steps = steps
                    body_found = True

                # Food along this ray.
                if (r, c) == self.food:
                    food_found = True

            ray_features.extend(
                [
                    steps / max_dim,                                    # wall distance
                    body_dist_steps / max_dim if body_found else 1.0,   # body distance
                    float(food_found),                                  # food flag
                ]
            )

        # Supplementary features.
        grid_area: int = self.grid_width * self.grid_height
        manhattan: int = abs(self.food[0] - head_r) + abs(self.food[1] - head_c)

        supplementary: List[float] = [
            float(self.direction == Direction.UP),
            float(self.direction == Direction.RIGHT),
            float(self.direction == Direction.DOWN),
            float(self.direction == Direction.LEFT),
            head_r / max(self.grid_height - 1, 1),
            head_c / max(self.grid_width - 1, 1),
            len(self.snake) / grid_area,
            manhattan / (self.grid_width + self.grid_height),
        ]

        obs: List[float] = ray_features + supplementary  # len = 24 + 8 = 32

        if HAS_NUMPY:
            return np.array(obs, dtype=np.float32)
        return obs

    # ── Private helpers ────────────────────────────────────────────────

    def _place_food(self) -> None:
        """Place food on a random empty cell."""
        occupied = set(self.snake)
        empty_cells = [
            (r, c)
            for r in range(self.grid_height)
            for c in range(self.grid_width)
            if (r, c) not in occupied
        ]
        if not empty_cells:
            # Board is completely full — player wins.
            self.alive = False
            return
        self.food = self._rng.choice(empty_cells)


# ═══════════════════════════════════════════════════════════════════════════
# Renderer (Pygame — only imported when needed)
# ═══════════════════════════════════════════════════════════════════════════

class SnakeRenderer:
    """Renders the Snake game state using Pygame.

    Designed with a Google-Snake-inspired palette: soft green board, rounded
    snake segments with a subtle colour gradient, and an apple-red food dot.

    Parameters
    ----------
    cell_size : int
        Pixel size of each grid cell.
    margin : int
        Pixel margin around the grid for the scoreboard.
    """

    # ── Colour palette ─────────────────────────────────────────────────
    COLOR_BG             = (40,  44,  52)      # Dark charcoal background.
    COLOR_GRID_LIGHT     = (170, 215, 81)      # Google Snake light-green tile.
    COLOR_GRID_DARK      = (162, 209, 73)      # Google Snake dark-green tile.
    COLOR_SNAKE_HEAD     = (67,  100, 206)     # Distinct blue for the head.
    COLOR_SNAKE_BODY     = (78,  124, 246)     # Lighter blue body.
    COLOR_SNAKE_TAIL     = (130, 165, 255)     # Faded blue tail end.
    COLOR_SNAKE_EYE      = (255, 255, 255)     # White eye.
    COLOR_SNAKE_PUPIL    = (40,  44,  52)      # Dark pupil.
    COLOR_FOOD_MAIN      = (231, 71,  60)      # Apple red.
    COLOR_FOOD_HIGHLIGHT = (241, 130, 120)     # Lighter red highlight.
    COLOR_TEXT            = (220, 223, 228)     # Off-white text.
    COLOR_SCORE_BG       = (50,  54,  62)      # Score bar background.
    COLOR_GAME_OVER_OVERLAY = (0, 0, 0, 160)   # Semi-transparent overlay.

    def __init__(self, cell_size: int = 32, margin_top: int = 56) -> None:
        import pygame
        
        pygame.init()
        self._pg = pygame
        self.cell_size = cell_size
        self.margin_top = margin_top

        # These are set on first call to `render()` so we know grid dims.
        self._screen: Optional[Any] = None
        self._clock: Optional[Any] = None
        self._font: Optional[Any] = None
        self._font_large: Optional[Any] = None
        self._initialised = False

    # ── Public API ─────────────────────────────────────────────────────

    def render(self, state: Dict[str, Any], fps: int = 12) -> None:
        """Draw one frame of the game from *state* and flip the display."""
        pg = self._pg

        if not self._initialised:
            self._init_display(state["grid_width"], state["grid_height"])

        # Pump events so the OS doesn't consider the window unresponsive.
        pg.event.pump()

        self._draw_background()
        self._draw_grid(state["grid_width"], state["grid_height"])
        self._draw_food(state["food"])
        self._draw_snake(state["snake"], state["direction"])
        self._draw_scoreboard(state["score"], state["step_count"])

        if not state["alive"]:
            self._draw_game_over(state["score"])

        pg.display.flip()
        self._clock.tick(fps)

    def close(self) -> None:
        """Shut down the Pygame display."""
        if self._initialised:
            self._pg.quit()
            self._initialised = False

    # ── Initialisation ─────────────────────────────────────────────────

    def _init_display(self, grid_w: int, grid_h: int) -> None:
        pg = self._pg
        pg.init()

        width = grid_w * self.cell_size
        height = grid_h * self.cell_size + self.margin_top

        self._screen = pg.display.set_mode((width, height))
        pg.display.set_caption("Snake — RL Environment")
        self._clock = pg.time.Clock()
        self._font = pg.font.SysFont("Segoe UI", 22, bold=True)
        self._font_large = pg.font.SysFont("Segoe UI", 48, bold=True)
        self._initialised = True

    # ── Drawing helpers ────────────────────────────────────────────────

    def _cell_rect(self, row: int, col: int) -> Any:
        """Return a Pygame Rect for the given grid cell."""
        x = col * self.cell_size
        y = row * self.cell_size + self.margin_top
        return self._pg.Rect(x, y, self.cell_size, self.cell_size)

    def _draw_background(self) -> None:
        self._screen.fill(self.COLOR_BG)

    def _draw_grid(self, grid_w: int, grid_h: int) -> None:
        """Draw a checkerboard grass pattern (Google Snake style)."""
        for r in range(grid_h):
            for c in range(grid_w):
                colour = self.COLOR_GRID_LIGHT if (r + c) % 2 == 0 else self.COLOR_GRID_DARK
                rect = self._cell_rect(r, c)
                self._pg.draw.rect(self._screen, colour, rect)

    def _draw_food(self, food: Tuple[int, int]) -> None:
        """Draw a stylised food item (circle with highlight)."""
        rect = self._cell_rect(*food)
        centre = rect.center
        radius = self.cell_size // 2 - 2

        # Main circle.
        self._pg.draw.circle(self._screen, self.COLOR_FOOD_MAIN, centre, radius)
        # Small highlight circle for a 3-D look.
        highlight_offset = radius // 3
        highlight_pos = (centre[0] - highlight_offset, centre[1] - highlight_offset)
        self._pg.draw.circle(
            self._screen, self.COLOR_FOOD_HIGHLIGHT, highlight_pos, radius // 3
        )

    def _draw_snake(self, snake: Sequence[Tuple[int, int]], direction: int) -> None:
        """Draw the snake with a gradient and rounded segments."""
        n = len(snake)
        for i, (r, c) in enumerate(snake):
            # Gradient from head colour to tail colour.
            t = i / max(n - 1, 1)
            colour = self._lerp_colour(self.COLOR_SNAKE_HEAD, self.COLOR_SNAKE_TAIL, t)
            rect = self._cell_rect(r, c)
            corner_radius = self.cell_size // 4
            self._pg.draw.rect(self._screen, colour, rect, border_radius=corner_radius)

            # Draw a slightly smaller inner rect for a segmented look.
            inner = rect.inflate(-4, -4)
            inner_colour = self._lerp_colour(
                self.COLOR_SNAKE_BODY, self.COLOR_SNAKE_TAIL, t
            )
            self._pg.draw.rect(
                self._screen, inner_colour, inner, border_radius=corner_radius
            )

        # Draw eyes on the head.
        if snake:
            self._draw_eyes(snake[0], direction)

    def _draw_eyes(self, head: Tuple[int, int], direction: int) -> None:
        """Draw two eyes on the head looking in the current direction."""
        rect = self._cell_rect(*head)
        cx, cy = rect.center
        cs = self.cell_size
        eye_r = max(cs // 8, 2)
        pupil_r = max(cs // 14, 1)

        # Offsets perpendicular to movement direction for the two eyes.
        perp = {
            Direction.UP: [(-1, 0), (1, 0)],
            Direction.DOWN: [(-1, 0), (1, 0)],
            Direction.LEFT: [(0, -1), (0, 1)],
            Direction.RIGHT: [(0, -1), (0, 1)],
        }
        fwd = {
            Direction.UP: (0, -1),
            Direction.DOWN: (0, 1),
            Direction.LEFT: (-1, 0),
            Direction.RIGHT: (1, 0),
        }

        dx_fwd, dy_fwd = fwd[direction]
        spread = cs // 5

        for px, py in perp[direction]:
            ex = cx + px * spread + dx_fwd * (cs // 5)
            ey = cy + py * spread + dy_fwd * (cs // 5)
            self._pg.draw.circle(self._screen, self.COLOR_SNAKE_EYE, (ex, ey), eye_r)
            # Pupil shifted slightly in the movement direction.
            self._pg.draw.circle(
                self._screen,
                self.COLOR_SNAKE_PUPIL,
                (ex + dx_fwd * 2, ey + dy_fwd * 2),
                pupil_r,
            )

    def _draw_scoreboard(self, score: int, steps: int) -> None:
        """Draw a top bar with the current score and step count."""
        pg = self._pg

        bar_rect = pg.Rect(0, 0, self._screen.get_width(), self.margin_top)
        pg.draw.rect(self._screen, self.COLOR_SCORE_BG, bar_rect)

        score_surf = self._font.render(f"Score: {score}", True, self.COLOR_TEXT)
        step_surf = self._font.render(f"Steps: {steps}", True, self.COLOR_TEXT)

        self._screen.blit(score_surf, (16, self.margin_top // 2 - score_surf.get_height() // 2))
        self._screen.blit(
            step_surf,
            (
                self._screen.get_width() - step_surf.get_width() - 16,
                self.margin_top // 2 - step_surf.get_height() // 2,
            ),
        )

    def _draw_game_over(self, score: int) -> None:
        """Draw a translucent overlay with GAME OVER text."""
        pg = self._pg
        overlay = pg.Surface(self._screen.get_size(), pg.SRCALPHA)
        overlay.fill(self.COLOR_GAME_OVER_OVERLAY)
        self._screen.blit(overlay, (0, 0))

        go_surf = self._font_large.render("GAME OVER", True, self.COLOR_FOOD_MAIN)
        score_surf = self._font.render(
            f"Final Score: {score}  —  Press R to restart", True, self.COLOR_TEXT
        )

        sw, sh = self._screen.get_size()
        self._screen.blit(
            go_surf, (sw // 2 - go_surf.get_width() // 2, sh // 2 - 50)
        )
        self._screen.blit(
            score_surf, (sw // 2 - score_surf.get_width() // 2, sh // 2 + 20)
        )

    # ── Utilities ──────────────────────────────────────────────────────

    @staticmethod
    def _lerp_colour(
        c1: Tuple[int, int, int], c2: Tuple[int, int, int], t: float
    ) -> Tuple[int, int, int]:
        """Linearly interpolate between two RGB colours."""
        return (
            int(c1[0] + (c2[0] - c1[0]) * t),
            int(c1[1] + (c2[1] - c1[1]) * t),
            int(c1[2] + (c2[2] - c1[2]) * t),
        )


# ═══════════════════════════════════════════════════════════════════════════
# Human-play controller
# ═══════════════════════════════════════════════════════════════════════════

def play_human() -> None:
    """Launch an interactive Snake game controlled by the keyboard.

    Controls
    --------
        Arrow keys / WASD — Change direction.
        R                — Restart after game over.
        Escape / Q       — Quit.
    """
    import pygame

    env = SnakeGameEnv()
    renderer = SnakeRenderer(cell_size=32)
    state = env.reset()

    FPS = 12
    running = True

    while running:
        action = env.direction  # Default: continue in current direction.

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
                break

            if event.type == pygame.KEYDOWN:
                if event.key in (pygame.K_ESCAPE, pygame.K_q):
                    running = False
                    break

                # Restart.
                if event.key == pygame.K_r and not env.alive:
                    state = env.reset()
                    continue

                # Directional input.
                key_map = {
                    pygame.K_UP: Direction.UP,
                    pygame.K_w: Direction.UP,
                    pygame.K_RIGHT: Direction.RIGHT,
                    pygame.K_d: Direction.RIGHT,
                    pygame.K_DOWN: Direction.DOWN,
                    pygame.K_s: Direction.DOWN,
                    pygame.K_LEFT: Direction.LEFT,
                    pygame.K_a: Direction.LEFT,
                }
                if event.key in key_map:
                    action = key_map[event.key]

        if not running:
            break

        if env.alive:
            state, reward, done = env.step(action)

        renderer.render(state, fps=FPS)

    renderer.close()


# ═══════════════════════════════════════════════════════════════════════════
# Example: Random RL Agent (demonstrates the RL interface)
# ═══════════════════════════════════════════════════════════════════════════

def demo_random_agent(episodes: int = 3, render: bool = True) -> None:
    """Run a random agent for *episodes* episodes to demonstrate the RL API.

    Set ``render=False`` for headless execution (useful inside training loops).
    """
    env = SnakeGameEnv()
    renderer = SnakeRenderer(cell_size=32) if render else None

    for ep in range(1, episodes + 1):
        state = env.reset()
        total_reward = 0.0
        done = False

        while not done:
            # ── Agent logic (replace this with your model) ────────
            obs = env.get_observation()  # 11-element feature vector.
            action = random.randint(0, 3)
            # ──────────────────────────────────────────────────────

            state, reward, done = env.step(action)
            total_reward += reward

            if renderer is not None:
                renderer.render(state, fps=30)

        print(
            f"Episode {ep:>3d} | "
            f"Score: {state['score']:>4d} | "
            f"Steps: {state['step_count']:>5d} | "
            f"Total Reward: {total_reward:>8.2f}"
        )

        # Brief pause between episodes so the game-over screen is visible.
        if renderer is not None:
            time.sleep(1.0)

    if renderer is not None:
        renderer.close()


# ═══════════════════════════════════════════════════════════════════════════
# Entry point
# ═══════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--demo":
        demo_random_agent(episodes=5, render=True)
    elif len(sys.argv) > 1 and sys.argv[1] in ("--help", "-h"):
        print(
            "Usage:\n"
            "  python snake.py          Human play (arrow keys / WASD)\n"
            "  python snake.py --demo   Watch a random agent\n"
            "  python dqn.py train      Train a DQN agent\n"
            "  python dqn.py watch CP   Watch a trained agent (CP = checkpoint)\n"
        )
    else:
        play_human()
