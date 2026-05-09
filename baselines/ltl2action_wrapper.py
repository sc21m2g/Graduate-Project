"""Add a stable LTL formula embedding to Dict observations."""

from __future__ import annotations

import hashlib
from typing import Dict, List, Optional

try:
    import gymnasium as gym
except ImportError:
    import gym

import numpy as np

def _stable_embed(formula: str, dim: int, scale: float = 0.25) -> np.ndarray:
    """Create a deterministic pseudo-random embedding for one formula."""
    h = hashlib.blake2b(formula.encode("utf-8"), digest_size=8).digest()
    seed = int.from_bytes(h, "little") % (2**31)
    rng = np.random.RandomState(seed)
    return (rng.randn(dim).astype(np.float32) * scale)

class LTL2ActionFormulaWrapper(gym.Wrapper):
    """Append the active LTL formula embedding to observation["obs"]."""

    def __init__(self, env: gym.Env, ltl_pool: List[str], embed_dim: int = 24, seed: Optional[int] = None):
        super().__init__(env)
        if not isinstance(env.observation_space, gym.spaces.Dict):
            raise TypeError("LTL2ActionFormulaWrapper expects Dict observation_space")
        if "obs" not in env.observation_space.spaces:
            raise KeyError("Expected observation_space['obs']")
        self.ltl_pool = list(ltl_pool)
        if not self.ltl_pool:
            raise ValueError("ltl_pool must be non-empty")
        self.embed_dim = int(embed_dim)
        self._rng = np.random.RandomState(seed)
        self._cache = {f: _stable_embed(f, self.embed_dim) for f in self.ltl_pool}
        self._current_formula: str = self.ltl_pool[0]

        orig_obs = env.observation_space["obs"]
        new_low = np.full(orig_obs.shape[0] + self.embed_dim, -np.inf, dtype=np.float32)
        new_high = np.full(orig_obs.shape[0] + self.embed_dim, np.inf, dtype=np.float32)
        spaces: Dict = dict(env.observation_space.spaces)
        spaces["obs"] = gym.spaces.Box(low=new_low, high=new_high, dtype=np.float32)
        self.observation_space = gym.spaces.Dict(spaces)

    def _augment(self, obs: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        """Return a shallow observation copy with the formula vector appended."""
        out = dict(obs)
        emb = self._cache[self._current_formula]
        out["obs"] = np.concatenate([obs["obs"], emb], axis=-1).astype(np.float32)
        return out

    def reset(self, **kwargs):
        self._current_formula = self.ltl_pool[self._rng.randint(0, len(self.ltl_pool))]
        obs, info = self.env.reset(**kwargs)
        if not isinstance(info, dict):
            info = {}
        info = {**info, "ltl_formula": self._current_formula}
        return self._augment(obs), info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        if not isinstance(info, dict):
            info = {}
        info = {**info, "ltl_formula": self._current_formula}
        return self._augment(obs), reward, terminated, truncated, info
