"""Train SAC policies with or without payload randomisation (stable-baselines3; run on Kaggle)."""
from __future__ import annotations

import json
import pathlib
import time

from .conditions import TRAIN
from .payload import make


def train(env_id: str, condition: str, seed: int, steps: int, out: pathlib.Path, time_budget_s: float | None = None,
          device: str = "auto") -> dict:
    from stable_baselines3 import SAC
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.monitor import Monitor

    class Budget(BaseCallback):
        def __init__(self):
            super().__init__()
            self.t0 = time.time()

        def _on_step(self) -> bool:
            return time_budget_s is None or time.time() - self.t0 < time_budget_s

    env = Monitor(make(env_id, TRAIN[condition], seed=seed))
    model = SAC("MlpPolicy", env, seed=seed, device=device, verbose=0)
    t0 = time.time()
    model.learn(total_timesteps=steps, callback=Budget(), progress_bar=False)
    out.mkdir(parents=True, exist_ok=True)
    name = f"{env_id}_{condition}_s{seed}"
    model.save(out / name)
    rets = [float(r) for r in env.get_episode_rewards()]
    log = {"env": env_id, "condition": condition, "seed": seed, "steps_requested": steps,
           "steps_done": int(model.num_timesteps), "minutes": round((time.time() - t0) / 60, 1),
           "last_20_episode_returns_mean": sum(rets[-20:]) / max(1, len(rets[-20:]))}
    (out / f"{name}.json").write_text(json.dumps(log, indent=2))
    return log


def load_policy(path: str):
    from stable_baselines3 import SAC
    model = SAC.load(path, device="cpu")
    return lambda obs: model.predict(obs, deterministic=True)[0]
