"""Roll out a policy under a payload and measure falls, distance and energy."""
from __future__ import annotations

from typing import Callable

import numpy as np

from .payload import Payload, PayloadEnv, make

G = 9.81


def rollout(env: PayloadEnv, policy: Callable[[np.ndarray], np.ndarray], seed: int, max_steps: int = 1000) -> dict:
    obs, info = env.reset(seed=seed)
    data, model = env.unwrapped.data, env.unwrapped.model
    dt = env.unwrapped.dt
    x0 = float(data.qpos[0])
    energy = ret = 0.0
    fell = False
    steps = 0
    for steps in range(1, max_steps + 1):
        obs, r, terminated, truncated, _ = env.step(policy(obs))
        ret += float(r)
        # positive mechanical work of the actuators over this control step
        power = np.abs(data.actuator_force * data.actuator_velocity).sum()
        energy += float(power) * dt
        if terminated:
            fell = True
            break
        if truncated:
            break
    dist = float(data.qpos[0]) - x0
    mass = float(model.body_mass.sum())
    cot = energy / (mass * G * dist) if dist > 0.5 else float("nan")
    p: Payload = info["payload"]
    return {"mass_frac": p.mass_frac, "lateral_offset": p.lateral_offset, "fell": fell, "steps": steps,
            "distance_m": dist, "energy_j": energy, "cost_of_transport": cot, "return": ret}


def evaluate(env_id: str, policy, payloads, episodes: int = 10, seed: int = 10_000, max_steps: int = 1000) -> list[dict]:
    rows = []
    for p in payloads:
        env = make(env_id, p)
        for e in range(episodes):
            rows.append(rollout(env, policy, seed + e, max_steps))
        env.close()
    return rows
