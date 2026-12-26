"""Torso payloads for Gymnasium MuJoCo locomotion environments.

A payload adds mass to the torso and moves the torso's centre of mass off its usual place (asymmetric load, e.g. a box
carried on one side). Mass is given as a fraction of the robot's nominal total mass, the offset in metres. For the 3D
Humanoid the offset is lateral (y axis of the torso frame). Walker2d moves only in the sagittal plane, so a lateral
shift would have no effect; there the offset is fore-aft (x axis), like a backpack.
"""
from __future__ import annotations

from dataclasses import dataclass

import gymnasium as gym
import numpy as np

TORSO = {"Humanoid-v5": "torso", "Walker2d-v5": "torso", "Ant-v5": "torso"}
OFFSET_AXIS = {"Humanoid-v5": 1, "Walker2d-v5": 0, "Ant-v5": 1}


@dataclass(frozen=True)
class Payload:
    mass_frac: float = 0.0
    lateral_offset: float = 0.0

    @property
    def asymmetric(self) -> bool:
        return abs(self.lateral_offset) > 0


@dataclass(frozen=True)
class PayloadRange:
    """Uniform sampling range used for domain randomisation during training."""
    mass_frac: tuple[float, float] = (0.0, 0.0)
    lateral_offset: tuple[float, float] = (0.0, 0.0)

    def sample(self, rng: np.random.Generator) -> Payload:
        return Payload(float(rng.uniform(*self.mass_frac)), float(rng.uniform(*self.lateral_offset)))

    def contains(self, p: Payload, tol: float = 1e-9) -> bool:
        return (self.mass_frac[0] - tol <= p.mass_frac <= self.mass_frac[1] + tol and
                self.lateral_offset[0] - tol <= p.lateral_offset <= self.lateral_offset[1] + tol)


class PayloadEnv(gym.Wrapper):
    """Applies a fixed payload, or samples one from a range at every reset."""

    def __init__(self, env: gym.Env, payload: Payload | PayloadRange, seed: int | None = None):
        super().__init__(env)
        model = env.unwrapped.model
        env_id = env.spec.id if env.spec else ""
        self._torso = model.body(TORSO.get(env_id, "torso")).id
        self.axis = OFFSET_AXIS.get(env_id, 1)
        self._mass0 = float(model.body_mass[self._torso])
        self._ipos0 = model.body_ipos[self._torso].copy()
        self.total_mass0 = float(model.body_mass.sum())
        self.payload_source = payload
        self.current = Payload()
        self._rng = np.random.default_rng(seed)

    def _apply(self, p: Payload) -> None:
        model = self.env.unwrapped.model
        added = p.mass_frac * self.total_mass0
        m = self._mass0 + added
        ipos = self._ipos0.copy()
        # the payload sits at the offset; the torso's combined centre of mass moves by the mass-weighted share
        ipos[self.axis] = (self._mass0 * self._ipos0[self.axis] + added * p.lateral_offset) / m
        model.body_mass[self._torso] = m
        model.body_ipos[self._torso] = ipos
        # MuJoCo skips body_ipos for bodies compiled with the inertial frame equal to the body frame
        # ("sameframe", e.g. the Walker2d and Ant torsos); clear the flag so the shifted centre of mass is used.
        model.body_sameframe[self._torso] = 0
        self.current = p

    def reset(self, **kwargs):
        src = self.payload_source
        self._apply(src.sample(self._rng) if isinstance(src, PayloadRange) else src)
        obs, info = self.env.reset(**kwargs)
        info["payload"] = self.current
        return obs, info

    @property
    def total_mass(self) -> float:
        return float(self.env.unwrapped.model.body_mass.sum())


def make(env_id: str, payload: Payload | PayloadRange = Payload(), seed: int | None = None, **kw) -> PayloadEnv:
    return PayloadEnv(gym.make(env_id, **kw), payload, seed)
