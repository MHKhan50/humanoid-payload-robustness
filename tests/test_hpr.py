import json
import math
import pathlib

import numpy as np
import pytest

from hpr.conditions import TRAIN, eval_grid, split
from hpr.metrics import evaluate, rollout
from hpr.payload import Payload, PayloadRange, make


@pytest.mark.parametrize("env_id", ["Walker2d-v5", "Humanoid-v5"])
def test_payload_adds_mass_and_restores(env_id):
    env = make(env_id, Payload(0.10, 0.0))
    m0 = env.total_mass0
    env.reset(seed=0)
    assert math.isclose(env.total_mass, 1.10 * m0, rel_tol=1e-9)
    env.payload_source = Payload()
    env.reset(seed=0)
    assert math.isclose(env.total_mass, m0, rel_tol=1e-9)


def test_lateral_offset_moves_torso_com_by_mass_share():
    env = make("Humanoid-v5", Payload(0.2, 0.2))
    env.reset(seed=0)
    model = env.unwrapped.model
    t = model.body("torso").id
    added = 0.2 * env.total_mass0
    expected = added * 0.2 / model.body_mass[t]
    assert math.isclose(model.body_ipos[t][1], expected, rel_tol=1e-6)


def test_randomised_payloads_stay_in_range():
    env = make("Walker2d-v5", TRAIN["randomised"], seed=3)
    seen = []
    for i in range(30):
        _, info = env.reset(seed=i)
        seen.append(info["payload"])
    assert all(TRAIN["randomised"].contains(p) for p in seen)
    assert len({round(p.mass_frac, 6) for p in seen}) > 20


def test_grid_and_split():
    g = eval_grid()
    assert len(g) == 16 and Payload() in g
    assert split(Payload(0.10, 0.10)) == "in range"
    assert split(Payload(0.30, 0.0)) == "held out"
    assert split(Payload(0.05, 0.20)) == "held out"


def test_rollout_metrics_are_finite_and_falls_detected():
    env = make("Walker2d-v5", Payload())
    r = rollout(env, lambda o: np.zeros(env.action_space.shape), seed=0, max_steps=300)
    assert r["fell"] and r["steps"] < 300  # a passive walker collapses
    assert r["energy_j"] >= 0 and math.isnan(r["cost_of_transport"])


def test_payload_rollouts_run_with_random_actions():
    rng = np.random.default_rng(0)
    acts = rng.uniform(-1, 1, size=(200, 6))
    out = []
    for p in (Payload(0.0), Payload(0.3)):
        env = make("Walker2d-v5", p)
        it = iter(acts)
        out.append(rollout(env, lambda o: next(it), seed=1, max_steps=200))
    assert out[0]["steps"] > 0 and out[1]["steps"] > 0


def test_evaluate_shapes():
    rows = evaluate("Walker2d-v5", lambda o: np.zeros(6), [Payload(), Payload(0.2, 0.1)], episodes=2, max_steps=50)
    assert len(rows) == 4 and {r["mass_frac"] for r in rows} == {0.0, 0.2}


def test_notebooks_embed_current_source():
    root = pathlib.Path(__file__).resolve().parent.parent
    for nb in (root / "notebooks").glob("*/*.ipynb"):
        src = "".join(json.loads(nb.read_text())["cells"][1]["source"])
        for f in (root / "src" / "hpr").glob("*.py"):
            assert json.dumps(f.read_text()) in src, f"{nb.name} is stale for {f.name}; run tools/make_notebooks.py"


def test_walker_offset_is_fore_aft():
    env = make("Walker2d-v5", Payload(0.2, 0.1))
    env.reset(seed=0)
    t = env.unwrapped.model.body("torso").id
    assert env.axis == 0 and env.unwrapped.model.body_ipos[t][0] > 0


def test_ant_payload():
    env = make("Ant-v5", Payload(0.1, 0.1))
    env.reset(seed=0)
    assert env.axis == 1 and math.isclose(env.total_mass, 1.1 * env.total_mass0, rel_tol=1e-9)


@pytest.mark.parametrize("env_id", ["Humanoid-v5", "Walker2d-v5", "Ant-v5"])
def test_offset_moves_the_simulated_centre_of_mass(env_id):
    """Regression: the offset must change the centre of mass MuJoCo simulates, not only the model field."""
    import mujoco

    pos = []
    for off in (0.0, 0.2):
        env = make(env_id, Payload(0.2, off))
        env.reset(seed=0)
        model, data = env.unwrapped.model, env.unwrapped.data
        mujoco.mj_forward(model, data)
        pos.append(data.xipos[model.body("torso").id].copy())
    assert np.linalg.norm(pos[1] - pos[0]) > 0.02


def test_walked_needs_no_fall_and_distance():
    pd = pytest.importorskip("pandas")
    from hpr.report import WALKED_M, per_seed
    d = pd.DataFrame({"condition": ["wide"] * 4, "seed": [0] * 4, "mass_frac": [0.2] * 4, "lateral_offset": [0.0] * 4,
                      "fell": [False, False, True, False], "distance_m": [5.0, 0.3, 6.0, WALKED_M],
                      "cost_of_transport": [3.0, np.nan, 2.0, 4.0]})
    r = per_seed(d).iloc[0]
    assert r.fall == 0.25
    assert r.walked == 0.5  # standing still (0.3 m) is not walking, and a fall never counts
