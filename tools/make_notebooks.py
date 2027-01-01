"""Build the Kaggle notebooks. Each one embeds the current src/hpr package, so it runs without cloning this repo.

Run after any change to src/hpr: python tools/make_notebooks.py
"""
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent
USER = "muzammalhussain11"

NR = "nominal,randomised"
KERNELS = {
    "hpr-walker2d-cpu": dict(env="Walker2d-v5", steps=300_000, seeds="0,1,2", hours=11.0, gpu=False, cond=NR),
    "hpr-humanoid-gpu-seed0": dict(env="Humanoid-v5", steps=1_000_000, seeds="0", hours=9.0, gpu=True, cond=NR),
    "hpr-humanoid-gpu-seed1": dict(env="Humanoid-v5", steps=1_000_000, seeds="1", hours=9.0, gpu=True, cond=NR),
    "hpr-humanoid-cpu-seed2": dict(env="Humanoid-v5", steps=1_000_000, seeds="2", hours=11.0, gpu=False, cond=NR),
    "hpr-humanoid-cpu-seed3": dict(env="Humanoid-v5", steps=1_000_000, seeds="3", hours=11.0, gpu=False, cond=NR),
    "hpr-humanoid-cpu-seed4": dict(env="Humanoid-v5", steps=1_000_000, seeds="4", hours=11.0, gpu=False, cond=NR),
    "hpr-ant-cpu": dict(env="Ant-v5", steps=300_000, seeds="0,1,2", hours=11.0, gpu=False, cond=NR),
    # v0.3: the wide training range on the Humanoid, five seeds
    "hpr-humanoid-wide-gpu-seed0": dict(env="Humanoid-v5", steps=1_000_000, seeds="0", hours=9.0, gpu=True, cond="wide"),
    "hpr-humanoid-wide-gpu-seed1": dict(env="Humanoid-v5", steps=1_000_000, seeds="1", hours=9.0, gpu=True, cond="wide"),
    "hpr-humanoid-wide-cpu-seed2": dict(env="Humanoid-v5", steps=1_000_000, seeds="2", hours=11.0, gpu=False, cond="wide"),
    "hpr-humanoid-wide-cpu-seed3": dict(env="Humanoid-v5", steps=1_000_000, seeds="3", hours=11.0, gpu=False, cond="wide"),
    "hpr-humanoid-wide-cpu-seed4": dict(env="Humanoid-v5", steps=1_000_000, seeds="4", hours=11.0, gpu=False, cond="wide"),
    # v0.4: equal training budget. Seeds 2-4 of nominal and randomised stopped at 640k-774k steps (two conditions shared
    # one CPU budget); one condition per run reaches the full 1M steps, as the wide runs did.
    "hpr-humanoid-rand1m-gpu-seed2": dict(env="Humanoid-v5", steps=1_000_000, seeds="2", hours=9.0, gpu=True, cond="randomised"),
    "hpr-humanoid-rand1m-gpu-seed3": dict(env="Humanoid-v5", steps=1_000_000, seeds="3", hours=9.0, gpu=True, cond="randomised"),
    "hpr-humanoid-rand1m-cpu-seed4": dict(env="Humanoid-v5", steps=1_000_000, seeds="4", hours=11.0, gpu=False, cond="randomised"),
    "hpr-humanoid-nom1m-cpu-seed2": dict(env="Humanoid-v5", steps=1_000_000, seeds="2", hours=11.0, gpu=False, cond="nominal"),
    "hpr-humanoid-nom1m-cpu-seed3": dict(env="Humanoid-v5", steps=1_000_000, seeds="3", hours=11.0, gpu=False, cond="nominal"),
    "hpr-humanoid-nom1m-cpu-seed4": dict(env="Humanoid-v5", steps=1_000_000, seeds="4", hours=11.0, gpu=False, cond="nominal"),
    # Seeds 5 and 6 for all three conditions, every run to the full 1M steps
    "hpr-humanoid-nom1m-gpu-seed5": dict(env="Humanoid-v5", steps=1_000_000, seeds="5", hours=9.0, gpu=True, cond="nominal"),
    "hpr-humanoid-rand1m-gpu-seed5": dict(env="Humanoid-v5", steps=1_000_000, seeds="5", hours=9.0, gpu=True, cond="randomised"),
    "hpr-humanoid-wide-cpu-seed5": dict(env="Humanoid-v5", steps=1_000_000, seeds="5", hours=11.0, gpu=False, cond="wide"),
    "hpr-humanoid-nom1m-cpu-seed6": dict(env="Humanoid-v5", steps=1_000_000, seeds="6", hours=11.0, gpu=False, cond="nominal"),
    "hpr-humanoid-rand1m-cpu-seed6": dict(env="Humanoid-v5", steps=1_000_000, seeds="6", hours=11.0, gpu=False, cond="randomised"),
    "hpr-humanoid-wide-cpu-seed6": dict(env="Humanoid-v5", steps=1_000_000, seeds="6", hours=11.0, gpu=False, cond="wide"),
    # Walker2d and Ant seeds 3 and 4, for five seeds each
    "hpr-walker2d-cpu-seed3": dict(env="Walker2d-v5", steps=300_000, seeds="3", hours=11.0, gpu=False, cond=NR),
    "hpr-walker2d-cpu-seed4": dict(env="Walker2d-v5", steps=300_000, seeds="4", hours=11.0, gpu=False, cond=NR),
    "hpr-ant-cpu-seed3": dict(env="Ant-v5", steps=300_000, seeds="3", hours=11.0, gpu=False, cond=NR),
    "hpr-ant-cpu-seed4": dict(env="Ant-v5", steps=300_000, seeds="4", hours=11.0, gpu=False, cond=NR),
    # Walker2d and Ant seeds 5 and 6 (seven seeds each, as for the Humanoid), and one Walker2d nominal policy
    # trained to 1M steps to test whether the unloaded nominal falls come from short training
    "hpr-walker2d-cpu-seed5": dict(env="Walker2d-v5", steps=300_000, seeds="5", hours=11.0, gpu=False, cond=NR),
    "hpr-walker2d-cpu-seed6": dict(env="Walker2d-v5", steps=300_000, seeds="6", hours=11.0, gpu=False, cond=NR),
    "hpr-ant-cpu-seed5": dict(env="Ant-v5", steps=300_000, seeds="5", hours=11.0, gpu=False, cond=NR),
    "hpr-ant-cpu-seed6": dict(env="Ant-v5", steps=300_000, seeds="6", hours=11.0, gpu=False, cond=NR),
    "hpr-walker2d-nom1m-cpu-seed0": dict(env="Walker2d-v5", steps=1_000_000, seeds="0", hours=11.0, gpu=False, cond="nominal"),
    # Seeds 7 and 8 on CPU (about 8 to 9 hours each): nine paired seeds for nominal vs randomised, eight for wide
    "hpr-humanoid-nom1m-cpu-seed7": dict(env="Humanoid-v5", steps=1_000_000, seeds="7", hours=11.0, gpu=False, cond="nominal"),
    "hpr-humanoid-rand1m-cpu-seed7": dict(env="Humanoid-v5", steps=1_000_000, seeds="7", hours=11.0, gpu=False, cond="randomised"),
    "hpr-humanoid-wide-cpu-seed7": dict(env="Humanoid-v5", steps=1_000_000, seeds="7", hours=11.0, gpu=False, cond="wide"),
    "hpr-humanoid-nom1m-cpu-seed8": dict(env="Humanoid-v5", steps=1_000_000, seeds="8", hours=11.0, gpu=False, cond="nominal"),
    "hpr-humanoid-rand1m-cpu-seed8": dict(env="Humanoid-v5", steps=1_000_000, seeds="8", hours=11.0, gpu=False, cond="randomised"),
    # Ten seeds for every Humanoid condition (wide seed 8, all three conditions seed 9), and the randomised partner
    # of the 1M-step Walker2d nominal check (seed 0), so that check compares like with like
    "hpr-humanoid-wide-cpu-seed8": dict(env="Humanoid-v5", steps=1_000_000, seeds="8", hours=11.0, gpu=False, cond="wide"),
    "hpr-humanoid-nom1m-cpu-seed9": dict(env="Humanoid-v5", steps=1_000_000, seeds="9", hours=11.0, gpu=False, cond="nominal"),
    "hpr-humanoid-rand1m-cpu-seed9": dict(env="Humanoid-v5", steps=1_000_000, seeds="9", hours=11.0, gpu=False, cond="randomised"),
    "hpr-humanoid-wide-cpu-seed9": dict(env="Humanoid-v5", steps=1_000_000, seeds="9", hours=11.0, gpu=False, cond="wide"),
    "hpr-walker2d-rand1m-cpu-seed0": dict(env="Walker2d-v5", steps=1_000_000, seeds="0", hours=11.0, gpu=False, cond="randomised"),
    # Walker2d at 1M steps for more seeds, to turn the one-seed training-length check into a result. A randomised run
    # takes about 4.7 hours, so two seeds share one session (budget 5 hours each); a nominal run takes about 5.6 hours,
    # so it runs alone to reach the full 1M steps.
    "hpr-walker2d-rand1m-cpu-seeds1-2": dict(env="Walker2d-v5", steps=1_000_000, seeds="1,2", hours=11.8, gpu=False, cond="randomised"),
    "hpr-walker2d-rand1m-cpu-seeds3-4": dict(env="Walker2d-v5", steps=1_000_000, seeds="3,4", hours=11.8, gpu=False, cond="randomised"),
    "hpr-walker2d-nom1m-cpu-seed1": dict(env="Walker2d-v5", steps=1_000_000, seeds="1", hours=11.0, gpu=False, cond="nominal"),
    "hpr-walker2d-nom1m-cpu-seed2": dict(env="Walker2d-v5", steps=1_000_000, seeds="2", hours=11.0, gpu=False, cond="nominal"),
    "hpr-walker2d-nom1m-cpu-seed3": dict(env="Walker2d-v5", steps=1_000_000, seeds="3", hours=11.0, gpu=False, cond="nominal"),
    # The shared sessions stopped the randomised seeds 1-4 at 905k-947k steps; one run per session reaches 1M.
    "hpr-walker2d-nom1m-cpu-seed4": dict(env="Walker2d-v5", steps=1_000_000, seeds="4", hours=11.0, gpu=False, cond="nominal"),
    "hpr-walker2d-rand1m-cpu-seed1": dict(env="Walker2d-v5", steps=1_000_000, seeds="1", hours=11.0, gpu=False, cond="randomised"),
    "hpr-walker2d-rand1m-cpu-seed2": dict(env="Walker2d-v5", steps=1_000_000, seeds="2", hours=11.0, gpu=False, cond="randomised"),
    "hpr-walker2d-rand1m-cpu-seed3": dict(env="Walker2d-v5", steps=1_000_000, seeds="3", hours=11.0, gpu=False, cond="randomised"),
    "hpr-walker2d-rand1m-cpu-seed4": dict(env="Walker2d-v5", steps=1_000_000, seeds="4", hours=11.0, gpu=False, cond="randomised"),
}


def cell(kind, src):
    c = {"cell_type": kind, "metadata": {}, "source": src}
    if kind == "code":
        c.update(execution_count=None, outputs=[])
    return c


def build():
    files = {f.name: f.read_text() for f in sorted((ROOT / "src" / "hpr").glob("*.py"))}
    write = "import pathlib\npathlib.Path('hpr').mkdir(exist_ok=True)\nFILES = " + json.dumps(files, indent=0) + \
            "\nfor name, text in FILES.items():\n    pathlib.Path('hpr', name).write_text(text)\nprint(sorted(FILES))\n"
    for name, cfg in KERNELS.items():
        d = ROOT / "notebooks" / name
        d.mkdir(parents=True, exist_ok=True)
        run = (f"!python -m hpr.run --env {cfg['env']} --steps {cfg['steps']} --seeds {cfg['seeds']} --conditions {cfg['cond']} "
               f"--hours {cfg['hours']} --episodes 10 --out /kaggle/working/out\n"
               "!cd /kaggle/working && zip -qr hpr_results.zip out -x 'out/models/*.zip' && ls -la /kaggle/working")
        nb = {"cells": [
            cell("markdown", f"# {name}\n\nHumanoid payload robustness: SAC on {cfg['env']}, trained with and without "
                             "payload randomisation, evaluated on symmetric and asymmetric torso payloads. "
                             "Code: src/hpr in the project repository (embedded below)."),
            cell("code", write),
            cell("code", "!pip install -q 'stable-baselines3>=2.3' 'gymnasium[mujoco]>=1.0' 'mujoco>=3.1'"),
            cell("code", run),
        ], "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                        "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
        (d / f"{name}.ipynb").write_text(json.dumps(nb, indent=1))
        meta = {"id": f"{USER}/{name}", "title": name, "code_file": f"{name}.ipynb", "language": "python",
                "kernel_type": "notebook", "is_private": True, "enable_gpu": cfg["gpu"], "enable_internet": True,
                "dataset_sources": [], "competition_sources": [], "kernel_sources": []}
        (d / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
    print("built", len(KERNELS), "notebooks")


if __name__ == "__main__":
    build()
