"""One scene in one engine: a line of JSON with the numbers it is judged by and what a simulated second cost.

    python -m real2sim.bench.soft mujoco cube '{"law": "log", "poisson": 0.1}' '{"dt": 0.002}'

MuJoCo runs in the project's own environment. The others are third-party code and run in a container only, for example

    uv run python scripts/dev/offload.py --cpu 1 --pip superdex-physics==1.2.0 -- src/real2sim/bench/soft/__main__.py superdex pillow
    uv run python scripts/dev/offload.py --cpu 1 --pip newton==1.9.0,warp-lang==1.20.1 -- src/real2sim/bench/soft/__main__.py newton cube

ZOZO's solver needs the image of `engines.zozo`, which any computer with Docker can build, without a graphics card as well:

    docker build --build-arg BACKEND=cpu -t zozo src/real2sim/engines/zozo
    docker run --rm -v "$PWD/src:/src" -e PYTHONPATH=/src:/opt/ppf zozo python -m real2sim.bench.soft zozo cube '{"law": "log", "poisson": 0.1}'
"""

import argparse
import importlib
import json

from real2sim.bench.soft import scenes

ENGINES = ("mujoco", "superdex", "newton", "zozo")


def one(engine: str, name: str, choices: dict, settings: dict) -> dict:
    scene = scenes.make(name, **choices)
    run = importlib.import_module(f"real2sim.bench.soft.on_{engine}").run(scene, **settings)
    said = {"engine": engine, "scene": name, "choices": choices, "settings": settings, "state": run.state}
    said |= {"load_s": run.load_s, "cost": run.cost if len(run.t) else None} | run.info
    return said | scenes.measure(scene, run)


def _plain(value: object) -> object:
    return (
        round(value.item(), 5)
        if hasattr(value, "item")
        else round(value, 5)
        if isinstance(value, float)
        else str(value)
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("engine", choices=ENGINES)
    parser.add_argument("scene", choices=sorted(scenes.SCENES))
    parser.add_argument("choices", nargs="?", default="{}", help="of the scene, as JSON")
    parser.add_argument("settings", nargs="?", default="{}", help="of the engine, as JSON")
    given = parser.parse_args()
    said = one(given.engine, given.scene, json.loads(given.choices), json.loads(given.settings))
    print(json.dumps(said, default=_plain))


if __name__ == "__main__":
    main()
