"""One piece of a long run, as the runner makes it in a rented container: piece.py <work> <out> <impact> <params>.

The first settles the car. Each further one goes on from what lies in <out>, for the `hours` of the params. <out>/how then says `more`, `finished` or `lost`."""

import json
import shutil
import sys
from pathlib import Path

from real2sim.car import modules as car
from real2sim.contract import Archive, Course, Impact, call
from real2sim.core import worker
from real2sim.engines.courant.files import read_picture

work, out, impact, params = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], json.loads(sys.argv[4])
deck, told, folder = work / "deck", work / impact, work / "piece"
if not deck.exists():
    Archive(file=work / "car.zip").save(deck)
    call(car.read, {"deck": deck}, work / "car", {"source": {"credit": "CCSA, George Mason University, for FHWA"}})
if not told.exists():
    Course(told=json.loads((Path(__file__).parent / f"{impact}.json").read_text())).impact.save(told)
inputs = {"deck": deck, "structure": work / "car" / "structure", "impact": told}
first, module = not (out / "state").exists(), "engines.courant.run"
if not first:
    inputs["state"] = out / "state"
elif Impact.load(told).stance:
    module, params["hours"] = "engines.courant.settle", 3.0
shutil.rmtree(folder, ignore_errors=True)
folder.mkdir()
runtime = {"where": "local", "image": "engines.courant", "gpu": None, "cpu": 4.0, "memory_gb": 16, "timeout_s": None}
job = {
    "python": "real2sim.engines.courant.modules", "module": module, "runtime": runtime, "items": runtime,
    "inputs": {k: str(v) for k, v in inputs.items()}, "input_keys": {k: k for k in inputs}, "params": params, "seed": 0,
}  # fmt: skip
result = worker.execute(job, folder, folder / "log")
print(module, json.dumps(result, indent=1), flush=True)
number = len(list(out.glob("log-*"))) + 1
(out / f"result-{number:02d}.json").write_text(json.dumps(result, indent=1))
shutil.copy(folder / "log", out / f"log-{number:02d}")
for made in (folder / "out").glob("[a-z]*"):
    shutil.rmtree(out / made.name, ignore_errors=True)
    shutil.copytree(made, out / made.name)
scratch = folder / "out" / "_scratch"
for file in (*scratch.glob("*.log"), *scratch.glob("runT*"), *(scratch.glob("run_0000.out") if first else ())):
    shutil.copy(file, out / file.name)
pictures = sorted(scratch.glob("runA[0-9][0-9][0-9]"))[-2:]  # whose nodes say how much heavier the engine has made them
for file in pictures:
    shutil.copy(file, out / f"{number:02d}-{file.name}")
last = read_picture(pictures[-1]) if pictures else None
if last and "Mass Change" in last.on_nodes:
    heavier = last.on_nodes["Mass Change"]
    order = heavier.argsort()[::-1][:12]
    print("heaviest at", 1e3 * last.time, "ms:", [(int(last.node_id[n]), float(heavier[n])) for n in order], flush=True)
done = result["status"] == "done"
how = (
    "lost"
    if not done or result["notes"].get("broke_off")
    else "finished"
    if result["notes"].get("finished")
    else "more"
)
(out / "how").write_text(how)
print("how:", how, flush=True)
