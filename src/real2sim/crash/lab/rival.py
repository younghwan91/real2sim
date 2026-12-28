"""What a neural solver of 2026 makes of the same few runs, asked for the same crashes that nobody learned from.

The solvers are those that NVIDIA's PhysicsNeMo trains for cars that crash, from its release 2.3.0 (Apache-2.0, PyPI), set up as in its own example
`structural_mechanics/crash`: the whole crash in one go, every node a token with its place and its sheet, squared error, Muon and AdamW from
1e-4 down a cosine to 3e-7. Two things differ. There 135 crashes are learned for up to 10,000 rounds, here a tenth as many for some
hundred rounds, `steps`; the error on what was learned is printed, so that one sees whether that was enough. And here a node is also told how
it lies to the edge of the obstacle. DeFormer, their newest for whole cars, answers for one time at a time and is not tried.

It answers in two ways: `times`, where everything is at fixed times, as in the example; and `ways`, how the front is folded at fixed ways of the
cabin, with the cabin's own motion from `small.py`. The second is the small model with a network in the place of its weighted sum.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

import numpy as np

from ...contract import Refused, Structure
from .digest import RAILS, per_node
from .drawn import drawn
from .library import again
from .plan import POLE_M
from .score import TIMES, Nodes, Way, asked_for, off
from .small import Small, distinct, placed
from .types import Digest, Library, Setting

ATTENTION = {"GeoFLARE": "GALE_FA", "GeoTransolver": "GALE"}  # Transolver is a network of its own
SHAPE = {"n_layers": 6, "n_hidden": 256, "n_head": 8, "slice_num": 128, "use_te": False}  # as in the example
RATE, DECAY = (1e-4, 3e-7), 1e-4
POOL = 40_000  # nodes to learn from, beside those that are asked for
WAY_M = 0.04  # between two shapes, for `ways`
EDGE_M = 0.5  # beyond this it does not matter how far the edge of the obstacle is
FEWEST = 4  # runs to learn from

Solver = Callable[[np.ndarray, np.ndarray], np.ndarray]  # (n, C) of the nodes, (G,) of the crash -> (n, T, 3) m


def compare(
    car: Structure, library: Library, checks: list[str], solvers: list[str], at: list[str], **how: Any
) -> dict[str, dict[str, Any]]:
    """For every check how far each way is from it, see `score.off`, when nobody has learned from any of them."""
    nodes = np.unique(drawn(car).node)
    asked = asked_for(car, nodes)
    others = np.random.default_rng(0).permutation(np.setdiff1d(np.arange(len(nodes)), asked))[:POOL]
    runs = again(car, library, nodes[np.sort(np.r_[asked, others])])
    learned = distinct([its for name, its in runs.items() if name not in checks])
    if not checks or len(learned) < FEWEST:
        raise Refused("too_few_runs", f"{len(learned)} runs to learn from and {len(checks)} to ask for")
    answers: dict[str, dict[str, Nodes]] = {name: {} for name in checks}
    for kind in at:
        task = Task(car, learned, kind)
        for solver in solvers:
            answer = trained(task, solver, **how)
            for name in checks:
                answers[name][f"{solver} at fixed {kind}"] = task.nodes(runs[name].setting, answer)
    return {name: off(car, runs[name], learned, answers[name]) for name in checks}


def table(said: dict[str, dict[str, Any]]) -> dict[str, float]:
    """mm, the middle of all: of every way when the car has come to rest, over all checks and places; then of one check, of one place, and on the way
    there."""
    made = {}
    for kind in next(iter(said.values()))["ways_mm"]:
        off = {name: its["ways_mm"][kind] for name, its in said.items()}  # check -> place -> one for each time
        made[kind] = np.median([times[-1] for places in off.values() for times in places.values()])
        for name, places in off.items():
            made[f"{kind}, {name}"] = np.median([times[-1] for times in places.values()])
        for place in next(iter(off.values())):
            made[f"{kind}, {place}"] = np.median([places[place][-1] for places in off.values()])
        for row, t in enumerate(TIMES):
            if now := [times[row] for places in off.values() for times in places.values() if row < len(times)]:
                made[f"{kind}, {1e3 * t:.0f} ms"] = np.median(now)
    return {name: round(float(value), 1) for name, value in made.items()}


class Task:
    """The runs as numbers for a network: what it is told of each node and of the crash, and what it has to say."""

    def __init__(self, car: Structure, runs: list[Digest], at: str) -> None:
        self.car, self.small = car, Small(runs)
        asked = asked_for(car, runs[0].rows)
        self.asked = len(asked)  # they come first
        first = np.r_[asked, np.random.default_rng(0).permutation(np.setdiff1d(np.arange(len(runs[0].rows)), asked))]
        self.way, self.row = Way(car, runs, first), runs[0].rows[first]
        ends = [run.top if at == "ways" else run.its.t[-1] for run in self.small.runs]
        self.steps = TIMES if at == "times" else np.linspace(0, max(ends), round(max(ends) / WAY_M) + 1)[1:]
        shape = self._folded if at == "ways" else self._placed
        self.said = np.stack([shape(i) for i in range(len(runs))])  # (R, n, T, 3) m
        self.known = np.array([self.steps <= end + 1e-9 for end in ends])  # (R, T)
        self.at = at

    def _placed(self, i: int) -> np.ndarray:
        return np.stack([self.way.of_run(i, t) - self.way.rest for t in self.steps], 1).astype(np.float32)

    def _folded(self, i: int) -> np.ndarray:
        run, move = self.small.runs[i], self.way.move[i]
        rows = np.array([run.row_at(way) for way in self.steps])
        low = np.minimum(rows.astype(int), len(move) - 2)
        share = (rows - low)[:, None, None]
        return ((1 - share) * move[low] + share * move[low + 1]).transpose(1, 0, 2).astype(np.float32)

    def told(self, setting: Setting) -> tuple[np.ndarray, np.ndarray]:
        """(n, 6) of the nodes: place, thickness of the sheet, the force at which it yields, how far inside the edge of the obstacle; and (6,) of the crash."""
        car = self.car
        thick = np.array([part.thickness_m for part in car.parts])
        thick[car.rows(RAILS.split(":")[1])] *= setting.thickness
        strong = thick * [part.yield_pa or 0.0 for part in car.parts]
        sheet = per_node(car, self.row)
        y = car.nodes[:, 1]
        if setting.obstacle == "pole":
            inside = POLE_M[0] / 2 - np.abs(y - setting.overlap * y.max())
        else:
            inside = y - (y.max() - setting.overlap * np.ptp(y)) + (EDGE_M if setting.obstacle == "wall" else 0.0)
        nodes = [sheet(values[car.shell_part]) for values in (thick, strong)]
        nodes = np.c_[car.nodes[self.row], *nodes, np.clip(inside[self.row], -EDGE_M, EDGE_M)]
        crash = [*placed([setting])[0], setting.kg / 1000, setting.obstacle == "pole"]
        return nodes.astype(np.float32), np.array(crash, np.float32)

    def nodes(self, setting: Setting, answer: Solver) -> Nodes:
        """Where the nodes that are asked for are at any time."""
        n, way = self.asked, self.way
        made = np.concatenate([np.zeros((n, 1, 3)), answer(*self.told(setting))[:n]], 1)
        steps = np.r_[0.0, self.steps]

        def mixed(at: float) -> np.ndarray:
            row = float(np.interp(at, steps, np.arange(len(steps))))
            low = min(int(row), len(steps) - 2)
            return (1 - row + low) * made[:, low] + (row - low) * made[:, low + 1]

        if self.at == "times":
            return lambda t: way.rest[:n] + mixed(t)
        crash = self.small.at(setting)
        still = way.mixed(crash.terms(crash.stopped))[:n]

        def nodes(t: float) -> np.ndarray:
            back = (
                way.mixed(crash.terms(t))[:n] - still if t > crash.stopped else 0.0
            )  # how it springs back is not asked
            return way.placed(crash.cabin(t), mixed(crash.where(t)[0]) + back, n)

        return nodes


def trained(task: Task, solver: str, steps: int, tokens: int, seed: int) -> Solver:
    """A network that has learned from the runs of the task."""
    import torch

    tokens = max(tokens, task.asked)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    nodes, crash = (np.stack(its) for its in zip(*(task.told(run.setting) for run in task.small.runs)))
    known = task.known[:, None, :, None]
    wide = float(np.sqrt((task.said**2 * known).sum() / (known.sum() * task.said.shape[1] * 3)))
    of_nodes, of_crash = _evenly(nodes.reshape(-1, nodes.shape[-1])), _evenly(crash)

    def there(its: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(its).to(device, torch.float32)

    told, about = there(of_nodes(nodes)), there(of_crash(crash))
    wanted = torch.from_numpy(task.said / wide).to(device).flatten(2)
    counts = torch.from_numpy(np.repeat(task.known, 3, 1).astype(np.float32)).to(device)
    network, ask = _network(solver, told.shape[-1], about.shape[-1], wanted.shape[-1])
    network.to(device).train()
    flat, rest = [], []
    for weights in network.parameters():
        (flat if weights.ndim == 2 else rest).append(weights)
    movers = [
        torch.optim.Muon(flat, RATE[0], weight_decay=DECAY, adjust_lr_fn="match_rms_adamw"),
        torch.optim.AdamW(rest, RATE[0], weight_decay=DECAY),
    ]
    slower = [torch.optim.lr_scheduler.CosineAnnealingLR(its, steps, RATE[1]) for its in movers]
    begun, order, asked = time.perf_counter(), [], torch.arange(task.asked, device=device)
    for step in range(steps):
        order = order or list(rng.permutation(len(told)))
        run, others = order.pop(), torch.randperm(told.shape[1] - task.asked, device=device) + task.asked
        some = torch.cat([asked, others])[:tokens]  # what is asked for is always among them
        with torch.autocast(device, torch.bfloat16, enabled=device == "cuda"):
            said = ask(told[run, some], about[run])
        loss = (((said.float() - wanted[run, some]) ** 2).mean(0) * counts[run]).sum() / counts[run].sum()
        network.zero_grad()
        loss.backward()
        for its in (*movers, *slower):
            its.step()
        if (step + 1) % max(1, steps // 10) == 0:
            off_mm, each = 1e3 * wide * float(loss.detach()) ** 0.5, (time.perf_counter() - begun) / (step + 1)
            print(f"{solver} at fixed {task.at}: {step + 1}, {off_mm:.1f} mm, {each:.3f} s a step", flush=True)
    network.eval()

    @torch.no_grad()
    def answer(nodes: np.ndarray, crash: np.ndarray) -> np.ndarray:
        with torch.autocast(device, torch.bfloat16, enabled=device == "cuda"):
            said = ask(there(of_nodes(nodes))[:tokens], there(of_crash(crash)))
        return wide * said.float().cpu().numpy().reshape(len(said), -1, 3)

    return answer


def _evenly(its: np.ndarray) -> Callable[[np.ndarray], np.ndarray]:
    """(n, C) to about -1 to 1. What was nearly the same in all runs stays small when a crash that is asked for differs in it."""
    middle, wide = its.mean(0), its.std(0) + 0.05 * np.abs(its).max(0) + 1e-9
    return lambda other: (other - middle) / wide


def _network(solver: str, of_node: int, of_crash: int, out: int) -> tuple[Any, Callable]:
    """A network, and how it is asked for (n, out) by (n, C) of the nodes, whose first three are their places, and (G,) of the crash."""
    import torch

    if solver == "Transolver":
        from physicsnemo.models.transolver import Transolver

        network = Transolver(functional_dim=of_node + of_crash, embedding_dim=3, out_dim=out, **SHAPE)
        return network, lambda nodes, crash: network(
            torch.cat([nodes, crash.expand(len(nodes), -1)], 1)[None], embedding=nodes[None, :, :3]
        )[0]
    from physicsnemo.models.geotransolver import GeoTransolver

    network = GeoTransolver(
        functional_dim=of_node, out_dim=out, geometry_dim=3, global_dim=of_crash, include_local_features=True,
        attention_type=ATTENTION[solver], **SHAPE,
    )  # fmt: skip
    return network, lambda nodes, crash: network(
        local_embedding=nodes[None], local_positions=nodes[None, :, :3], global_embedding=crash[None, None],
        geometry=nodes[None, :, :3],
    )[0]  # fmt: skip
