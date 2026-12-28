"""`car.read`: a finite element model of a car, as its makers published it, as nodes, elements and parts with names."""

from __future__ import annotations

from ..contract import Archive, Job, Runtime, Structure, module


@module(
    "car.read",
    inputs={"deck": Archive},
    outputs={"structure": Structure},
    params={
        "source": {},  # title, version, address, credit: what is said about the model wherever it is shown
    },
    runtime=Runtime(cpu=2.0, memory_gb=4.0),
)
def read(job: Job) -> None:
    import numpy as np

    from . import build, deck, names
    from .seen import seen

    given = job.load("deck")
    car = build.structure(deck.read(given.file))
    names.describe(car)
    faces, part = car.faces()
    clear = np.isin(part, [row for row, its in enumerate(car.parts) if its.look == "glass"])
    shown = seen(car.nodes, faces, clear)
    area = build.areas(car.nodes[faces])
    share = np.bincount(part, area * shown, len(car.parts)) / np.bincount(part, area, len(car.parts))
    for its, much in zip(car.parts, share):
        its.outside = bool(much > 0.05)  # less is a gap between two sheets
    car.source |= job.params["source"] | given.source
    job.save("structure", car)
    job.note(
        nodes=len(car.nodes), shells=len(car.shells), solids=len(car.solids), parts=len(car.parts),
        seen_from_outside=sum(its.outside for its in car.parts), elements_kg=round(sum(its.mass_kg for its in car.parts), 1),
    )  # fmt: skip
