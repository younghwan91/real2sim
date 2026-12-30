"""`light.fit`: the lamps, paints and gloss of the real scene, and the plate freed of shadows and reflections."""

from __future__ import annotations

from ..contract import Appearance, Assets, Camera, Clip, Job, Masks, Poses, Refused, Runtime, module


@module(
    "light.fit",
    inputs={"clip": Clip, "masks": Masks, "camera": Camera, "assets": Assets, "poses": Poses, "appearance": Appearance},
    outputs={"assets": Assets, "appearance": Appearance},
    params={
        # [[first, end], [first, end]]: frames in which only the driver moves, before and after the event. An empty one of the two: nothing lies
        # still then, and the calmest frame takes its place. A single window: nothing lies still again after it, and the lamps are told from the
        # shading of what is soft and the shadows on the scenery
        "still": None,
        "since": 0.0,  # s, clip time from which on nobody has a hand in the picture any more: a calm frame is not looked for before that
        "rounds": 2,  # of drawing and solving; 0: only what the shadows and the mean colours tell
        "clean": 10,  # frames of each window from which the plate is worked out again
        # how far the wall stands behind the end of the table, which is then the line where both meet in the picture. A shadow on the wall
        # tells: with 0 it is drawn beside its place
        "wall_behind_m": 0.0,
    },
    runtime=Runtime(where="modal", image="render", gpu="T4", cpu=4, memory_gb=12, timeout_s=900),
    uses=("render",),
)
def light_fit(job: Job) -> None:
    """The things are drawn at their measured poses before and after the event; one unknown strength per lamp and one factor
    per paint make the drawings equal to the two still pictures, and the empty scene equal to the plate. Of `appearance` only
    the plate and the camera are used: lamps and materials are found from nothing. `assets` goes through as it came, but for a
    wall that steps back; the textures are in `appearance` and hold only for these meshes."""
    from . import backdrop, fit, one

    clip, masks, camera, assets, poses, look = (job.load(name) for name in job.module.inputs)
    if not job.params["still"]:
        raise Refused("no_still_frames", "the param `still` names the frames in which only the driver moves")
    if look.plate is None:
        raise Refused("no_plate", "the look has no picture of the empty scene")
    if job.params["wall_behind_m"]:
        assets = backdrop.set_back(assets, camera, job.params["wall_behind_m"], job.scratch / "meshes")
    if len(job.params["still"]) == 1:
        stage = one.Stage(clip, masks, camera, assets, poses, look, tuple(job.params["still"][0]))
        lights, about = one.find(stage)
        look, plain = one.dressed(stage, lights, job.scratch / "textures")
        job.save("appearance", look)
        job.save("assets", assets)
        job.note(**about, **plain, frame=stage.still.frame, not_there=stage.hidden)
        return
    bench = fit.bench(clip, masks, camera, assets, poses, look, job.params["still"], job.params["since"])
    look, lens = fit.focused(bench, look)
    look, found = fit.first(bench, look)
    look, above = fit.bounded(bench, look)
    job.note(lens=lens, search=found, exposure=round(bench.exposure, 4))
    for n in range(job.params["rounds"]):
        look, errors = fit.relight(bench, look, fit.views(bench, look))
        look, above = fit.bounded(bench, look)
        job.note(**{f"round_{n + 1}": errors})
    look, paints = fit.repaint(bench, look, job.scratch / "textures")
    look, plate = fit.scrub(bench, look, job.params["clean"])
    job.save("appearance", look)
    job.save("assets", assets)
    job.note(
        **plate,
        photographs=paints,
        mirrors_more_than_the_plate_shows=above,
        lamps=fit.described(bench, look),
        spent_s=bench.seconds,
    )
