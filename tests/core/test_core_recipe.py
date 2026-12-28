from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import core_toys
import pytest

from real2sim.contract import REGISTRY, Assets, Runtime
from real2sim.core import stage
from real2sim.core.discover import where
from real2sim.core.recipe import Recipe, RecipeError, load

MAKE = '[steps.make]\nuse = "toy.make"\n'
TWINS = '[steps.pair]\nuse = "toy.twins"\n'


def inputs(recipe: Recipe) -> dict[str, dict[str, str]]:
    return {name: {key: ".".join(ref) for key, ref in step.inputs.items()} for name, step in recipe.steps.items()}


def test_inputs_connect_by_type_or_by_name(write: Callable[..., Path], video: Path) -> None:
    text = f"""
    [inputs]
    clip = "{video.name}"
    {MAKE}
    [steps.scale]
    use = "toy.scale"
    [steps.other]
    use = "toy.scale"
    inputs.rollout = "scale"
    [steps.join]
    use = "toy.join"
    inputs = {{ left = "make", right = "other.rollout", clip = false }}
    [steps.pair]
    use = "toy.twins"
    [steps.seen]
    use = "toy.join"
    inputs = {{ left = "pair.rollout", right = "pair.shared" }}
    [steps.shown]
    use = "toy.join"
    inputs = {{ left = "pair.rollout", right = "pair.shared", clip = "clip" }}
    """
    assert inputs(load(write(text))) == {
        "make": {},
        "scale": {"rollout": "make.rollout"},
        "other": {"rollout": "scale.rollout"},
        "join": {"left": "make.rollout", "right": "other.rollout"},
        "pair": {},
        "seen": {"left": "pair.rollout", "right": "pair.shared"},  # `clip` is optional, and nobody named it
        "shown": {"left": "pair.rollout", "right": "pair.shared", "clip": "clip.clip"},
    }


@pytest.mark.parametrize(
    ("text", "said"),
    [
        ('[steps.a]\nuse = "toy.mak"', ["a: unknown module toy.mak; there is toy.make"]),
        (MAKE + "params = { y = 1 }", ["make: there is no param y; there are x, samples, objects"]),
        (MAKE + 'params = { x = "1" }', ["param x must be a float like 1.0, not '1'"]),
        (MAKE + "params = { samples = 2.5 }", ["param samples must be a int like 4, not 2.5"]),
        (MAKE + "params = { samples = true }", ["param samples must be a int"]),
        (MAKE + 'runtime = { gpus = 1, cpu = "2" }', ["no runtime gpus", "runtime cpu must be a float"]),
        ('[steps.f]\nuse = "toy.fail"\nruntime.timeout_s = 1.5', ["runtime timeout_s must be a int"]),
        (MAKE + 'runtime = { where = "moon" }', ["must be local or modal"]),
        (MAKE + 'runtime = { where = "modal", image = "core.nothing" }', ["the area core.nothing, and there is none"]),
        (MAKE + 'runtime = { where = "modal", image = "contract" }', ["contract/image.py does not exist"]),
        (MAKE + 'runtime = { where = "modal", gpu = "T5" }', ["there is no GPU T5"]),
        ('[steps.s]\nuse = "toy.scale"', ["s: input rollout: no earlier step makes a rollout (there is none)"]),
        ('[steps.w]\nuse = "toy.wait"\n[steps.s]\nuse = "toy.scale"', ["no earlier step makes a rollout (w: report)"]),
        (
            MAKE + '[steps.more]\nuse = "toy.make"\n[steps.s]\nuse = "toy.scale"',
            ["s: input rollout: make.rollout, more.rollout each make a rollout: name the one to take"],
        ),
        (TWINS + '[steps.s]\nuse = "toy.scale"', ["pair.rollout, pair.shared each make a rollout"]),
        (
            TWINS + '[steps.s]\nuse = "toy.scale"\ninputs.rollout = "pair"',
            ["pair can be pair.rollout or pair.shared: write which one"],
        ),
        (MAKE + '[steps.j]\nuse = "toy.join"', ["j: input left: right is a rollout too, so name the step each comes"]),
        (
            MAKE
            + '[steps.w]\nuse = "toy.watch"\ninputs.clip = "make"\n[steps.v]\nuse = "toy.watch"\ninputs.clip = "x"',
            ["w: input clip: make is no clip; make makes rollout", "v: input clip: there is no step or input 'x'"],
        ),
        (MAKE + '[steps.s]\nuse = "toy.scale"\ninputs.x = "make"', ["toy.scale has no input x; it has rollout"]),
        (MAKE + '[steps.s]\nuse = "toy.scale"\ninputs.rollout = false', ["there is no step or input False"]),
        (MAKE + '[steps.s]\nuse = "toy.scale"\ninputs.rollout = {}', ["there is no step or input {}"]),
        (
            '[steps.a]\nuse = "toy.scale"\ninputs.rollout = "b"\n[steps.b]\nuse = "toy.scale"\ninputs.rollout = "a"',
            ["these steps wait for each other: a -> b -> a"],
        ),
        ('[steps.f]\nuse = "toy.fit"\nparams = { helper = "nothing" }', ["the area nothing, and there is none"]),
        ('[inputs]\nclip = ""\n[steps.w]\nuse = "toy.watch"', ["clip: no file is given; for the clip, pass --clip"]),
        ('[inputs]\nclip = "none.mp4"\n[steps.w]\nuse = "toy.watch"', ["none.mp4 is neither a file nor"]),
        ('[inputs]\nmake = "a.mp4"\n' + MAKE, ["make is both an input and a step"]),
        ("[inputs]\nclip = 3\n" + MAKE, ["input clip must be a table"]),
        ('[steps.a]\nmodule = "toy.make"', ["step a: unknown key module; there are use, params"]),
        ("[steps.a]\nparams = { x = 1 }", ["step 'a' needs `use`"]),
        ("step = 1", ["unknown key step"]),
        ("steps = 1", ["steps must be a dict"]),
        ("seed = true", ["seed must be a int"]),
        ('objects = [{ id = "Red", label = "", role = "dynamic" }]', ["an object needs an id"]),
        ('objects = [{ id = "red", label = "", role = "dinamic" }]', ["a role ('dynamic', "]),
        ("[asks]\nx = 2.0\n" + MAKE, ["[asks] x must say in words what it is"]),
        ('[asks]\n"a b" = "it"\n' + MAKE, ["[asks] a b must"]),
        ("facts = 1\n" + MAKE, ["facts must be a dict"]),
        ("steps = {", ["r.toml: "]),
        (
            TWINS + "[results]\na = 'pair'\nb = 'x'",
            ["[results] a: pair can be pair.rollout or", "[results] b: there is no step"],
        ),
        (MAKE + "[results]\nlogs = 'make'", ["a result cannot be called 'logs'"]),
        (MAKE + "[steps.other]\nuse = false", ["there is no step 'other' to leave out; so far: make"]),
        ('extends = "r.toml"', ["extends itself"]),
        ('extends = "none.toml"', ["none.toml"]),
    ],
)
def test_every_problem_is_named(write: Callable[..., Path], text: str, said: list[str]) -> None:
    with pytest.raises(RecipeError) as caught:
        load(write(text))
    for part in said:
        assert part in str(caught.value)


def test_the_image_of_the_items_is_checked_too(write: Callable[..., Path], monkeypatch: pytest.MonkeyPatch) -> None:
    text = MAKE + '[steps.split]\nuse = "toy.split"\n'
    split = load(write(text)).steps["split"].module
    assert where(split.runtime, split.items) == "modal (cpu, image base, items cpu)"
    for area, said in {
        "nothing": "the area nothing, and there is none",
        "contract": "contract/image.py does not",
    }.items():
        monkeypatch.setitem(REGISTRY, "toy.split", replace(split, items=Runtime(where="modal", image=area)))
        with pytest.raises(RecipeError, match=f"split: .*{said}"):
            load(write(text))


def test_an_input_that_nobody_reads_may_be_missing(write: Callable[..., Path], video: Path) -> None:
    text = f'[inputs]\nclip = "{video.name}"\ntake2 = "none.mp4"\n[steps.watch]\nuse = "toy.watch"\n'
    assert list(load(write(text)).sources) == ["clip"]
    for reads in ('inputs.clip = "take2"', "[results]\nsecond = 'take2'"):
        with pytest.raises(RecipeError, match="take2: .*none.mp4 is neither"):
            load(write(text + reads))
    assert not load(write(MAKE + text + 'inputs.clip = "take2"'), until="make").sources


def test_all_problems_at_once_but_only_those_that_matter(write: Callable[..., Path]) -> None:
    text = MAKE + 'params = { y = 1 }\n[steps.a]\nuse = "no.such"\n[steps.b]\nuse = "toy.scale"\ninputs.rollout = "a"'
    with pytest.raises(RecipeError) as caught:
        load(write(text))
    assert [line.split(":")[0].strip() for line in str(caught.value).splitlines()[1:]] == ["make", "a"]
    with pytest.raises(RecipeError, match="no.such"):
        load(write(text), until="b")
    fine = MAKE + text.partition("\n[steps.a]")[1] + text.partition("\n[steps.a]")[2]
    assert list(load(write(fine), until="make").steps) == ["make"]
    with pytest.raises(RecipeError, match="there is no such step; there are make, a, b"):
        load(write(fine), until="c")


def test_seeds_objects_and_runtime(write: Callable[..., Path]) -> None:
    objects = '{ id = "red", label = "red block", role = "dynamic", size_m = 0.1 }'
    text = f"seed = 7\nobjects = [{objects}]\n{MAKE}[steps.b]\nuse = 'toy.make'\nseed = 8\nparams.objects = []\n"
    recipe = load(write(text + "runtime = { cpu = 3, gpu = 'T4' }"))
    make, other = recipe.steps.values()
    assert (make.seed, other.seed) == (7, 8)
    assert make.params["objects"] == [{"id": "red", "label": "red block", "role": "dynamic", "size_m": 0.1}]
    assert other.params["objects"] == [] and (other.runtime.cpu, other.runtime.gpu) == (3.0, "T4")
    assert make.runtime == make.module.runtime


def test_a_step_is_handed_only_what_it_reads_of_the_objects(write: Callable[..., Path]) -> None:
    """Or a number for one step, how a pillow is sewn, would make the one that looks for things on a GPU run again."""
    thing = 'id = "red", label = "", role = "dynamic", prompt = { frame = 3 }'
    text = "objects = [{ %s, sewn = { lower_m = %g } }]\n[steps.a]\nuse = 'toy.look'\n[steps.b]\nuse = 'toy.make'\n"
    one, other = (load(write(text % (thing, lower))).steps for lower in (0.007, 0.01))
    assert one["a"].params == other["a"].params == {"objects": [{"id": "red", "prompt": {"frame": 3}}]}
    assert one["b"].params != other["b"].params


def test_extends_and_set(write: Callable[..., Path], tmp_path: Path, video: Path) -> None:
    write(
        f'seed = 1\n[inputs]\nclip = "{video.name}"\n{MAKE}params = {{ x = 2, samples = 5 }}\n{TWINS}[results]\nfirst = "make"\nlast = "make"',
        "base.toml",
    )
    (tmp_path / "sub").mkdir()
    child = (
        'extends = "../base.toml"\n[steps.make]\nparams.x = 3\n[steps.pair]\nuse = "toy.scale"\ninputs.rollout = "make"'
    )
    recipe = load(write(child, "sub/child.toml"))
    assert recipe.steps["make"].params == {"x": 3.0, "samples": 5} and recipe.steps["make"].seed == 1
    assert recipe.steps["pair"].module.name == "toy.scale" and list(recipe.steps) == ["make", "pair"]
    child += "\n[results]\nlast = 'pair'"
    assert load(write(child, "sub/child.toml")).results == {"first": ("make", "rollout"), "last": ("pair", "rollout")}
    assert load(tmp_path / "sub/child.toml", until="make").results == {"first": ("make", "rollout")}
    less = 'extends = "base.toml"\nresults = { last = "make" }\n[steps.pair]\nuse = false'
    assert list(load(write(less, "less.toml")).steps) == ["make"]
    fewer = 'extends = "base.toml"\nresults = { %s = false }\n[steps.pair]\nuse = false'
    assert load(write(fewer % "last", "fewer.toml")).results == {"first": ("make", "rollout")}
    with pytest.raises(RecipeError, match="there is no result 'none' to leave out; so far: first, last"):
        load(write(fewer % "none", "fewer.toml"))
    sets = ["make.x=4.5", "seed = 9", "make.samples=6", "pair.seed=2", "pair.factor=1e-3"]
    steps = load(tmp_path / "sub/child.toml", sets=sets).steps
    assert steps["make"].params == {"x": 4.5, "samples": 6} and steps["pair"].params == {"factor": 1e-3}
    assert (steps["make"].seed, steps["pair"].seed) == (9, 2)
    assert load(tmp_path / "base.toml", sets=["pair.use=toy.wait"]).steps["pair"].module.name == "toy.wait"
    how = "write STEP.PARAM=VALUE, .* --clip PATH"
    problems = {"nobody.x=1": "nobody", "make.y=1": "no param y", "make.x=red": "'red'", "x": how}
    problems |= {'inputs={clip="w.mp4"}': how, 'results={a="make"}': how}
    for wrong, said in problems.items():
        with pytest.raises(RecipeError, match=said):
            load(tmp_path / "base.toml", sets=[wrong])


ASKS = """
[asks]
start = "the first frame that is drawn"
far = "how far it goes, in metres"
extra = "frames that are drawn as well; often none"
[facts]
extra = []
"""
DRAWN = """
[steps.drawn]
use = "toy.film"
inputs = { clip = "clip" }
params = { frames = ["$start", 9], pick = { also = "$extra", at = ["$far"] } }
"""


@pytest.fixture
def clip(write: Callable[..., Path], tmp_path: Path, video: Path) -> Callable[..., Path]:
    """Writes the recipe of a clip: its video and the lines given, on a chain that says what is done with it."""
    (tmp_path / "chains").mkdir()
    write(ASKS + MAKE + 'params = { x = "$far" }\n' + DRAWN, "chains/toy.toml")
    return lambda text: write(f'extends = "chains/toy.toml"\n[inputs]\nclip = "{video.name}"\n{text}', "clip.toml")


def test_a_chain_asks_and_a_clip_answers(clip: Callable[..., Path], write: Callable[..., Path], video: Path) -> None:
    answered = clip("[facts]\nstart = 4\nfar = 2")
    drawn = DRAWN.replace('"$start"', "4").replace('"$extra"', "[]").replace('"$far"', "2")
    by_hand = load(write(f'[inputs]\nclip = "{video.name}"\n{MAKE}params = {{ x = 2 }}\n{drawn}'))
    assert load(answered).steps == by_hand.steps  # and the keys of the store are made from the steps
    assert load(answered, sets=["facts.start=5"]).steps["drawn"].params["frames"] == [5, 9]
    assert load(answered, sets=["make.samples=$start"]).steps["make"].params["samples"] == 4
    more = load(write('extends = "clip.toml"\n[facts]\nextra = [30]\nstart = 6'))
    assert more.steps["drawn"].params == {"frames": [6, 9], "pick": {"also": [30], "at": [2]}}


def test_what_is_not_answered_is_named_once_in_the_words_of_the_chain(clip: Callable[..., Path]) -> None:
    wrong = clip("[facts]\nstrat = 4\n[steps.make]\nparams.y = 1")
    with pytest.raises(RecipeError) as caught:
        load(wrong)
    assert str(caught.value).splitlines()[1:] == [
        "  make: there is no param y; there are x, samples, objects",
        "  [facts] start is not answered: the first frame that is drawn",
        "  [facts] far is not answered: how far it goes, in metres",
        "  [facts] strat: nobody asks for it; there are start, far, extra",
    ]


def test_only_what_the_steps_take_has_to_be_answered(clip: Callable[..., Path]) -> None:
    half = clip("[facts]\nfar = 3")
    assert load(half, until="make").steps["make"].params == {"x": 3.0}
    with pytest.raises(RecipeError, match="start is not answered"):
        load(half, until="drawn")
    assert list(load(clip("[facts]\nfar = 3\n[steps.drawn]\nuse = false")).steps) == ["make"]


def test_a_fact_is_a_value_of_the_type_that_its_param_takes(write: Callable[..., Path]) -> None:
    text = '[asks]\nn = "samples"\n[facts]\nn = %s\n' + MAKE + 'params = { samples = "$n" }'
    assert load(write(text % 5)).steps["make"].params == {"samples": 5}
    with pytest.raises(RecipeError, match="make: param samples must be a int like 4, not '5'"):
        load(write(text % '"5"'))
    for other in ('"$n"', '[1, { a = "$x" }]'):
        with pytest.raises(RecipeError, match=r"\[facts\] n is made of other facts, and it can only be a value"):
            load(write(text % other))
    with pytest.raises(RecipeError, match="make: param samples takes \\$m, and nobody asks for that; there are n"):
        load(write((text % 5).replace('"$n"', '"$m"')))
    priced = MAKE + '[steps.sold]\nuse = "toy.licensed"\nparams = { terms = "$5 or $n" }'
    assert load(write(priced)).steps["sold"].params == {"terms": "$5 or $n"}  # a text in which a dollar stands


def test_the_clip_of_the_command_line(write: Callable[..., Path], video: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    recipe = write('[inputs]\nclip = ""\n[steps.watch]\nuse = "toy.watch"')
    monkeypatch.chdir(video.parent)
    assert load(recipe, clip=video.name).sources["clip"].path == video


def test_the_stage(write: Callable[..., Path], tmp_path: Path) -> None:
    made = core_toys.rollout(1).save(tmp_path / "made")
    for number in range(2):
        assert stage.publish("toy", made, "by hand", {"error": number}).name == f"00{number}"
    assert stage.latest("toy", "rollout").name == "001"
    ((place, note),) = stage.published()
    assert place == "toy/rollout/001" and (note["maker"], note["error"], note["holdout"]) == ("by hand", 1, False)
    recipe = load(write('[steps.s]\nuse = "toy.scale"\ninputs.rollout = "stage:toy/rollout"'))
    assert recipe.sources["stage:toy/rollout"].path == stage.latest("toy", "rollout")
    recipe = load(write('[steps.s]\nuse = "toy.scale"\ninputs.rollout = "stage:toy/rollout/000"'))
    assert recipe.sources["stage:toy/rollout/000"].path == stage.latest("toy", "rollout").with_name("000")
    for missing in ("toy/camera", "toy/rollout/002"):
        with pytest.raises(RecipeError, match=f"nothing is on the stage as {missing}"):
            load(write(f'[steps.s]\nuse = "toy.scale"\ninputs.rollout = "stage:{missing}"'))
    with pytest.raises(ValueError, match="say who made it"):
        stage.publish("toy", made)
    with pytest.raises(ValueError, match="clip name"):
        stage.publish("../toy", made, "by hand")


@pytest.fixture
def put(tmp_path: Path) -> Callable[..., Path]:
    """Publish something of a type under the clip `toy`, made from the numbers given."""
    made = {"camera": core_toys.camera(), "assets": Assets(), "rollout": core_toys.rollout(1)}
    return lambda kind, **made_from: stage.publish(
        "toy", made[kind].save(tmp_path / kind), "by hand", made_from=made_from
    )


def draw(**numbers: str) -> str:
    """A step that reads three things from the stage: of each the number given, or the newest."""
    places = {kind: "/".join(["stage:toy", kind, *numbers.get(kind, "").split()]) for kind in ("camera", "assets")}
    named = ", ".join(f'{kind} = "{place}"' for kind, place in (places | {"rollout": "stage:toy/rollout"}).items())
    return f'[steps.draw]\nuse = "toy.draw"\ninputs = {{ {named} }}\n'


def test_what_comes_from_the_stage_has_to_belong_together(write: Callable[..., Path], put: Callable[..., Path]) -> None:
    put("camera")
    put("assets", camera="000")
    put("rollout", camera="000", assets="000")
    load(write(draw()))
    put("camera")
    with pytest.raises(RecipeError) as caught:
        load(write(draw()))
    said = "  stage:toy/{0}: toy/{0}/000 was made from toy/camera/000, but the recipe takes toy/camera/001; {1}"
    fits = "stage:toy/camera/000 would fit"
    assert str(caught.value).splitlines()[1:] == [said.format("assets", fits), said.format("rollout", fits)]
    recipe = load(write(draw(camera="000")))
    assert [source.path.name for source in recipe.sources.values()] == ["000"] * 3

    place = stage.latest("toy", "camera")  # the same by its path, and what nobody reads neither disturbs nor helps
    load(write(f'[inputs]\nother = "{place}"\n' + draw(camera="000")))
    for camera in (place, "stage:toy/camera/001"):
        text = f'[inputs]\nold = "stage:toy/camera/000"\nnew = "{camera}"\n' + draw()
        with pytest.raises(RecipeError, match="toy/rollout/000 was made from toy/camera/000"):
            load(write(text.replace('camera = "stage:toy/camera"', 'camera = "new"')))


def test_a_new_look_goes_with_the_old_motion_and_a_new_camera_does_not(
    write: Callable[..., Path], put: Callable[..., Path]
) -> None:
    put("camera")
    put("assets", camera="000")
    put("rollout", camera="000", assets="000")
    put("assets", camera="000", assets="000")
    put("assets", camera="000", assets="001")
    load(write(draw()))  # 002 is what the rollout was made from, painted twice since
    put("assets", camera="000")
    with pytest.raises(RecipeError, match="toy/rollout/000 was made from toy/assets/000, but .* takes toy/assets/003"):
        load(write(draw()))
    put("camera", camera="000")
    with pytest.raises(RecipeError, match="toy/rollout/000 was made from toy/camera/000, but .* takes toy/camera/001"):
        load(write(draw(assets="002")))


def test_a_note_says_in_one_way_what_something_was_made_from(
    write: Callable[..., Path], put: Callable[..., Path], tmp_path: Path
) -> None:
    def note(place: Path) -> dict:
        return json.loads((place / "note.json").read_text())

    first = put("camera")
    put("camera")
    for said in ("000", "camera/000", "toy/camera/000", first):
        assert note(put("assets", camera=said))["from"] == {"camera": "toy/camera/000"}
    for said in ({"camera": "camera/000"}, "camera 000"):  # as scripts say it that know nothing of `made_from`
        made = stage.publish("toy", tmp_path / "assets", "by hand", {"from": said, "px": 1})
        assert note(made)["from"] == {"camera": "toy/camera/000"} and note(made)["px"] == 1
    for said in ("007", ""):
        with pytest.raises(LookupError, match=f"made from toy/camera/?{said}, which is not on the stage"):
            put("assets", camera=said)
    with pytest.raises(ValueError, match='as made_from={"camera": "001"}, not .a drawing'):
        stage.publish("toy", tmp_path / "assets", "by hand", {"from": "a drawing"})

    rollout = put("rollout")  # the three ways of the notes from before
    for said in ({"camera": "000", "clip": "000"}, {"camera": "camera/000"}, "clip 000, camera 000"):
        (rollout / "note.json").write_text(json.dumps({"from": said}))
        with pytest.raises(RecipeError, match="toy/rollout/000 was made from toy/camera/000"):
            load(write(draw()))


WATCH = '[steps.watch]\nuse = "toy.watch"\ninputs.clip = "take2"\n'
FIT = '[steps.fit]\nuse = "toy.fit"\n'


def test_nothing_fitted_comes_from_held_out_data(
    write: Callable[..., Path], video: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    take2 = f'[inputs]\ntake2 = {{ path = "{video.name}", holdout = true }}\n'
    with pytest.raises(RecipeError, match="fit: makes params from watch, which is held out for scoring"):
        load(write(take2 + WATCH + FIT))
    assert load(write(take2 + WATCH + FIT), until="watch").sources["take2"].holdout
    load(write(take2.replace("true", "false") + WATCH + FIT))

    monkeypatch.setattr("real2sim.core.recipe.EXEMPT", {"toy.fit"})  # may read it, but what it makes stays held out
    load(write(take2 + WATCH + FIT))
    again = '[steps.again]\nuse = "toy.refit"\n'
    with pytest.raises(RecipeError, match="again: makes params from fit, which is held out for scoring"):
        load(write(take2 + WATCH + FIT + again))


def test_a_held_out_take_is_not_set_free_by_accident(
    write: Callable[..., Path], video: Path, tmp_path: Path, capsys
) -> None:
    other = tmp_path / "other.mp4"
    other.write_bytes(video.read_bytes() + b"\0")
    write(f'[inputs]\ntake2 = {{ path = "{video.name}", holdout = true }}\n' + WATCH + FIT, "base.toml")
    for entry in ('"other.mp4"', '{ path = "other.mp4" }', "{}"):
        with pytest.raises(RecipeError, match="fit: makes params from watch, which is held out"):
            load(write(f'extends = "base.toml"\ninputs.take2 = {entry}'))
    for entry in ('{ path = "other.mp4", holdout = false }', "{ holdout = false }"):
        assert not load(write(f'extends = "base.toml"\ninputs.take2 = {entry}')).sources["take2"].holdout

    held = f'[inputs]\nclip = {{ path = "{video.name}", holdout = true }}\n[steps.watch]\nuse = "toy.watch"\n'
    with pytest.raises(RecipeError, match="held out"):
        load(write(held + FIT), clip=other)

    both = f'[inputs]\nclip = "{video.name}"\ntake2 = {{ path = "copy.mp4", holdout = true }}\n'
    both += '[steps.watch]\nuse = "toy.watch"\ninputs.clip = "clip"\n'
    (tmp_path / "copy.mp4").write_bytes(other.read_bytes())
    assert load(write(both)).sources
    (tmp_path / "copy.mp4").write_bytes(video.read_bytes())
    with pytest.raises(RecipeError, match="clip: is the same video as take2, which is held out"):
        load(write(both))


def test_the_stage_remembers_what_is_held_out(write: Callable[..., Path], video: Path, tmp_path: Path) -> None:
    from real2sim.contract import Clip, media

    clip = Clip(video, (48, 32), media.probe(video)["times"], holdout=True)
    report = core_toys.Report({"x": 1.0}).save(tmp_path / "report")
    first = stage.publish("toy-take2", report, "by hand")  # before anyone could know
    stage.publish("toy-take2", clip.save(tmp_path / "clip"), "by hand")
    second = stage.publish("toy-take2", report, "by hand", {"holdout": False})  # a note cannot set it free
    assert json.loads((second / "note.json").read_text())["holdout"] is True
    assert stage.is_holdout(stage.publish("toy", report, "by hand", {"holdout": True}))
    fit = FIT + 'inputs.report = "stage:toy-take2/report"'
    with pytest.raises(RecipeError, match="held out"):
        load(write(fit))
    (first.parent / "LATEST").write_text("000\n")
    with pytest.raises(RecipeError, match="held out"):
        load(write(fit))
    with pytest.raises(RecipeError, match="held out"):
        load(write(f'[inputs]\nreport = "{second}"\n{FIT}'))
    text = f'[inputs]\nmine = "{video.name}"\n[steps.watch]\nuse = "toy.watch"\ninputs.clip = "mine"\n'
    text += '[steps.exam]\nuse = "toy.watch"\ninputs.clip = "stage:toy-take2/clip"\n'
    with pytest.raises(RecipeError, match="mine: is the same video as stage:toy-take2/clip, which is held out"):
        load(write(text))
