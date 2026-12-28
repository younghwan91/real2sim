import assert from "node:assert/strict";
import { test } from "node:test";
import { added, bodies, NOTHING, rolls } from "../../../src/real2sim/dashboard/web/stage/model.js";
import { ball, block, cup, engineOf, missing, placeOf, upright, world } from "./table.js";

const ROW = ["a", "b", "c"].map((id, k) => block(id, 0.035 * k, 0));
/** A stick that comes from the left and knocks the row over. */
const STICK = { ...block("stick", -0.1, 0, [0.006, 0.05, 0.006]), role: "driver", surface: "stick", pos: [-0.1, 0, 0.06] };
const WAY = { stick: { t: [0, 2], pos: [[-0.1, 0, 0.06], [0.1, 0, 0.06]], quat: [[1, 0, 0, 0], [1, 0, 0, 0]] } };
const fell = (engine) => ROW.filter(({ id }) => upright(engine, id) < 0.5).length;

test("before the clock is started the drivers wait and what stands stays", { skip: missing }, () => {
  const engine = engineOf([...ROW, STICK], {}, WAY);
  engine.advance(3);
  assert.deepEqual(placeOf(engine, "a").slice(0, 3), ROW[0].pos);
  assert.equal(engine.sample, 0);
});

test("the same start gives the same motion, however the time is cut", { skip: missing }, () => {
  const [one, other] = [engineOf([...ROW, STICK], {}, WAY), engineOf([...ROW, STICK], {}, WAY)];
  one.play();
  one.advance(2);
  other.play();
  for (let k = 0; k < 137; k++) other.advance(2 / 137);
  assert.equal(fell(one), 3);
  assert.equal(one.sample, other.sample);
  assert.deepEqual(placeOf(one, "c"), placeOf(other, "c"));
});

test("one goes back in time and comes to the same place again", { skip: missing }, () => {
  const engine = engineOf([...ROW, STICK], {}, WAY);
  engine.play();
  engine.advance(2);
  const end = placeOf(engine, "c");
  engine.seek(0);
  assert.deepEqual(placeOf(engine, "c").slice(0, 3), ROW[2].pos);
  assert.equal(engine.running, false);
  engine.seek(0.77);
  assert.equal(engine.sample, Math.round(0.77 * 480));
  engine.seek(2);
  assert.deepEqual(placeOf(engine, "c"), end);
});

test("what is held is brought there, pushes others and does not go through them", { skip: missing }, () => {
  const engine = engineOf([block("a", 0, 0), block("b", 0.05, 0)]);
  for (let k = 1; k <= 60; k++) {
    engine.hold("a", [(0.12 * k) / 60, 0, 0.04], [1, 0, 0, 0]);
    engine.advance(1 / 60);
    const [a, b] = [placeOf(engine, "a"), placeOf(engine, "b")];
    if (upright(engine, "b") > 0.99) assert.ok(b[0] - a[0] > 0.0139, `${b[0] - a[0]} m apart`);
  }
  engine.advance(0.3);
  assert.ok(Math.abs(placeOf(engine, "a")[0] - 0.12) < 1e-3);
  assert.ok(placeOf(engine, "b")[0] > 0.12);
});

test("what is held does not go into the table", { skip: missing }, () => {
  const engine = engineOf([block("a", 0, 0)]);
  engine.hold("a", [0, 0, -0.1], [1, 0, 0, 0]);
  engine.advance(1);
  assert.ok(placeOf(engine, "a")[2] > 0.0378);
});

test("let go it falls and stands, without a jump, and the clock starts", { skip: missing }, () => {
  const engine = engineOf([block("a", 0, 0), STICK], {}, WAY);
  engine.hold("a", [0.05, 0.12, 0.045], [1, 0, 0, 0]);
  engine.advance(0.5);
  assert.equal(engine.sample, 0);
  engine.release();
  engine.advance(1);
  const [x, y, z] = placeOf(engine, "a");
  assert.ok(Math.hypot(x - 0.05, y - 0.12) < 1e-3 && Math.abs(z - 0.038) < 1e-4);
  assert.ok(upright(engine, "a") > 0.9999);
  assert.equal(engine.sample, 480);
});

test("when the drivers have gone their way and all is at rest there is nothing more to compute", { skip: missing }, () => {
  const engine = engineOf([...ROW, STICK], {}, WAY);
  engine.play();
  engine.advance(4);
  assert.ok(!engine.plays() && !engine.moves());
  engine.hold("a", [0, 0.1, 0.05], [1, 0, 0, 0]);
  assert.ok(engine.moves());
});

test("the clock ends with the film, also when a driver would go on", { skip: missing }, () => {
  const round = Array.from({ length: 241 }, (_, k) => [Math.cos(k / 2), 0, 0, Math.sin(k / 2)]);
  const engine = engineOf([...ROW, STICK], {}, { stick: { t: round.map((_, k) => k), pos: round.map(() => [-0.1, 0, 0.06]), quat: round } });
  engine.play();
  engine.advance(240);
  assert.ok(!engine.plays() && !engine.moves());
  assert.equal(engine.sample, 2 * 480);
  assert.ok(engine.way.length <= 21);
});

test("what is let go at the end of the film still falls, and what rolls on for ever is left alone at last", { skip: missing }, () => {
  const engine = engineOf([...ROW, ball("ball", 0, 0.2, 0.015)]);
  engine.play();
  engine.advance(1.9);
  engine.hold("a", [0, 0.1, 0.2], [1, 0, 0, 0]);
  engine.advance(0.3);
  engine.release();
  engine.advance(0.05);
  assert.ok(engine.moves() && placeOf(engine, "a")[2] > 0.1);
  engine.advance(5);
  assert.ok(!engine.moves() && Math.abs(placeOf(engine, "a")[2] - 0.038) < 1e-4);
  engine.hold("ball", [0, 0.2, 0.017], [1, 0, 0, 0]);
  engine.release([0.5, 0, 0]);
  engine.advance(60);
  assert.ok(!engine.moves());
});

test("a ball rolls, and comes to rest when its contact holds it back", { skip: missing }, () => {
  const [radius, speed, lever] = [0.02, 0.4, 1e-3];
  const engine = engineOf([ball("ball", 0, 0, radius)], { pairs: { ball__support: [0.5, 0, lever] } });
  engine.data.qvel.set([speed, 0, 0, 0, speed / radius, 0]);
  engine.play();
  engine.advance(8);
  const far = (0.7 * speed ** 2 * radius) / (9.81 * lever);
  assert.ok(Math.abs(placeOf(engine, "ball")[0] / far - 1) < 0.01, `${placeOf(engine, "ball")[0]} m instead of ${far} m`);
  assert.ok(!engine.moves());
});

test("something that never moves holds what is put on it, wherever it stands in the list", { skip: missing }, () => {
  const brick = { ...block("brick", 0, 0, [0.08, 0.08, 0.03]), role: "static" };
  const engine = engineOf([brick, block("a", 0.1, 0)]);
  engine.hold("a", [0, 0, 0.075], [1, 0, 0, 0]);
  engine.advance(0.5);
  engine.release();
  engine.advance(1);
  assert.ok(Math.abs(placeOf(engine, "a")[2] - 0.068) < 1e-4 && upright(engine, "a") > 0.9999);
});

test("in a crowd every thing goes its way as it does alone", { skip: missing }, () => {
  const falls = (/** @type {any[]} */ others) => {
    const engine = engineOf([{ ...block("a", 0, 0), pos: [0, 0, 0.1], angvel: [0, 1, 0] }, ...others]);
    engine.play();
    engine.advance(1.5);
    return placeOf(engine, "a");
  };
  const crowd = Array.from({ length: 6 }, (_, k) => [cup(`cup_${k}`, 0.1 * k - 0.2, 0.2), block(`b_${k}`, 0.1 * k - 0.2, 0.4), ball(`ball_${k}`, 0.1 * k - 0.2, 0.6, 0.01)]).flat();
  const [alone, among] = [falls([]), falls(crowd)];
  assert.ok(alone.every((x, k) => Math.abs(x - among[k]) < 1e-6), `${alone} ${among}`);
});

test("a ball falls into a cup and stays there, also when the cup stands on fewer feet", { skip: missing }, () => {
  for (const more of [[], [cup("other", 0.2, 0), cup("third", 0.4, 0), cup("fourth", 0.6, 0), cup("fifth", 0.8, 0)]]) {
    const engine = engineOf([cup("cup", 0, 0), { ...ball("ball", 0.004, 0, 0.012), pos: [0.004, 0, 0.12] }, ...more]);
    engine.play();
    engine.advance(3);
    const [x, y, z] = placeOf(engine, "ball");
    assert.ok(Math.hypot(x, y) < 0.02 && z > 0.01 && z < 0.03, `${x} ${y} ${z}`);
    assert.ok(upright(engine, "cup") > 0.999 && Math.hypot(...placeOf(engine, "cup").slice(0, 2)) < 5e-3);
  }
});

test("in stopped time what is let go falls to its place, and nothing else moves", { skip: missing }, () => {
  const engine = engineOf([...ROW, STICK], {}, WAY);
  engine.seek(1.1);
  const others = () => ["a", "b", "stick"].map((id) => placeOf(engine, id).map((x) => x.toFixed(9)));
  const before = others();
  const speeds = engine.save().places.a.slice(7, 13);
  engine.hold("c", [0.07, 0.1, 0.05], [1, 0, 0, 0]);
  engine.advance(1);
  assert.ok(Math.abs(placeOf(engine, "c")[1] - 0.1) < 1e-3);
  engine.release();
  engine.advance(1);
  assert.ok(Math.abs(placeOf(engine, "c")[2] - 0.038) < 1e-4);
  assert.deepEqual(others(), before);
  assert.ok(!engine.moves() && engine.sample === Math.round(1.1 * 480));
  assert.deepEqual(engine.save().places.a.slice(7, 13), speeds);
  engine.play();
  engine.advance(0.2);
  assert.notDeepEqual(others(), before);
});

test("back at the start one can put several things in their places before the clock runs", { skip: missing }, () => {
  const engine = engineOf([...ROW, STICK], {}, WAY);
  engine.seek(0.5);
  engine.seek(0);
  for (const [id, x] of [["a", 0.1], ["b", 0.15]]) {
    engine.hold(id, [x, 0.1, 0.045], [1, 0, 0, 0]);
    engine.advance(0.5);
    engine.release();
    engine.advance(0.5);
  }
  assert.equal(engine.sample, 0);
  assert.ok(Math.abs(placeOf(engine, "a")[0] - 0.1) < 1e-3 && Math.abs(placeOf(engine, "b")[2] - 0.038) < 1e-4);
});

test("what moves from the first moment on waits at the start, also when one comes back to it", { skip: missing }, () => {
  const rolls = { ...ball("ball", 0, 0, 0.02), linvel: [0.4, 0, 0], angvel: [0, 20, 0] };
  const box = { id: "box_1", kind: "box", size_m: [0.03, 0.03, 0.03], pos: [0, 0.2, 0.016], quat: [1, 0, 0, 0], like: "ball" };
  const engine = engineOf([rolls], { rests: false, pairs: { ball__support: [0.5, 0, 1e-3] } });
  engine.change({ ...NOTHING, added: [box] });
  engine.play();
  engine.advance(1);
  assert.ok(placeOf(engine, "ball")[0] > 0.1);
  engine.seek(0);
  engine.advance(1);
  assert.equal(engine.sample, 0);
  assert.equal(placeOf(engine, "ball")[0], 0);
  engine.play();
  engine.advance(1);
  assert.ok(placeOf(engine, "ball")[0] > 0.1, "and sets out with its speed when the clock does");
});

test("undo comes back to the place, the time and the changes", { skip: missing }, () => {
  const engine = engineOf([...ROW, STICK], {}, WAY);
  engine.seek(0.4);
  const before = placeOf(engine, "b");
  engine.remember();
  engine.change({ ...NOTHING, things: { b: { gone: true } } });
  engine.advance(0.3);
  assert.equal(engine.things.length, 3);
  engine.undo();
  assert.equal(engine.things.length, 4);
  assert.deepEqual(placeOf(engine, "b"), before);
  assert.equal(engine.sample, Math.round(0.4 * 480));
});

test("what is kept goes on in another page as it would have here", { skip: missing }, () => {
  const [here, there] = [engineOf([...ROW, STICK], {}, WAY), engineOf([...ROW, STICK], {}, WAY)];
  assert.equal(here.keep(), null);
  here.change({ ...NOTHING, numbers: { "/pairs/block__support:friction": 0.5 }, things: { a: { scale: 1.2 } } });
  here.play();
  here.advance(0.7);
  here.hold("c", [0.1, 0.05, 0.1], [1, 0, 0, 0]);
  here.advance(0.2);
  here.release([0.2, 0, 0]);
  const from = here.sample;
  there.resume(JSON.parse(JSON.stringify(here.keep())));
  assert.ok(!there.moves() && there.sample === from && there.touched);
  there.play();
  for (const engine of [here, there]) engine.advance(1);
  assert.equal(here.sample, there.sample);
  for (const id of ["a", "b", "c"]) assert.deepEqual(placeOf(there, id), placeOf(here, id));
  assert.equal(there.changes.things.a.scale, 1.2);
});

test("what was changed while time stood still is there again when one comes back to that time", { skip: missing }, () => {
  const engine = engineOf([...ROW, STICK], {}, WAY);
  const box = { id: "box_1", kind: "box", size_m: [0.03, 0.03, 0.03], pos: [0.2, 0, 0.03], quat: [1, 0, 0, 0], like: "a" };
  engine.seek(1.234);
  engine.change({ ...NOTHING, added: [box] });
  engine.seek(0.5);
  assert.ok(!engine.changes.added.length && !engine.touched);
  engine.seek(1.5);
  assert.ok(engine.changes.added.length && engine.touched);
  engine.seek(1.234);
  assert.ok(engine.changes.added.length, "at that very moment as well");
});

test("at the end there is nothing to stop: what one changes there goes its way at once", { skip: missing }, () => {
  const engine = engineOf([...ROW, STICK], {}, WAY);
  const box = { id: "box_1", kind: "box", size_m: [0.03, 0.03, 0.03], pos: [0.2, 0, 0.1], quat: [1, 0, 0, 0], like: "a" };
  for (const way of [[2], [2, 2], [2, 0, 2], [0.7, 2]]) {
    const other = engineOf([...ROW, STICK], {}, WAY);
    for (const to of way) other.seek(to);
    assert.ok(other.asleep && !other.moves(), `at the end after ${way}`);
  }
  engine.seek(1);
  assert.ok(engine.stopped, "elsewhere time stands still");
  engine.seek(2);
  engine.change({ ...NOTHING, added: [box] });
  engine.advance(0.05);
  assert.ok(engine.moves() && !engine.plays() && engine.over(), "it falls, and Play begins anew whether it lies already or not");
  engine.advance(2);
  const lies = () => Math.abs(placeOf(engine, "box_1")[2] - 0.015) < 1e-4 && !engine.moves();
  assert.ok(lies() && engine.sample > 2 * 480, "what falls then takes longer than the film");
  engine.seek(0);
  engine.seek(2);
  assert.ok(lies(), "and the end of the line is where it lies");
  engine.pause();
  engine.change({ ...NOTHING, added: [box, { ...box, id: "box_2", pos: [0.3, 0, 0.1] }] });
  engine.seek(2);
  assert.ok(lies() && Math.abs(placeOf(engine, "box_2")[2] - 0.015) < 1e-4, "also of what somebody put in after they had stopped the time there");
});

test("what still falls in stopped time falls as everything else as soon as time goes on", { skip: missing }, () => {
  const engine = engineOf([...ROW, STICK], {}, WAY);
  engine.seek(1);
  engine.hold("a", [0, 0.2, 0.3], [1, 0, 0, 0]);
  engine.advance(1);
  engine.release();
  engine.advance(0.1);
  assert.ok(engine.falling === "a" && placeOf(engine, "a")[2] > 0.2);
  engine.play();
  assert.ok(engine.falling === null && engine.free.places.a[2] > 0.2, "and the exact run begins here, not where it lay before");
  engine.advance(3);
  assert.ok(!engine.moves() && placeOf(engine, "a")[2] < 0.05);
});

test("before the first moment that was kept there is none, so one goes back to that", { skip: missing }, () => {
  const engine = engineOf([...ROW, STICK], {}, WAY);
  engine.play();
  engine.advance(0.5);
  engine.hold("c", [0.07, 0.1, 0.05], [1, 0, 0, 0]);
  engine.release();
  const [kept, begun] = [engine.keep(), engine.sample];
  const other = engineOf([...ROW, STICK], {}, WAY);
  other.resume(kept);
  other.play();
  other.advance(3);
  assert.ok(!other.moves());
  other.seek(0);
  assert.equal(other.sample, begun);
  other.play();
  assert.ok(other.plays(), "Play begins anew there, also at the end");
});

test("a thing that grows stays on the table", { skip: missing }, () => {
  const engine = engineOf([block("a", 0, 0)]);
  engine.change({ ...NOTHING, things: { a: { scale: 1.5 } } });
  assert.ok(Math.abs(placeOf(engine, "a")[2] - 1.5 * 0.038) < 1e-9);
  assert.ok(Math.abs(engine.model.body_mass[1] / block("a", 0, 0).mass - 1.5 ** 3) < 1e-9);
  engine.advance(1);
  assert.ok(upright(engine, "a") > 0.9999);
});

test("what is added falls, and touches as the thing that it is like", { skip: missing }, () => {
  const engine = engineOf([block("a", 0, 0)]);
  const ball = { id: "ball", kind: "ball", size_m: [0.015], pos: [0.1, 0, 0.05], quat: [1, 0, 0, 0], like: "a" };
  engine.change({ ...NOTHING, added: [ball] });
  engine.advance(1);
  assert.ok(Math.abs(placeOf(engine, "ball")[2] - 0.015) < 1e-4);
  assert.ok(engine.model.pair_friction.includes(0.25));
});

test("what is added does not come into another thing: it goes to the first free place", { skip: missing }, () => {
  const engine = engineOf(ROW);
  const box = { id: "box_1", kind: "box", size_m: [0.03, 0.03, 0.03], pos: [0.035, 0, 0.03], quat: [1, 0, 0, 0], like: "a" };
  const [inB, free, further] = [[0.035, 0.01, 0.016], [0.035, 0.06, 0.016], [0.035, 0.12, 0.016]].map((pos) => [...pos, 1, 0, 0, 0]);
  engine.change({ ...NOTHING, added: [box] }, { box_1: [inB, free, further] });
  assert.deepEqual(placeOf(engine, "box_1"), free);
  engine.change({ ...NOTHING, added: [box, { ...box, id: "box_2", pos: [0.2, 0, 0.03] }] }, { box_2: [further] });
  assert.deepEqual(placeOf(engine, "box_2").slice(0, 3), [0.2, 0, 0.03], "where it was put there is room");
});

test("to take a thing asks for no new model, and what is warmed up is as before", { skip: missing }, () => {
  const wall = [[0.1, -1, 0], [0.1, 1, 0], [0.13, -1, 0], [0.13, 1, 0], [0.1, -1, 1], [0.1, 1, 1], [0.13, -1, 1], [0.13, 1, 1]];
  const engine = engineOf([...ROW, STICK], { room: { things: [{ id: "wall", solid: wall }] } }, WAY);
  const [model, before] = [engine.model, engine.save()];
  engine.warm();
  assert.deepEqual(engine.save(), before);
  engine.hold("a", [0, 0.1, 0.05], [1, 0, 0, 0]);
  engine.advance(0.1);
  assert.equal(engine.model, model);
  assert.ok(engine.touched);
});

test("other numbers need no new model, and everything moves as in a new one", { skip: missing }, () => {
  const changes = { ...NOTHING, numbers: { "/pairs/block__support:friction": 0.6, "/pairs/ball__support:rolling": 2e-3 }, things: { a: { mass_kg: 0.05 }, ball: { mass_kg: 0.2 } } };
  const things = [...ROW, { ...ball("ball", 0.2, 0.1, 0.02), linvel: [0.3, 0, 0], angvel: [0, 15, 0] }, STICK];
  const [same, made] = [engineOf(things, {}, WAY), engineOf(things, {}, WAY)];
  const { model } = same;
  same.change(changes);
  made.begin(changes);
  assert.equal(same.model, model);
  assert.deepEqual(same.model.body_mass, made.model.body_mass);
  for (const engine of [same, made]) {
    engine.play();
    engine.advance(2);
  }
  for (const id of ["a", "c", "ball"]) {
    const [one, other] = [placeOf(same, id), placeOf(made, id)];
    assert.ok(one.every((x, k) => Math.abs(x - other[k]) < 1e-6), `${id}: ${one} ${other}`);
  }
  assert.ok(placeOf(same, "ball")[0] - 0.2 < 0.7 * 0.3 ** 2 * 0.02 / (9.81 * 2e-3) + 1e-3);
});

test("something round that somebody puts in comes to rest, also where nothing rolls", { skip: missing }, () => {
  const engine = engineOf([block("a", 0, 0)]);
  engine.change({ ...NOTHING, added: [{ id: "ball_1", kind: "ball", size_m: [0.01], pos: [0.1, 0, 0.01], quat: [1, 0, 0, 0], like: "a" }] });
  engine.data.qvel.set([0.2, 0, 0, 0, 20, 0], 6);
  engine.play();
  engine.advance(6);
  const far = (0.7 * 0.2 ** 2 * 0.01) / (9.81 * 5e-4);
  assert.ok(!engine.moves() && Math.abs(placeOf(engine, "ball_1")[0] - 0.1 - far) < 2e-3, `${placeOf(engine, "ball_1")[0]} ${far}`);
});

test("whatever one adds stands or lies on the table, as large as suits the others", { skip: missing }, () => {
  const scene = [cup("cup", 0, 0), block("a", 0.2, 0, [0.03, 0.03, 0.05])];
  const engine = engineOf(scene);
  const places = [{ x: 0, y: 0 }, { x: 0.05, y: 0.25 }];
  for (const what of ["box", "ball", "can", "plank"]) {
    const thing = added(what, engine.world, NOTHING, [{ x: 0, y: 0, wide: 0.08 }], places);
    assert.deepEqual([thing.id, thing.pos[0]], [`${what}_1`, 0.05]);
    engine.change({ ...NOTHING, added: [thing] });
    engine.advance(1);
    const [, , z] = placeOf(engine, thing.id);
    assert.ok(z > 0.003 && z < 0.06 && upright(engine, thing.id) > 0.99, `${what} at ${z}`);
    const own = Math.max(...bodies(engine.world, engine.changes).find(({ id }) => id === thing.id).shapes[0].size);
    assert.ok(own > 0.01 && own < 0.2, `${what} is ${own} m large`);
  }
});

test("a number for rolling belongs to what can roll", () => {
  const its = world([ball("ball", 0, 0, 0.03)]);
  const can = (/** @type {import("../../../src/real2sim/dashboard/web/stage/model.js").New} */ what) => {
    const one = added(what, its, NOTHING, [], [{ x: 0.1, y: 0 }]);
    return rolls(bodies(its, { ...NOTHING, added: [one] }).find(({ id }) => id === one.id));
  };
  assert.deepEqual(["box", "plank", "ball", "can"].map(can), [false, false, true, true]);
  assert.ok(rolls(cup("cup", 0, 0)), "a cup lies on its side as well");
});

test("what one adds comes where nothing hides it", () => {
  const [behind, before] = [{ x: 0, y: 0.2 }, { x: 0, y: -0.2 }];
  const world = { things: ROW, engine: {} };
  const asked = [];
  const clear = (at, wide, high) => asked.push([wide, high]) && at === before;
  const thing = added("box", world, NOTHING, [], [behind, before], clear);
  assert.deepEqual(thing.pos.slice(0, 2), [0, -0.2]);
  assert.ok(asked.every(([wide, high]) => wide > 0.01 && high > 0.01));
  assert.deepEqual(added("box", world, NOTHING, [], [behind, before], () => false).pos.slice(0, 2), [0, 0.2]);
});

test("the course from a start is the one that was seen", { skip: missing }, () => {
  const engine = engineOf([...ROW, STICK], {}, WAY);
  engine.play();
  engine.advance(1.25);
  const start = engine.start();
  const seen = placeOf(engine, "c");
  const { ids, poses, count } = engine.course(JSON.parse(JSON.stringify(start)), 1 / 48, 61);
  const at = 7 * (ids.length * (count - 1) + ids.indexOf("c"));
  assert.deepEqual(Array.from(poses.slice(at, at + 7)), Array.from(new Float32Array(seen)));
  assert.deepEqual(placeOf(engine, "c"), seen);
});

test("what stands around holds what one puts on it, but is not there before somebody touches anything", { skip: missing }, () => {
  const corners = [-1, 1].flatMap((x) => [-1, 1].flatMap((y) => [0, 0.04].map((z) => [0.2 + 0.05 * x, 0.05 * y, z])));
  const engine = engineOf([block("a", 0.2, 0)], { room: { things: [{ id: "stand", solid: corners }, { id: "paper", solid: null }] } });
  const high = () => placeOf(engine, "a")[2];
  engine.play();
  engine.advance(0.5);
  assert.ok(Math.abs(high() - 0.038) < 1e-6, "in the film's own scene it stands in the middle of it");
  engine.seek(0);
  engine.hold("a", [0.2, 0, 0.04 + 0.038 + 0.004], [1, 0, 0, 0]);
  engine.advance(0.5);
  engine.release();
  engine.advance(1);
  assert.ok(Math.abs(high() - 0.078) < 1e-4);
  engine.remember();
  engine.begin(NOTHING);
  engine.advance(0.5);
  assert.ok(Math.abs(high() - 0.038) < 1e-6);
  engine.undo();
  engine.advance(0.5);
  assert.ok(Math.abs(high() - 0.078) < 1e-4);
});
