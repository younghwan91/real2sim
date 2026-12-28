import assert from "node:assert/strict";
import { test } from "node:test";
import { NOTHING } from "../../../src/real2sim/dashboard/web/stage/model.js";
import { block, engineOf, missing, placeOf, upright } from "./table.js";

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
  const engine = engineOf([block("a", 0, 0)], { room: { things: [{ id: "stand", solid: corners }, { id: "paper", solid: null }] } });
  assert.equal(engine.model.nbody, 2);
  engine.hold("a", [0.2, 0, 0.04 + 0.038 + 0.004], [1, 0, 0, 0]);
  engine.advance(0.5);
  engine.release();
  engine.advance(1);
  assert.equal(engine.model.nbody, 3);
  assert.ok(Math.abs(placeOf(engine, "a")[2] - 0.078) < 1e-4);
  engine.remember();
  engine.begin(NOTHING);
  assert.equal(engine.model.nbody, 2);
  engine.undo();
  assert.equal(engine.model.nbody, 3);
});
