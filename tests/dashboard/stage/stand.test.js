import assert from "node:assert/strict";
import { test } from "node:test";
import { Ground } from "../../../src/real2sim/dashboard/web/stage/ground.js";
import { places, stood } from "../../../src/real2sim/dashboard/web/stage/stand.js";
import { fromVector, turned } from "../../../src/real2sim/dashboard/web/stage/turns.js";
import { block, engineOf, missing, placeOf, upright } from "./table.js";

const ROW = ["a", "b", "c", "d"].map((id, k) => block(id, 0.035 * k, 0));
const STICK = { ...block("stick", -0.1, 0, [0.006, 0.05, 0.006]), role: "driver", surface: "stick", pos: [-0.1, 0, 0.06] };
const WAY = { stick: { t: [0, 2], pos: [[-0.1, 0, 0.06], [0.1, 0, 0.06]], quat: [[1, 0, 0, 0], [1, 0, 0, 0]] } };
const LEVEL = new Ground([]);
const up = (engine, id, thing = ROW[0], ground = LEVEL) => {
  const now = placeOf(engine, id);
  return places(thing, now.slice(0, 2), stood(now.slice(3), thing.quat), ground);
};

/** The row has been knocked over and lies one on the other. */
function fallen() {
  const engine = engineOf([...ROW, STICK], {}, WAY);
  engine.play();
  engine.advance(2);
  assert.ok(ROW.every(({ id }) => upright(engine, id) < 0.5));
  return engine;
}

test("upright again it looks the way in which it lay", () => {
  const lying = fromVector([Math.PI / 2, 0, 0]);
  const now = stood(lying, [1, 0, 0, 0]);
  assert.ok(Math.abs(turned(now, [0, 0, 1])[2] - 1) < 1e-9);
  assert.deepEqual(stood([1, 0, 0, 0], [1, 0, 0, 0]).map(Math.abs), [1, 0, 0, 0]);
});

test("the nearest places come first, none of them half over an edge", () => {
  const step = new Ground([{ corners: [0.02, -0.1, 0.04, 0.2, -0.1, 0.04, 0.2, 0.1, 0.04, 0.02, 0.1, 0.04], index: [0, 1, 2, 0, 2, 3] }]);
  const all = places(ROW[0], [0, 0], [1, 0, 0, 0], step);
  const far = all.map(([x, y]) => Math.hypot(x, y));
  assert.ok(far.every((one, k) => k === 0 || one > far[k - 1] - 1e-9));
  assert.ok(all.length > 50 && all.every(([x]) => x < 0.0135 || x > 0.0265), "7 mm to each side, on the table or on the step");
});

test("a thing that lies among others stands up at once, beside them", { skip: missing }, () => {
  for (const paused of [false, true]) {
    for (const { id } of ROW) {
      const engine = fallen();
      if (paused) engine.seek(1.9); // at the end nothing would be stopped
      const others = ROW.filter((one) => one.id !== id).map((one) => [one.id, placeOf(engine, one.id)]);
      const lay = placeOf(engine, id);
      assert.equal(engine.place(id, up(engine, id)), true);
      assert.ok(upright(engine, id) > 0.999, "at once, however slow the pictures come");
      for (let k = 0; k < 40; k++) engine.advance(1 / 20);
      assert.ok(upright(engine, id) > 0.999, `${id} still stands`);
      const stands = placeOf(engine, id);
      assert.ok(Math.hypot(stands[0] - lay[0], stands[1] - lay[1]) < 0.09 && Math.abs(stands[2] - 0.038) < 5e-4);
      for (const [other, before] of others) if (paused) assert.deepEqual(placeOf(engine, other), before);
      engine.undo();
      assert.deepEqual(placeOf(engine, id), lay);
    }
  }
});

test("where there is no room everything stays as it is", { skip: missing }, () => {
  const engine = fallen();
  const before = ROW.map(({ id }) => placeOf(engine, id));
  const there = placeOf(engine, "b");
  assert.equal(engine.place("c", [[there[0], there[1], 0.0381, 1, 0, 0, 0]]), false);
  assert.deepEqual(ROW.map(({ id }) => placeOf(engine, id)), before);
  assert.equal(engine.done.length, 0);
});
