import assert from "node:assert/strict";
import { test } from "node:test";
import { Ground } from "../../../src/real2sim/dashboard/web/stage/ground.js";
import { foot, lowest } from "../../../src/real2sim/dashboard/web/stage/model.js";
import { block } from "./table.js";

/** A step 4 cm high from x = 0.1 to 0.2. */
const STEP = {
  corners: [0.1, -0.1, 0.04, 0.2, -0.1, 0.04, 0.2, 0.1, 0.04, 0.1, 0.1, 0.04],
  index: [0, 1, 2, 0, 2, 3],
};
const EYE = { x: -0.3, y: 0, z: 0.3 };
/** The line of sight from there through a place. */
const through = (x, z) => {
  const [dx, dz] = [x - EYE.x, z - EYE.z];
  const far = Math.hypot(dx, dz);
  return { x: dx / far, y: 0, z: dz / far };
};
const NOWHERE = { x: 0, y: 0, z: 0 };

test("the map knows the table, the step and what lies outside", () => {
  const ground = new Ground([STEP]);
  assert.ok(Math.abs(ground.at(0.15, 0) - 0.04) < 1e-6);
  assert.equal(ground.at(0.05, 0), 0);
  assert.equal(ground.at(5, 5), 0);
  assert.equal(new Ground([]).at(0.1, 0.1), 0);
});

test("a pointer that goes away from the eye brings a thing to the step, up in front of it, and over it", () => {
  const ground = new Ground([STEP]);
  const at = (x, z) => ground.meets(EYE, through(x, z), 0.01, NOWHERE, [], 2);
  const near = at(0, 0.01);
  assert.ok(Math.abs(near.x) < 1e-3 && Math.abs(near.z - 0.01) < 1e-3);
  const climbing = at(0.099, 0.03);
  assert.ok(Math.abs(climbing.x - 0.099) < 2e-3 && Math.abs(climbing.z - 0.03) < 2e-3);
  const over = at(0.15, 0.05);
  assert.ok(Math.abs(over.x - 0.15) < 2e-3 && Math.abs(over.z - 0.05) < 1e-3);
});

test("a wide thing goes up before its middle is there", () => {
  const ground = new Ground([STEP]);
  const lying = foot(block("a", 0, 0), [Math.SQRT1_2, 0, Math.SQRT1_2, 0]);
  assert.equal(ground.under(0.05, 0, lying), 0);
  assert.ok(ground.under(0.07, 0, lying) > 0.039);
});

test("a pointer at the sky brings a thing no farther than one can see", () => {
  const { x } = new Ground([STEP]).meets(EYE, { x: 1, y: 0, z: 0.1 }, 0.01, NOWHERE, [], 0.8);
  assert.ok(Math.abs(x - 0.5) < 1e-9);
});

test("the lowest point of a thing, whichever way it is turned", () => {
  const its = block("a", 0, 0);
  assert.ok(Math.abs(lowest(its, [1, 0, 0, 0]) + 0.038) < 1e-9);
  assert.ok(Math.abs(lowest(its, [Math.SQRT1_2, 0, Math.SQRT1_2, 0]) + 0.007) < 1e-9);
  const can = { ...its, shapes: [{ kind: "cylinder", size: [0.03, 0.05, 0], pos: [0, 0, 0], quat: [1, 0, 0, 0] }] };
  assert.ok(Math.abs(lowest(can, [Math.SQRT1_2, Math.SQRT1_2, 0, 0]) + 0.03) < 2e-4);
  const ball = { ...its, shapes: [{ kind: "sphere", size: [0.02, 0, 0], pos: [0, 0, 0.01], quat: [1, 0, 0, 0] }] };
  assert.ok(Math.abs(lowest(ball, [0, 1, 0, 0]) + 0.03) < 1e-9);
});

test("a hand brings nothing behind a wall, whichever way it stands", () => {
  const [sine, cosine] = [Math.sin(0.3), Math.cos(0.3)];
  const ground = new Ground([], [{ normal: { x: sine, y: -cosine, z: 0 }, point: { x: 0, y: 0.8, z: 0 } }]);
  const foot = [[-0.02, 0], [0.02, 0], [0, -0.03], [0, 0.03]];
  assert.deepEqual(ground.before(0.1, 0.5, foot), [0.1, 0.5]);
  const [x, y] = ground.before(0.1, 1.5, foot);
  const near = Math.min(...foot.map(([dx, dy]) => (x + dx) * sine - (y + dy - 0.8) * cosine));
  assert.ok(Math.abs(near - 2e-3) < 1e-9, `${near} m`);
});
