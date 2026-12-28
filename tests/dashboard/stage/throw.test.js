import assert from "node:assert/strict";
import { test } from "node:test";
import { thrown } from "../../../src/real2sim/dashboard/web/stage/throw.js";

/** Places of a hand that moves with `speed` (m/s) along x, one every 16 ms, up to now = 0. */
const moving = (speed, count = 12) => Array.from({ length: count }, (_, k) => ({ at: 16 * (k - count + 1), pos: [speed * 0.016 * (k - count + 1), 0, 0] }));

test("a hand at rest that trembles by 2 mm throws nothing", () => {
  const trembling = moving(0).map((been, k) => ({ ...been, pos: [k % 2 ? 0.002 : 0, 0, 0] }));
  assert.deepEqual(thrown(trembling, 5), [0, 0, 0]);
});

test("neither does a slow push, nor a fast one that had ended", () => {
  assert.deepEqual(thrown(moving(0.3), 0), [0, 0, 0]);
  assert.deepEqual(thrown(moving(1), 200), [0, 0, 0]);
});

test("a real throw flies on, but no faster than 1.2 m/s", () => {
  assert.ok(Math.abs(thrown(moving(0.8), 0)[0] - 0.8) < 0.1);
  assert.ok(Math.abs(thrown(moving(5), 0)[0] - 1.2) < 1e-9);
});
