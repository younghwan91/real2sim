import assert from "node:assert/strict";
import { test } from "node:test";
import { Pace } from "../../../src/real2sim/dashboard/web/stage/pace.js";

/** Lets `count` turns of `ms` go by. */
function turns(pace, count, ms, moves = true) {
  for (let k = 0; k < count; k++) pace.turn((pace.clock = (pace.clock ?? 0) + ms), moves);
}

test("a fast computer always gets the sharp picture", () => {
  const set = [];
  turns(new Pace((share) => set.push(share)), 500, 17);
  assert.deepEqual(set, []);
});

test("a slow one gets coarser pictures while things move, and a sharp one when they stand still", () => {
  const set = [];
  const pace = new Pace((share) => set.push(share));
  turns(pace, 40, 90);
  assert.ok(set.length >= 2 && set.at(-1) === 0.4, String(set));
  turns(pace, 3, 90, false);
  assert.equal(set.at(-1), 1);
  turns(pace, 2, 90);
  assert.equal(set.at(-1), 0.4);
});

test("one slow picture means nothing", () => {
  const set = [];
  const pace = new Pace((share) => set.push(share));
  turns(pace, 100, 17);
  turns(pace, 1, 90);
  turns(pace, 100, 17);
  assert.deepEqual(set, []);
});
