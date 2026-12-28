import assert from "node:assert/strict";
import { test } from "node:test";
import { onLine } from "../../../src/real2sim/dashboard/web/stage/moments.js";

test("a moment stands where the played film shows it, also when the film was cut out of a longer one", () => {
  const film = { t0: 5, fps: 30, frames: 60 };
  const moments = [{ id: "touches", t: 5.5 }, { id: "rests", t: 6.9 }];
  assert.deepEqual(onLine({ film, moments }).map(({ id, t }) => [id, Number(t.toFixed(6))]), [["touches", 0.5], ["rests", 1.9]]);
  assert.equal(moments[0].t, 5.5);
});

test("what happened before or after the played film has no place on its line", () => {
  const moments = [{ id: "begins", t: 4.9 }, { id: "touches", t: 5 }, { id: "rests", t: 7 }, { id: "gone", t: 7.1 }];
  assert.deepEqual(onLine({ film: { t0: 5, fps: 30, frames: 60 }, moments }).map(({ id }) => id), ["touches", "rests"]);
});
