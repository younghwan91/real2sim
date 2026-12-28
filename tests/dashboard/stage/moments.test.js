import assert from "node:assert/strict";
import { test } from "node:test";
import { onClock, onLine } from "../../../src/real2sim/dashboard/web/stage/moments.js";

test("a moment stands where what is played shows it, also when that begins long after the video", () => {
  const moments = [{ id: "touches", t: 5.5 }, { id: "rests", t: 6.9 }];
  assert.deepEqual(onLine(moments, 5, 2).map(({ id, t }) => [id, Number(t.toFixed(6))]), [["touches", 0.5], ["rests", 1.9]]);
  assert.equal(moments[0].t, 5.5);
});

test("what happened before or after it has no place on its line", () => {
  const moments = [{ id: "begins", t: 4.9 }, { id: "touches", t: 5 }, { id: "rests", t: 7 }, { id: "gone", t: 7.1 }];
  assert.deepEqual(onLine(moments, 5, 2).map(({ id }) => id), ["touches", "rests"]);
});

test("a time is said on the clock below the film, which begins with it, and nothing else is changed", () => {
  const film = { t0: 2.8 };
  assert.equal(Number(onClock(6.1, "s", film).toFixed(6)), 3.3);
  assert.equal(onClock(0.27, "m", film), 0.27);
  assert.equal(onClock(null, "s", film), null);
});
