import assert from "node:assert/strict";
import { test } from "node:test";
import { Motion } from "../../../src/real2sim/dashboard/web/views/lab/motion.js";

const UPRIGHT = [1, 0, 0, 0];

/** A stick that always moves, and a ball that rolls from the third sample to the sixth of ten. */
function run() {
  const poses = [];
  for (let k = 0; k < 10; k++) poses.push(0.1 * k, 0, 0, ...UPRIGHT, 0, 0.1 * Math.min(3, Math.max(0, k - 3)), 0, ...UPRIGHT);
  return new Motion({ things: ["stick", "ball"], t0: 5, step: 0.5 }, new Float32Array(poses));
}

const near = (/** @type {number[]} */ one, /** @type {number[]} */ other) => one.forEach((x, k) => assert.ok(Math.abs(x - other[k]) < 1e-6, `${one}`));

test("between two samples a thing is between their places, and before the first and after the last it stays", () => {
  near([...run().at(7.25).poses.slice(7, 10)], [0, 0.15, 0]);
  near([...run().at(0).poses.slice(0, 3)], [0, 0, 0]);
  near([...run().at(99).poses.slice(7, 10)], [0, 0.3, 0]);
});

test("things move from when the first leaves its place to when the last has come to its own", () => {
  near(run().moves(["ball"]), [6.5, 8]);
  near(run().moves(["stick", "ball"]), [5, 9.5]);
  near(run().moves(["nobody"]), [5, 9.5]);
});
