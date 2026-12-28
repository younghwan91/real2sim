import assert from "node:assert/strict";
import { test } from "node:test";
import { apart, asked, taken } from "../../../src/real2sim/dashboard/web/stage/exact.js";
import { NOTHING } from "../../../src/real2sim/dashboard/web/stage/model.js";
import { block, engineOf, missing, world } from "./table.js";

const THINGS = [block("a", 0, 0), block("b", 0.05, 0)];
const BALL = { id: "ball_1", kind: "ball", size_m: [0.01], pos: [0.1, 0, 0.05], quat: [1, 0, 0, 0], like: "a" };

test("the scene as it was asks for no change", { skip: missing }, () => {
  const engine = engineOf(THINGS);
  engine.play();
  engine.advance(0.5);
  const start = engine.start();
  assert.deepEqual(asked(start, world(THINGS), 2), {});
  const again = taken({}, start, world(THINGS));
  assert.equal(again.at, 0);
  assert.deepEqual(again.things.b.pos, THINGS[1].pos);
});

test("a changed scene names every place and speed, and comes back as the same course", { skip: missing }, () => {
  const engine = engineOf(THINGS);
  engine.play();
  engine.advance(0.25);
  engine.change({ numbers: { "/pairs/block__support:friction": 0.4 }, things: { a: { gone: true }, b: { scale: 1.5, mass_kg: 0.02 }, ball_1: { scale: 2 } }, added: [BALL] });
  engine.advance(0.1);
  const start = engine.start();
  const changes = asked(start, world(THINGS), 2);
  assert.deepEqual(changes.things.a, { gone: true });
  assert.deepEqual(Object.keys(changes.things.b).sort(), ["angvel", "linvel", "mass_kg", "pos", "quat", "scale"]);
  assert.deepEqual(changes.added[0].size_m, [0.02]);
  assert.ok(Math.abs(changes.at - 0.25) < 1e-9);

  const again = taken(JSON.parse(JSON.stringify(changes)), start, world(THINGS));
  const [seen, same] = [engine.course(start, 1 / 48, 49), engine.course(again, 1 / 48, 49)];
  assert.deepEqual(same.ids, seen.ids);
  assert.ok(apart(seen, same)[0].far < 1e-6, String(apart(seen, same)[0].far));
});

test("what the server leaves out is where the film has it", () => {
  const start = { changes: NOTHING, touched: true, at: 0, things: {} };
  const { things } = taken({ things: { a: { pos: [1, 2, 3] } } }, start, world(THINGS));
  assert.deepEqual(things.a, { pos: [1, 2, 3], quat: [1, 0, 0, 0], linvel: [0, 0, 0], angvel: [0, 0, 0] });
  assert.deepEqual(things.b.pos, THINGS[1].pos);
});
