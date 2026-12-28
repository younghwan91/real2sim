// The live run of a scene without a page: node course.js FOLDER prints where everything is at every sample of the scene's clock.
// FOLDER holds world.json and drivers.json as the server hands them out.

import { readFileSync } from "node:fs";
import { join } from "node:path";
import { Engine } from "../../../src/real2sim/dashboard/web/stage/engine.js";
import { mujoco } from "./table.js";

const read = (name) => JSON.parse(readFileSync(join(process.argv[2], name), "utf8"));
const world = read("world.json");
const engine = new Engine(mujoco, world, read("drivers.json"));
const { hz } = world.engine;
const count = Math.round(world.seconds * hz) + 1;
const { ids, poses } = engine.course(engine.start(), 1 / hz, count);
process.stdout.write(JSON.stringify({ ids, count, poses: Array.from(poses) }));
