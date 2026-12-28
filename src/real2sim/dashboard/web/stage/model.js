// The scene as MuJoCo's own text, with the changes that were made on the page. How shapes, planes and contact pairs come about is the
// rule of `Simulator._compile` in engines/mujoco; without changes it compiles to the adapter's very model.

import { after, turned } from "./turns.js";

/** @typedef {{kind: string, pos: number[], quat: number[], size: number[], rounding?: number, vertices?: number[][], faces?: number[][]}} Shape */
/** @typedef {{id: string, role: string, surface: string, pos: number[], quat: number[], linvel: number[], angvel: number[], mass: number, density: number,
 *   inertia: number[], centre: {pos: number[], quat: number[]}, shapes: Shape[]}} Body */
/** @typedef {{scale?: number, mass_kg?: number, gone?: boolean}} Change */
/** @typedef {{id: string, kind: "box" | "ball", size_m: number[], pos: number[], quat: number[], like: string}} Added `like` names a thing of the
 *   scene: this one touches others as that one does, and is as heavy for its size */
/** What the page changes in a scene, in the words of `POST tries`; where things are is not in it. @typedef {{numbers: Record<string, number>,
 *   things: Record<string, Change>, added: Added[]}} Changes */

export const NOTHING = /** @type {Changes} */ ({ numbers: {}, things: {}, added: [] });
const GUESS = [0.3, 0]; // friction and restitution of two surfaces of which the scene knows nothing

/** What is drawn together with what an engine is told of it: the world of a scene that somebody can move things in.
 * @param {any} world world.json @param {any} engine engine.json */
export const withEngine = (world, engine) => ({
  ...world,
  ...engine,
  things: world.things.map((/** @type {{id: string}} */ thing) => ({ ...thing, ...engine.things[thing.id] })),
});

/** Everything that is there after the changes. @param {any} world as `withEngine` makes it @param {Changes} changes @returns {Body[]} */
export function bodies(world, changes) {
  const added = changes.added.map((thing) => made(thing, world.things.find((/** @type {Body} */ { id }) => id === thing.like)));
  return [...world.things, ...added].filter(({ id }) => !changes.things[id]?.gone).map((thing) => changed(thing, changes.things[thing.id] ?? {}));
}

/** @param {Body} thing @param {Change} change @returns {Body} */
function changed(thing, { scale = 1, mass_kg }) {
  if (scale === 1 && mass_kg === undefined) return thing;
  const mass = mass_kg ?? thing.mass * scale ** 3;
  const times = (/** @type {number[]} */ numbers) => numbers.map((x) => x * scale);
  return {
    ...thing,
    mass,
    inertia: thing.inertia.map((x) => (x * scale ** 2 * mass) / thing.mass),
    centre: { ...thing.centre, pos: times(thing.centre.pos) },
    shapes: thing.shapes.map((shape) => ({
      ...shape,
      pos: times(shape.pos),
      size: times(shape.size),
      rounding: (shape.rounding ?? 0) * scale,
      vertices: shape.vertices?.map(times),
    })),
  };
}

/** @param {Added} thing @param {Body} like @returns {Body} */
function made({ id, kind, size_m, pos, quat }, { surface, density }) {
  const here = { pos: [0, 0, 0], quat: [1, 0, 0, 0] };
  const rest = { id, role: "dynamic", surface, density, pos, quat, linvel: [0, 0, 0], angvel: [0, 0, 0], centre: here };
  if (kind === "ball") {
    const [radius] = size_m;
    const mass = density * (4 / 3) * Math.PI * radius ** 3;
    return { ...rest, mass, inertia: [1, 1, 1].map((x) => x * 0.4 * mass * radius ** 2), shapes: [{ kind: "sphere", size: [radius, 0, 0], ...here }] };
  }
  const [a, b, c] = size_m;
  const mass = density * a * b * c;
  const inertia = [b * b + c * c, a * a + c * c, a * a + b * b].map((x) => (mass * x) / 12);
  return { ...rest, mass, inertia, shapes: [{ kind: "box", size: size_m.map((x) => x / 2), rounding: Math.min(1e-3, 0.05 * Math.min(a, b, c)), ...here }] };
}

/** Something new, of a size that suits the things of the scene, a little above a free place. @param {"box" | "ball" | "plank"} kind @param {any} world
 * @param {Changes} changes @param {{x: number, y: number, wide: number}[]} taken where things are now, and how wide they are
 * @param {{x: number, y: number}[]} places the best one first @returns {Added} */
export function added(kind, world, changes, taken, places) {
  const own = world.things.filter((/** @type {Body} */ { role }) => role === "dynamic");
  const thick = own.map((/** @type {Body} */ { shapes }) => middling(shapes[0])).sort((/** @type {number} */ a, /** @type {number} */ b) => a - b)[own.length >> 1];
  const [a, b, c] = { box: [1.3, 1.3, 1.3], plank: [5, 1.3, 0.25], ball: [0.65, 0.65, 0.65] }[kind].map((share) => share * thick);
  const wide = kind === "ball" ? a : Math.hypot(a, b) / 2;
  const room = (/** @type {{x: number, y: number}} */ at) => Math.min(...taken.map((other) => Math.hypot(at.x - other.x, at.y - other.y) - wide - other.wide / 2));
  const { x, y } = places.find((at) => room(at) > 0) ?? places.reduce((best, at) => (room(at) > room(best) ? at : best));
  const number = 1 + Math.max(0, ...changes.added.filter(({ id }) => id.startsWith(kind)).map(({ id }) => Number(id.split("_")[1])));
  const size_m = kind === "ball" ? [a] : [a, b, c];
  return { id: `${kind}_${number}`, kind: kind === "ball" ? "ball" : "box", size_m, pos: [x, y, (kind === "ball" ? a : c / 2) + thick], quat: [1, 0, 0, 0], like: own[0].id };
}

/** Neither the longest nor the shortest side. @param {Shape} shape */
function middling({ kind, size, vertices }) {
  if (kind === "mesh") {
    const sides = [0, 1, 2].map((axis) => /** @type {number[][]} */ (vertices).map((point) => point[axis])).map((all) => Math.max(...all) - Math.min(...all));
    return sides.sort((a, b) => a - b)[1];
  }
  return 2 * (kind === "box" ? [...size].sort((a, b) => a - b)[1] : size[0]);
}

const RING = Array.from({ length: 32 }, (_, k) => [Math.cos((k * Math.PI) / 16), Math.sin((k * Math.PI) / 16)]);

/** Every shape of a thing as points around its origin when it is turned like this, and how far the shape goes beyond them on all sides.
 * @param {Body} thing @param {ArrayLike<number>} quat @returns {{points: number[][], beyond: number}[]} */
function outline({ shapes }, quat) {
  return shapes.map(({ kind, size: [a, b, c], pos, quat: own, vertices = [] }) => {
    const makers = {
      box: () => [-a, a].flatMap((x) => [-b, b].flatMap((y) => [-c, c].map((z) => [x, y, z]))),
      cylinder: () => [-b, b].flatMap((z) => RING.map(([x, y]) => [a * x, a * y, z])),
      capsule: () => [-b, b].map((z) => [0, 0, z]),
      sphere: () => [[0, 0, 0]],
    };
    const points = makers[/** @type {keyof typeof makers} */ (kind)]?.() ?? vertices;
    const [turn, middle] = [after(quat, own), turned(quat, pos)];
    return { points: points.map((point) => turned(turn, point).map((x, axis) => x + middle[axis])), beyond: kind === "sphere" || kind === "capsule" ? a : 0 };
  });
}

/** How far the lowest point of a thing is above its origin when it is turned like this. @param {Body} thing @param {ArrayLike<number>} quat */
export const lowest = (thing, quat) => Math.min(...outline(thing, quat).flatMap(({ points, beyond }) => points.map(([, , z]) => z - beyond)));

/** Where a thing is, seen from above: places around its origin. @param {Body} thing @param {ArrayLike<number>} quat */
export function foot(thing, quat) {
  const rim = outline(thing, quat).flatMap(({ points, beyond }) => points.flatMap(([x, y]) => (beyond ? RING.map(([dx, dy]) => [x + beyond * dx, y + beyond * dy]) : [[x, y]])));
  return rim.flatMap(([x, y]) => [[x, y], [x / 2, y / 2]]);
}

/** Friction and restitution between two surfaces. @param {any} engine @param {Changes} changes @param {string} a @param {string} b */
function rub({ pairs }, { numbers }, a, b) {
  const name = [a, b].sort().join("__");
  const [friction, restitution] = pairs[name] ?? GUESS;
  return [numbers[`/pairs/${name}:friction`] ?? friction, numbers[`/pairs/${name}:restitution`] ?? restitution];
}

/** What stands around and is solid. It holds things as the table does. @param {any} world @returns {Body[]} */
function room(world) {
  const here = { pos: [0, 0, 0], quat: [1, 0, 0, 0] };
  const still = { role: "static", surface: "support", density: 0, linvel: [0, 0, 0], angvel: [0, 0, 0], mass: 0, inertia: [], centre: here, ...here };
  return world.room.things
    .filter((/** @type {any} */ { solid }) => solid)
    .map((/** @type {any} */ { id, solid }) => ({ id, ...still, shapes: [{ kind: "mesh", vertices: solid, size: [], ...here }] }));
}

/** @param {any} world @param {Changes} changes @param {Body[]} things as `bodies` gives them @param {boolean} touched whether what stands around
 * is solid */
export function mjcf(world, changes, things, touched) {
  const { engine } = world;
  const around = touched ? room(world) : [];
  const parts = [...things, ...around].flatMap((body) => body.shapes.map((shape, k) => ({ body, shape, name: `${body.id}/${k}`, round: shape.kind === "box" ? (shape.rounding ?? 0) : 0 })));
  const rounds = [...new Set([0, ...parts.map((part) => part.round)])];
  const pairs = [];
  for (const { body, name, round } of parts) if (body.role === "dynamic") pairs.push(pair(engine, plane(round), name, 2 * round, rub(engine, changes, "support", body.surface)));
  for (let i = 0; i < parts.length; i++) {
    for (let j = i + 1; j < parts.length; j++) {
      const [a, b] = [parts[i], parts[j]];
      if (a.body !== b.body && (a.body.role === "dynamic" || b.body.role === "dynamic")) pairs.push(pair(engine, a.name, b.name, a.round + b.round, rub(engine, changes, a.body.surface, b.body.surface)));
    }
  }
  const meshes = parts.filter(({ shape }) => shape.kind === "mesh").map(({ name, shape }) => `<mesh name="${name}" vertex="${list(/** @type {number[][]} */ (shape.vertices).flat())}"/>`);
  return `<mujoco>
<compiler angle="radian"/>
<option timestep="${engine.dt}" cone="elliptic" impratio="${engine.impratio}" iterations="${engine.iterations}" tolerance="${engine.tolerance}" gravity="${list(engine.gravity)}"><flag autoreset="disable"/></option>
<asset>${meshes.join("")}</asset>
<worldbody>
${rounds.map((round) => `<geom name="${plane(round)}" type="plane" size="0 0 1" pos="0 0 ${-round}" ${UNTOUCHED}/>`).join("\n")}
${[...things, ...around].map((body) => written(body, parts.filter((part) => part.body === body))).join("\n")}
</worldbody>
<contact>
${pairs.join("\n")}
</contact>
</mujoco>`;
}

const UNTOUCHED = 'contype="0" conaffinity="0"'; // only the pairs touch
const HEAVY = 1000; // kg; `DRIVER_MASS` of the adapter: nothing here moves it
const list = (/** @type {number[]} */ numbers) => numbers.join(" ");
const plane = (/** @type {number} */ round) => `support/${round}`;

/** @param {Body} body @param {{name: string, shape: Shape, round: number}[]} parts */
function written(body, parts) {
  const { pos, quat } = body.centre;
  const [mass, inertia] = body.role === "driver" ? [HEAVY, [HEAVY, HEAVY, HEAVY]] : [body.mass, body.inertia];
  const free = body.role === "static" ? "" : `<inertial pos="${list(pos)}" quat="${list(quat)}" mass="${mass}" diaginertia="${list(inertia)}"/><freejoint name="${body.id}"/>`;
  const shapes = parts.map(({ name, shape, round }) => {
    const size = shape.kind === "mesh" ? `mesh="${name}"` : `size="${list(shape.size.map((x) => x - round))}"`;
    return `<geom name="${name}" type="${shape.kind}" ${size} pos="${list(shape.pos)}" quat="${list(shape.quat)}" ${UNTOUCHED}/>`;
  });
  return `<body name="${body.id}" pos="${list(body.pos)}" quat="${list(body.quat)}"${body.role === "driver" ? ' gravcomp="1"' : ""}>${free}${shapes.join("")}</body>`;
}

/** @param {any} engine @param {string} a @param {string} b @param {number} rounding @param {number[]} rub */
function pair({ near, give }, a, b, rounding, [friction, restitution]) {
  return `<pair geom1="${a}" geom2="${b}" condim="3" margin="${rounding + near}" friction="${friction} ${friction} ${restitution} 0 0" solimp="${1 - give} ${1 - give} 0.001 0.5 2"/>`;
}
