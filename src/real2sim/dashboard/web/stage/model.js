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

/** Everything that is there after the changes. @param {any} world world.json @param {Changes} changes @returns {Body[]} */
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

/** Something new, of a size that suits the things of the scene, above a free place near them. @param {"box" | "ball" | "plank"} kind @param {any} world
 * @param {Changes} changes @param {{x: number, y: number, wide: number}[]} places where things are now, and how wide they are @returns {Added} */
export function added(kind, world, changes, places) {
  const own = world.things.filter((/** @type {Body} */ { role }) => role === "dynamic");
  const thick = own.map((/** @type {Body} */ { shapes }) => middling(shapes[0])).sort((/** @type {number} */ a, /** @type {number} */ b) => a - b)[own.length >> 1];
  const [a, b, c] = { box: [1.3, 1.3, 1.3], plank: [5, 1.3, 0.25], ball: [0.65, 0.65, 0.65] }[kind].map((share) => share * thick);
  const wide = kind === "ball" ? a : Math.hypot(a, b) / 2;
  const number = 1 + Math.max(0, ...changes.added.filter(({ id }) => id.startsWith(kind)).map(({ id }) => Number(id.split("_")[1])));
  const [x, y] = freePlace(places, wide, own);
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

/** The nearest place to the middle of the things, on the side of the film's camera, that is free. The camera looks along +y.
 * @param {{x: number, y: number, wide: number}[]} places @param {number} wide @param {Body[]} own */
function freePlace(places, wide, own) {
  const middle = [0, 1].map((axis) => own.reduce((sum, { pos }) => sum + pos[axis] / own.length, 0));
  for (let ring = 1; ; ring++) {
    for (const around of [0, 0.5, -0.5, 1, -1]) {
      const [x, y] = [middle[0] + ring * wide * Math.sin(around), middle[1] - ring * wide * Math.cos(around)];
      if (places.every((other) => Math.hypot(x - other.x, y - other.y) > 1.1 * (wide + other.wide / 2)) || ring > 40) return [x, y];
    }
  }
}

/** How far the lowest point of a thing is above its origin when it is turned like this. @param {Body} thing @param {ArrayLike<number>} quat */
export function lowest({ shapes }, quat) {
  const heights = shapes.map(({ kind, size, pos, quat: own, vertices }) => {
    const turn = after(quat, own);
    const height = (/** @type {number[]} */ point) => turned(turn, point)[2];
    const middle = turned(quat, pos)[2];
    if (kind === "mesh") return middle + Math.min(.../** @type {number[][]} */ (vertices).map(height));
    if (kind === "sphere") return middle - size[0];
    const [x, y, z] = [height([1, 0, 0]), height([0, 1, 0]), height([0, 0, 1])];
    if (kind === "box") return middle - Math.abs(x) * size[0] - Math.abs(y) * size[1] - Math.abs(z) * size[2];
    const along = Math.abs(z) * size[1];
    return middle - along - (kind === "capsule" ? size[0] : Math.sqrt(Math.max(0, 1 - z * z)) * size[0]);
  });
  return Math.min(...heights);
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

/** @param {any} world @param {Changes} changes @param {Body[]} things as `bodies` gives them */
export function mjcf(world, changes, things) {
  const { engine } = world;
  const around = room(world);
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
