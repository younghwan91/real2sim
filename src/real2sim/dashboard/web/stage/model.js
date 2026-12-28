// The scene as MuJoCo's own text, with the changes that were made on the page. How shapes, planes and contact pairs come about is the
// rule of `Simulator._compile` in engines/mujoco; without changes it compiles to the adapter's very model.

import { marked } from "./contact.js";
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
const RUBS = ["friction", "restitution", "rolling"];

/** What is drawn together with what an engine is told of it: the world of a scene that somebody can move things in.
 * @param {any} world world.json @param {any} engine engine.json */
export const withEngine = (world, engine) => ({
  ...world,
  ...engine,
  things: world.things.map((/** @type {{id: string}} */ thing) => ({ ...thing, ...engine.things[thing.id] })),
});

/** Whether a thing moves, by itself or as a driver does. @param {Body} thing */
export const moves = ({ role }) => role !== "static";

/** Everything that is there after the changes, those that move first. @param {any} world as `withEngine` makes it @param {Changes} changes
 * @returns {Body[]} */
export function bodies(world, changes) {
  const added = changes.added.map((thing) => made(thing, world.things.find((/** @type {Body} */ { id }) => id === thing.like)));
  const there = [...world.things, ...added].filter(({ id }) => !changes.things[id]?.gone).map((thing) => changed(thing, changes.things[thing.id] ?? {}));
  return [...there.filter(moves), ...there.filter((thing) => !moves(thing))];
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

/** Friction, restitution and rolling between two surfaces. @param {any} engine @param {Changes} changes @param {string} a @param {string} b
 * @returns {[number, number, number]} */
function rub({ pairs, guess }, { numbers }, a, b) {
  const name = [a, b].sort().join("__");
  const its = pairs[name] ?? guess;
  return /** @type {[number, number, number]} */ (RUBS.map((what, k) => numbers[`/pairs/${name}:${what}`] ?? its[k]));
}

/** What stands around and is solid. It holds things as the table does. @param {any} world @returns {Body[]} */
function room(world) {
  const here = { pos: [0, 0, 0], quat: [1, 0, 0, 0] };
  const still = { role: "static", surface: "support", density: 0, linvel: [0, 0, 0], angvel: [0, 0, 0], mass: 0, inertia: [], centre: here, ...here };
  return world.room.things
    .filter((/** @type {any} */ { solid }) => solid)
    .map((/** @type {any} */ { id, solid }) => ({ id, ...still, shapes: [{ kind: "mesh", vertices: solid, size: [], ...here }] }));
}

const FEET = 6;
const MANY = 60; // shapes that move: with more of them hollow things stand on `feet`

/** What something hollow stands on. The table only ever feels the outermost corners, so many pieces can meet it in a few groups of neighbours: a
 * cup of 33 pieces has 132 contacts with the table, and four of them would be too much for a browser. How the weight is shared out is another
 * matter then, which moves a cup that slides by some tenths of a millimetre. @param {Shape[]} shapes of one thing
 * @returns {Shape[] | null} null: on its shapes */
export function feet(shapes) {
  const pieces = shapes.filter(({ kind }) => kind === "mesh").map(({ vertices = [], pos, quat }) => vertices.map((point) => turned(quat, point).map((x, axis) => x + pos[axis])));
  if (shapes.length <= FEET || pieces.length < shapes.length) return null;
  const middles = pieces.map((points) => [0, 1, 2].map((axis) => points.reduce((sum, point) => sum + point[axis], 0) / points.length));
  const chosen = [0];
  const far = (/** @type {number} */ k, /** @type {number} */ from) => Math.hypot(...middles[k].map((x, axis) => x - middles[from][axis]));
  const nearest = (/** @type {number} */ k) => chosen.reduce((best, from) => (far(k, from) < far(k, best) ? from : best));
  while (chosen.length < FEET) chosen.push(pieces.reduce((best, _, k) => (far(k, nearest(k)) > far(best, nearest(best)) ? k : best), 0));
  const here = { pos: [0, 0, 0], quat: [1, 0, 0, 0] };
  return chosen.map((from) => ({ kind: "mesh", size: [], ...here, vertices: pieces.filter((_, k) => nearest(k) === from).flat() }));
}

/** The text, and what the pairs of shapes in it are to each other. @param {any} world @param {Changes} changes @param {Body[]} things as `bodies`
 * gives them @param {boolean} touched whether what stands around is solid @returns {{text: string, pairs: import("./contact.js").Pair[]}} */
export function mjcf(world, changes, things, touched) {
  const { engine } = world;
  const all = [...things, ...(touched ? room(world) : [])];
  const part = (/** @type {Body} */ body, /** @type {Shape} */ shape, /** @type {string} */ name) => ({ body, number: all.indexOf(body) + 1, shape, name: `${body.id}/${name}`, round: shape.kind === "box" ? (shape.rounding ?? 0) : 0 });
  const parts = all.flatMap((body) => body.shapes.map((shape, k) => part(body, shape, String(k))));
  const loose = things.filter(({ role }) => role === "dynamic");
  const many = loose.reduce((sum, { shapes }) => sum + shapes.length, 0) > MANY;
  const stands = loose.flatMap((body) => (many && feet(body.shapes)?.map((shape, k) => part(body, shape, `foot_${k}`))) || parts.filter((its) => its.body === body));
  const rounds = [...new Set([0, ...parts.map((part) => part.round)])];
  /** @type {import("./contact.js").Pair[]} */
  const pairs = [];
  const meetings = /** @type {string[]} */ ([]);
  /** @param {typeof parts[0] | null} a the table: null @param {typeof parts[0]} b */
  const meet = (a, b) => {
    const numbers = rub(engine, changes, a ? a.body.surface : "support", b.body.surface);
    const margin = (a ? a.round : b.round) + b.round + engine.near;
    meetings.push(`<pair geom1="${a ? a.name : plane(b.round)}" geom2="${b.name}" condim="3" margin="${margin}" friction="${numbers[0]} ${numbers[0]}" ${marked(pairs.length, engine.give)}/>`);
    pairs.push([...numbers, a ? a.number : 0, b.number]);
  };
  for (const part of stands) meet(null, part);
  parts.forEach((a, k) => {
    for (const b of parts.slice(k + 1)) if (a.body !== b.body && (a.body.role === "dynamic" || b.body.role === "dynamic")) meet(a, b);
  });
  const every = [...new Set([...parts, ...stands])];
  const meshes = every.filter(({ shape }) => shape.kind === "mesh").map(({ name, shape }) => `<mesh name="${name}" vertex="${list(/** @type {number[][]} */ (shape.vertices).flat())}"/>`);
  const text = `<mujoco>
<compiler angle="radian"/>
<option timestep="${engine.dt}" cone="elliptic" impratio="${engine.impratio}" iterations="${engine.iterations}" tolerance="${engine.tolerance}" gravity="${list(engine.gravity)}"><flag autoreset="disable"/></option>
<asset>${meshes.join("")}</asset>
<worldbody>
${rounds.map((round) => `<geom name="${plane(round)}" type="plane" size="0 0 1" pos="0 0 ${-round}" ${UNTOUCHED}/>`).join("\n")}
${all.map((body) => written(body, every.filter((part) => part.body === body))).join("\n")}
</worldbody>
<contact>
${meetings.join("\n")}
</contact>
</mujoco>`;
  return { text, pairs };
}

const UNTOUCHED = 'contype="0" conaffinity="0"'; // only the pairs touch
const HEAVY = 1000; // kg; `DRIVER_MASS` of the adapter: nothing here moves it
const list = (/** @type {number[]} */ numbers) => numbers.join(" ");
const plane = (/** @type {number} */ round) => `support/${round}`;

/** @param {Body} body @param {{name: string, shape: Shape, round: number}[]} parts */
function written(body, parts) {
  const { pos, quat } = body.centre;
  const [mass, inertia] = body.role === "driver" ? [HEAVY, [HEAVY, HEAVY, HEAVY]] : [body.mass, body.inertia];
  const free = !moves(body) ? "" : `<inertial pos="${list(pos)}" quat="${list(quat)}" mass="${mass}" diaginertia="${list(inertia)}"/><freejoint name="${body.id}"/>`;
  const shapes = parts.map(({ name, shape, round }) => {
    const size = shape.kind === "mesh" ? `mesh="${name}"` : `size="${list(shape.size.map((x) => x - round))}"`;
    return `<geom name="${name}" type="${shape.kind}" ${size} pos="${list(shape.pos)}" quat="${list(shape.quat)}" ${UNTOUCHED}/>`;
  });
  return `<body name="${body.id}" pos="${list(body.pos)}" quat="${list(body.quat)}"${body.role === "driver" ? ' gravcomp="1"' : ""}>${free}${shapes.join("")}</body>`;
}
