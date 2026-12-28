// The scene as MuJoCo's own text, with the changes that were made on the page. How shapes, planes and contact pairs come about is the
// rule of `Simulator._compile` in engines/mujoco; without changes it compiles to the adapter's very model.

/** @typedef {{kind: string, pos: number[], quat: number[], size: number[], rounding?: number, vertices?: number[][]}} Shape */
/** @typedef {{id: string, role: string, surface: string, pos: number[], quat: number[], linvel: number[], angvel: number[], mass: number,
 *   inertia: number[], centre: {pos: number[], quat: number[]}, shapes: Shape[], slip?: number, bounce?: number}} Body */
/** @typedef {{scale?: number, mass_kg?: number, slip?: number, bounce?: number, gone?: boolean}} Change `slip` is a factor on the friction with
 *   everything, `bounce` the least restitution with anything */
/** @typedef {{id: string, kind: "box" | "ball", size_m: number[], pos: number[], quat: number[], density: number}} Added */
/** @typedef {{things: Record<string, Change>, added: Added[]}} Changes */

export const NOTHING = /** @type {Changes} */ ({ things: {}, added: [] });
const NEW = "added"; // the surface of what somebody put in
const GUESS = [0.3, 0]; // friction and restitution of it with everything
const MOST_BOUNCE = 0.95; // `POSSIBLE` of the adapter

/** Everything that is there after the changes. @param {any} world world.json @param {Changes} changes @returns {Body[]} */
export function bodies(world, changes) {
  const here = [...world.things, ...changes.added.map(made)].filter((thing) => !changes.things[thing.id]?.gone);
  return here.map((thing) => changed(thing, changes.things[thing.id] ?? {}));
}

/** @param {Body} thing @param {Change} change @returns {Body} */
function changed(thing, { scale = 1, mass_kg, slip = 1, bounce = 0 }) {
  if (scale === 1 && mass_kg === undefined) return { ...thing, slip, bounce };
  const mass = mass_kg ?? thing.mass * scale ** 3;
  const times = (/** @type {number[]} */ numbers) => numbers.map((x) => x * scale);
  return {
    ...thing,
    slip,
    bounce,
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

/** @param {Added} thing @returns {Body} */
function made({ id, kind, size_m, pos, quat, density }) {
  const [a, b, c] = size_m;
  const mass = density * (kind === "ball" ? (Math.PI / 6) * a ** 3 : a * b * c);
  const inertia = kind === "ball" ? [1, 1, 1].map(() => (mass * a * a) / 10) : [b * b + c * c, a * a + c * c, a * a + b * b].map((x) => (mass * x) / 12);
  const still = { pos: [0, 0, 0], quat: [1, 0, 0, 0] };
  const shape = kind === "ball" ? { kind: "sphere", size: [a / 2, 0, 0], ...still } : { kind: "box", size: size_m.map((x) => x / 2), rounding: 0.03 * Math.min(a, b, c), ...still };
  return { id, role: "dynamic", surface: NEW, pos, quat, linvel: [0, 0, 0], angvel: [0, 0, 0], mass, inertia, centre: still, shapes: [shape] };
}

/** Friction and restitution between two surfaces. @param {any} engine @param {Body} a @param {Body} b */
function rub(engine, a, b) {
  const [friction, restitution] = engine.pairs[[a.surface, b.surface].sort().join("__")] ?? GUESS;
  const most = Math.max(restitution, a.bounce ?? 0, b.bounce ?? 0);
  return [friction * (a.slip ?? 1) * (b.slip ?? 1), Math.min(most, MOST_BOUNCE)];
}

/** What stands around, as far as it is solid: the table, walls, and closed things. @param {any} world @returns {Body[]} */
function room(world) {
  const still = { role: "static", surface: "support", linvel: [0, 0, 0], angvel: [0, 0, 0], mass: 0, inertia: [], centre: { pos: [], quat: [] } };
  const body = (/** @type {string} */ id, /** @type {any} */ shape) => ({ id, ...still, pos: [0, 0, 0], quat: [1, 0, 0, 0], shapes: [{ pos: [0, 0, 0], quat: [1, 0, 0, 0], size: [], ...shape }] });
  return world.room.things.flatMap((/** @type {any} */ { id, solid, wall }) => {
    if (solid) return [body(id, { kind: "mesh", vertices: solid })];
    return wall ? [body(id, { kind: "plane", size: [0, 0, 1], pos: wall.pos, quat: wall.quat })] : [];
  });
}

/** @param {any} world @param {Body[]} things as `bodies` gives them */
export function mjcf(world, things) {
  const { engine } = world;
  const around = room(world);
  const parts = [...things, ...around].flatMap((body) => body.shapes.map((shape, k) => ({ body, shape, name: `${body.id}/${k}`, round: shape.kind === "box" ? (shape.rounding ?? 0) : 0 })));
  const table = /** @type {Body} */ ({ id: "support", role: "static", surface: "support" });
  const rounds = [...new Set([0, ...parts.map((part) => part.round)])];
  const pairs = [];
  for (const { body, name, round } of parts) if (body.role === "dynamic") pairs.push(pair(engine, plane(round), name, 2 * round, rub(engine, table, body)));
  for (let i = 0; i < parts.length; i++) {
    for (let j = i + 1; j < parts.length; j++) {
      const [a, b] = [parts[i], parts[j]];
      if (a.body !== b.body && (a.body.role === "dynamic" || b.body.role === "dynamic")) pairs.push(pair(engine, a.name, b.name, a.round + b.round, rub(engine, a.body, b.body)));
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
