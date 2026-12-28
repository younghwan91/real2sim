// The scene that is open in the tab, and everything that belongs to it: the physics, the picture, the hand and the view.

import { effect, signal } from "@preact/signals";
import { get } from "../../api.js";
import { bring } from "../../stage/bring.js";
import { Grab } from "../../stage/grab.js";
import { Live } from "../../stage/live.js";
import { bodies, NOTHING, withEngine } from "../../stage/model.js";
import { Orbit } from "../../stage/orbit.js";
import { Pace } from "../../stage/pace.js";
import { Scene3D } from "../../stage/scene3d.js";
import { places } from "../../stage/stand.js";

const LIBRARY = import.meta.resolve("@mujoco/mujoco");
const LEANS = 0.35; // sine of the angle from which on a thing can be stood up again
const GAP = 0.02; // shares of the stage between a thing and its handles
const AGAIN_MS = 1000;

/** @typedef {import("../../stage/model.js").Changes} Changes */
/** @typedef {{live: Live, picture: Scene3D, grab: Grab, orbit: Orbit}} Open */
/** Two courses from one start, and how far apart they end, m.
 * @typedef {{live: import("../../stage/course.js").Shown, exact: import("../../stage/course.js").Shown, far: number}} Both */

/** What the parts of the tab share. */
export const open = signal(/** @type {Open | null} */ (null));
export const away = signal(false); // whether one looks from elsewhere than the film's camera
export const lies = signal(false); // whether what is chosen fell over
export const both = signal(/** @type {Both | null} */ (null)); // while they are shown, the live scene waits
export const which = signal(/** @type {"live" | "exact"} */ ("live"));
/** m between the end of the scene as today's engine computes it, here as well, and the run that the film in Compare was drawn from. */
export const drift = signal(/** @type {number | null} */ (null));
export const pace = signal(/** @type {number | null} */ (null)); // s that one exact run takes here

/** @param {Changes} before @param {string} id @param {import("../../stage/model.js").Change} its */
export const withThing = (before, id, its) => ({ ...before, things: { ...before.things, [id]: { ...before.things[id], ...its } } });

/** @param {HTMLElement} stage @param {HTMLElement} grips the two handles @param {string} address of the scene's files
 * @param {import("../../api.js").Film} film @param {AbortSignal} over */
export async function begin(stage, grips, address, film, over) {
  const read = async (/** @type {string} */ name) => (await bring(`${address}/${name}`, over)).json();
  const [drawn, engine, ways] = await Promise.all(["world.json", "engine.json", "model/drivers.json"].map(read));
  const world = withEngine(drawn, engine);
  const picture = await Scene3D.open(/** @type {HTMLCanvasElement} */ (stage.querySelector("canvas")), address, world, over);
  const live = new Live(LIBRARY, world, ways, film, (now) => picture.show(now));
  const ends = [() => live.close(), () => picture.close()];
  const close = () => ends.forEach((end) => end());
  if (over.aborted) return close();
  over.addEventListener("abort", close);
  live.places = (changes) => {
    const fresh = new Set(changes.added.map(({ id }) => id).filter((id) => !live.now?.ids.includes(id)));
    return Object.fromEntries(bodies(world, changes).filter(({ id }) => fresh.has(id)).map((thing) => [thing.id, places(thing, thing.pos, thing.quat, picture.ground)]));
  };
  await live.ready;
  const before = sessionStorage.getItem(`move ${address}`);
  if (before) await live.ask("resume", JSON.parse(before)).catch(() => live.ask("begin", NOTHING)); // it was kept by an older page

  away.value = lies.value = false;
  both.value = null;
  const orbit = new Orbit(picture.film, picture.middle, (pose) => {
    picture.look(pose);
    away.value = !orbit.atHome;
  });
  const grab = new Grab(stage, picture, live, orbit);
  const beside = () => {
    const chosen = grab.chosen.peek();
    if (!chosen || !picture.its[chosen]) return;
    lies.value = !grab.carried && grab.leans(chosen) > LEANS;
    place(grips, picture.frame(chosen));
  };
  const draw = () => picture.draw() && beside();
  const pace = new Pace((share) => picture.resize(stage.clientWidth, stage.clientHeight, share * Math.min(devicePixelRatio, 2)));
  pace.fit();
  const watch = new ResizeObserver(() => {
    pace.fit();
    draw(); // at once: a canvas of a new size is empty
  });
  watch.observe(stage);
  ends.push(() => watch.disconnect());
  ends.push(effect(() => picture.follow(live.changes.value)));
  ends.push(effect(() => picture.point(grab.chosen.value, grab.pointed.value)));
  ends.push(grab.chosen.subscribe(beside)); // before one sees them: the next picture may take a while
  // A thing that is no longer there is no longer chosen, and what somebody has changed outlives a reload of the page
  const kept = `move ${address}`;
  const keep = async () => {
    const moment = await live.ask("keep");
    if (moment) sessionStorage.setItem(kept, JSON.stringify(moment));
    else sessionStorage.removeItem(kept);
  };
  ends.push(
    effect(() => {
      const { value: id } = grab.chosen;
      if (live.changes.value && id && !grab.body(id)) grab.choose(null);
      if (live.undoable.value + live.rested.value >= 0 && !grab.held.value) queueMicrotask(() => keep().catch(console.warn)); // after what is asked of the engine now
    }),
  );
  open.value = { live, picture, orbit, grab };

  const frame = (/** @type {number} */ at) => {
    if (over.aborted) return;
    const course = both.peek()?.[which.peek()];
    if (course) course.tick(at);
    else live.tick(at);
    if (!picture.busy()) {
      pace.turn(at, picture.stale);
      draw();
    }
    requestAnimationFrame(frame);
  };
  requestAnimationFrame(frame);
}

/** Asks for `drift` until the server has computed the scene once. @param {string} scene @param {AbortSignal} over */
export async function compare(scene, over) {
  drift.value = pace.value = null;
  while (!over.aborted) {
    const { original, drift: far, pace: seconds } = await get(`tries?scene=${encodeURIComponent(scene)}`);
    if (over.aborted) return;
    pace.value = seconds;
    if (original.state !== "waiting" && original.state !== "running") return void (drift.value = far);
    await new Promise((done) => setTimeout(done, AGAIN_MS));
  }
}

/** The handles stand above a thing and to its right, on the stage. @param {HTMLElement} grips @param {{left: number, right: number, top: number, below: number}} frame */
function place(grips, { left, right, top, below }) {
  const [lift, turn] = /** @type {HTMLElement[]} */ ([...grips.children]);
  const { clientWidth: width, clientHeight: height } = grips;
  /** @param {HTMLElement} grip @param {number} x @param {number} y */
  const put = (grip, x, y) => {
    const { offsetWidth, offsetHeight } = grip;
    const [most, lowest] = [width - offsetWidth, height - offsetHeight];
    grip.style.translate = `${Math.round(Math.min(most, Math.max(0, x)))}px ${Math.round(Math.min(lowest, Math.max(0, y)))}px`;
  };
  put(lift, ((left + right) / 2) * width - lift.offsetWidth / 2, (top - GAP) * height - lift.offsetHeight);
  put(turn, (right + GAP) * width, ((top + below) / 2) * height - turn.offsetHeight / 2);
}
