// The hand on the stage: a mouse, a finger or the keyboard takes a thing, brings it along the table, lifts it, turns it and lets it go.
//
// A finger that lands on a thing may want to scroll the page. So it takes the thing only when it rests there for a moment or first goes
// sideways, which no page does; going up or down at once belongs to the page.

import { signal } from "@preact/signals";
import * as THREE from "three";
import { bodies, foot, lowest } from "./model.js";
import { thrown } from "./throw.js";
import { after, back, fromVector, turned } from "./turns.js";

const SURE_PX = 5; // a pointer that went less far has pressed, not pulled
const REST_MS = 180; // a finger that stayed this long holds on
const FAT_PX = [5, 10, 15, 21]; // a finger is this wide: what it misses it still means, the nearest first
const HOVER = 2e-3; // m; what is pushed about does not scrape on the table
const LOOK = 0.01; // rad per px, one looks around
const SPIN = 0.012; // rad per px, a thing is turned
const STEP = { move: 5e-3, fine: 1e-3, lift: 5e-3, turn: Math.PI / 12 }; // m, m, m, rad for one press of a key
const LET_GO_MS = 600; // after the last key what stands on the table is let go by itself
const RISE_MS = 500; // for what is stood up
const REACH = 1.6; // times the eye's distance: farther away nothing is put

/** How a pull is meant: along the table, in the upright plane that faces the eye, or as a turn. @typedef {"table" | "upright" | "turn"} Way */
/** What is held and where the hand wants it. `point`: the place that the pointer has, seen from the thing's origin; `low`: how far its lowest point
 * is above its origin; `foot`: where it is, seen from above; `lift`: how high its lowest point is above what lies below.
 * @typedef {{id: string, way: Way, pos: THREE.Vector3, quat: number[], point: THREE.Vector3, low: number, foot: number[][], lift: number, x: number,
 *   been: import("./throw.js").Been[]}} Carried */
/** `since`: when it came down, by its own clock; `guessed`: it took the thing because the page had heard of no movement; `before`: what was chosen.
 * @typedef {{x: number, y: number, from: {x: number, y: number}, since: number, touch: boolean, does: "nothing" | "take" | "look", hit: any,
 *   resting: number, guessed: boolean, before: string | null}} Finger */

/** How far a finger is from where it came down, across and up or down. @param {PointerEvent} event @param {Finger} finger @returns {[number, number]} */
const gone = (event, { from }) => [Math.abs(event.clientX - from.x), Math.abs(event.clientY - from.y)];

/** The first movement that counts. The browser hands over several at once when the page was busy. @param {PointerEvent} event @param {Finger} finger */
const first = (event, finger) => [...(event.getCoalescedEvents?.() ?? []), event].find((one) => Math.hypot(...gone(one, finger)) >= SURE_PX);

export class Grab {
  /** @param {HTMLElement} stage takes the pointers @param {import("./scene3d.js").Scene3D} picture @param {import("./live.js").Live} live
   * @param {import("./orbit.js").Orbit} orbit */
  constructor(stage, picture, live, orbit) {
    this.stage = stage;
    this.picture = picture;
    this.live = live;
    this.orbit = orbit;
    this.pointed = signal(/** @type {string | null} */ (null));
    this.chosen = signal(/** @type {string | null} */ (null));
    this.asked = signal(false); // it was pressed, not pulled: somebody wants to know more about it
    this.held = signal(/** @type {Way | null} */ (null));
    this.carried = /** @type {Carried | null} */ (null);
    this.fingers = /** @type {Map<number, Finger>} */ (new Map());
    this.waiting = 0;
    this.resting = false;
    const on = (/** @type {string} */ name, /** @type {(event: any) => void} */ act, /** @type {AddEventListenerOptions} */ how = {}) => stage.addEventListener(name, act.bind(this), how);
    on("pointerdown", this.down);
    on("pointermove", this.moved);
    on("pointerup", this.up);
    on("pointercancel", this.cancelled);
    on("pointerleave", () => (this.pointed.value = null));
    on("wheel", this.wheel, { passive: false });
    on("touchmove", (event) => (this.carried || this.fingers.size > 1) && event.cancelable && event.preventDefault(), { passive: false });
    on("contextmenu", (event) => event.preventDefault());
  }

  /** While something else is shown nothing can be taken, only looked around. @param {boolean} resting */
  rest(resting) {
    this.letGo();
    this.choose(null);
    this.pointed.value = null;
    this.resting = resting;
  }

  /** The thing as it is now, with its size. @param {string} id */
  body(id) {
    return bodies(this.picture.world, this.live.changes.peek()).find((thing) => thing.id === id);
  }

  /** Whether the hand may take it: what is moved from outside goes its own way. @param {string} id */
  free(id) {
    return this.body(id)?.role === "dynamic";
  }

  // --- pointers on the stage ---

  /** @param {{clientX: number, clientY: number}} event @returns {[number, number]} shares of the stage */
  share({ clientX, clientY }) {
    const { left, top, width, height } = this.stage.getBoundingClientRect();
    return [Math.min(1, Math.max(0, (clientX - left) / width)), Math.min(1, Math.max(0, (clientY - top) / height))];
  }

  /** What lies there; a finger also gets what is near. @param {PointerEvent} event */
  under(event) {
    const { width, height } = this.stage.getBoundingClientRect();
    if (this.resting) return null;
    const [x, y] = this.share(event);
    const right = this.picture.hit(x, y);
    if (right || event.pointerType !== "touch") return right;
    for (const far of FAT_PX) {
      const ring = Array.from({ length: 12 }, (_, k) => [x + (far * Math.cos((k * Math.PI) / 6)) / width, y + (far * Math.sin((k * Math.PI) / 6)) / height]);
      const near = ring.map(([a, b]) => this.picture.hit(a, b)).find((one) => one && this.free(one.id));
      if (near) return near;
    }
    return null;
  }

  /** @param {PointerEvent} event */
  down(event) {
    if (event.button > 0) return;
    const place = { x: event.clientX, y: event.clientY };
    const touch = event.pointerType === "touch";
    const hit = this.fingers.size ? null : this.under(event);
    const before = this.chosen.peek();
    const finger = /** @type {Finger} */ ({ ...place, from: place, since: event.timeStamp, touch, does: "nothing", hit, resting: 0, guessed: false, before });
    this.fingers.set(event.pointerId, finger);
    this.stage.setPointerCapture(event.pointerId);
    if (touch && finger.hit && this.free(finger.hit.id)) finger.resting = setTimeout(() => this.take(finger, true), REST_MS);
    if (this.fingers.size > 1) for (const one of this.fingers.values()) clearTimeout(one.resting);
  }

  /** @param {PointerEvent} event */
  moved(event) {
    const finger = this.fingers.get(event.pointerId);
    if (!finger) return this.point(event);
    const began = finger.guessed && first(event, finger);
    if (began) {
      const [wide, high] = gone(began, finger);
      if (high > wide && began.timeStamp - finger.since < REST_MS) return this.putBack(finger);
      finger.guessed = false;
    }
    const [across, down] = [event.clientX - finger.x, event.clientY - finger.y];
    if (this.fingers.size > 1) this.pinch(event, finger);
    else if (finger.does === "take") {
      if (this.carried && this.carried.way !== (event.shiftKey ? "upright" : "table")) this.pull(event.shiftKey ? "upright" : "table", event);
      this.aim(event);
    } else if (finger.does === "look") this.orbit.turn(-across * LOOK, down * LOOK);
    else {
      const [wide, high] = gone(event, finger);
      if (Math.hypot(wide, high) < SURE_PX) return;
      clearTimeout(finger.resting);
      if (finger.touch && high > wide) return; // the page scrolls
      if (finger.hit && this.free(finger.hit.id)) this.take(finger);
      else finger.does = "look";
    }
    Object.assign(finger, { x: event.clientX, y: event.clientY });
  }

  /** Two fingers: nearer and farther, and around. @param {PointerEvent} event @param {Finger} finger */
  pinch(event, finger) {
    const other = [...this.fingers.values()].find((one) => one !== finger);
    if (!other || this.carried) return;
    const apart = (/** @type {number} */ x, /** @type {number} */ y) => Math.hypot(x - other.x, y - other.y);
    this.orbit.zoom(apart(finger.x, finger.y) / Math.max(1, apart(event.clientX, event.clientY)));
    this.orbit.turn((-(event.clientX - finger.x) * LOOK) / 2, ((event.clientY - finger.y) * LOOK) / 2);
  }

  /** @param {PointerEvent} event */
  up(event) {
    const finger = this.fingers.get(event.pointerId);
    this.fingers.delete(event.pointerId);
    if (!finger) return;
    clearTimeout(finger.resting);
    if (finger.does === "take") this.letGo();
    else if (finger.does === "nothing" && Math.hypot(...gone(event, finger)) < SURE_PX) this.choose(finger.hit?.id ?? null);
  }

  /** @param {string | null} id */
  choose(id) {
    this.chosen.value = id;
    this.asked.value = id !== null;
  }

  /** The page took the finger for scrolling. @param {PointerEvent} event */
  cancelled(event) {
    const finger = this.fingers.get(event.pointerId);
    this.fingers.delete(event.pointerId);
    clearTimeout(finger?.resting);
    if (finger?.guessed) this.putBack(finger);
    else if (finger?.does === "take") this.letGo();
  }

  /** The finger was scrolling before it had rested, and the page was too busy to hear of it in time: the thing is as it was. @param {Finger} finger */
  putBack(finger) {
    Object.assign(finger, { does: "nothing", guessed: false });
    this.carried = this.held.value = this.live.aim = null;
    this.live.undo();
    this.chosen.value = finger.before;
  }

  /** @param {PointerEvent} event */
  point(event) {
    if (event.pointerType !== "touch" && !this.resting) this.pointed.value = this.picture.hit(...this.share(event))?.id ?? null;
  }

  /** @param {WheelEvent} event */
  wheel(event) {
    if (!this.carried && !event.ctrlKey && this.orbit.atHome) return; // the page scrolls
    event.preventDefault();
    if (this.carried) this.raise(-Math.sign(event.deltaY) * STEP.lift);
    else this.orbit.zoom(Math.exp(event.deltaY * 0.0015));
  }

  /** @param {Finger} finger @param {boolean} [guessed] it rests, as far as the page has heard */
  take(finger, guessed = false) {
    Object.assign(finger, { does: "take", guessed });
    this.hold(finger.hit.id, "table", finger.hit.point);
    if (finger.touch) navigator.vibrate?.(10);
  }

  // --- the two handles beside what is chosen: one lifts, one turns ---

  /** What a handle listens to. @param {Way} way */
  handle(way) {
    const pulls = (/** @type {any} */ event) => event.currentTarget.hasPointerCapture(event.pointerId);
    return {
      onPointerDown: (/** @type {any} */ event) => {
        if (event.button > 0 || !this.chosen.peek()) return;
        event.currentTarget.setPointerCapture(event.pointerId);
        this.hold(/** @type {string} */ (this.chosen.peek()), way);
        this.pull(way, event);
      },
      onPointerMove: (/** @type {any} */ event) => pulls(event) && this.aim(event),
      onPointerUp: (/** @type {any} */ event) => pulls(event) && this.letGo(),
      onPointerCancel: () => this.letGo(),
    };
  }

  // --- what the hand does ---

  /** @param {string} id @param {Way} [way] @param {THREE.Vector3} [point] where on it, in the world; its middle when nobody says */
  hold(id, way = "table", point) {
    const thing = this.body(id);
    if (!thing) return;
    clearTimeout(this.waiting);
    const { position, quaternion } = this.picture.its[id].thing;
    const [pos, quat] = [position.clone(), [quaternion.w, quaternion.x, quaternion.y, quaternion.z]];
    this.live.ask("remember");
    const [low, its] = [lowest(thing, quat), foot(thing, quat)];
    const lift = Math.max(HOVER, pos.z + low - this.picture.ground.under(pos.x, pos.y, its) + HOVER);
    this.carried = { id, way, pos, quat, point: (point ?? pos).clone().sub(pos), low, foot: its, lift, x: 0, been: [] };
    if (id !== this.chosen.peek()) this.asked.value = false;
    this.chosen.value = id;
    this.held.value = way;
    this.settle();
  }

  /** From now on the pointer pulls in this way. @param {Way} way @param {{clientX: number, clientY: number}} event */
  pull(way, event) {
    const its = this.carried;
    if (!its) return;
    its.way = this.held.value = way;
    its.x = event.clientX;
    its.been = [];
    if (way === "upright") its.point = this.onUpright(...this.share(event)).sub(its.pos);
  }

  /** Bring it to where the pointer is. @param {{clientX: number, clientY: number}} event */
  aim(event) {
    const its = this.carried;
    if (!its) return;
    if (its.way === "turn") {
      this.spin((event.clientX - its.x) * SPIN);
      its.x = event.clientX;
    } else if (its.way === "upright") {
      const place = this.onUpright(...this.share(event)).sub(its.point);
      its.lift = Math.max(HOVER, place.z + its.low - this.picture.ground.under(place.x, place.y, its.foot));
      this.bring(place.x, place.y);
    } else {
      const { origin, direction } = this.picture.sight(...this.share(event));
      const place = this.picture.ground.meets(origin, direction, its.lift - its.low + its.point.z, its.point, its.foot, REACH * this.orbit.home.far);
      this.bring(place.x - its.point.x, place.y - its.point.y, place.z - its.point.z);
    }
  }

  /** Where it meets the upright plane through what is held that faces the eye. @param {number} x @param {number} y */
  onUpright(x, y) {
    const { origin, direction } = this.picture.sight(x, y);
    const { pos } = /** @type {Carried} */ (this.carried);
    const across = pos.clone().sub(origin).setZ(0).normalize();
    const slope = Math.max(direction.dot(across), 0.05);
    return origin.clone().addScaledVector(direction, Math.min(pos.clone().sub(origin).dot(across) / slope, REACH * this.orbit.home.far));
  }

  /** @param {number} x m @param {number} y m @param {number} [z] in front of a step it is on its way up */
  bring(x, y, z = 0) {
    const its = /** @type {Carried} */ (this.carried);
    its.pos.set(...this.picture.ground.before(x, y, its.foot), z);
    this.settle();
    its.been.push({ at: performance.now(), pos: its.pos.toArray() });
  }

  /** At least as high as it was lifted above what lies below it now; and tells the engine. */
  settle() {
    const its = /** @type {Carried} */ (this.carried);
    its.pos.z = Math.max(its.pos.z, this.picture.ground.under(its.pos.x, its.pos.y, its.foot) - its.low + its.lift);
    this.live.aim = { id: its.id, pos: its.pos.toArray(), quat: its.quat };
  }

  /** @param {number} by m */
  raise(by) {
    if (!this.carried) return;
    this.carried.lift = Math.max(HOVER, this.carried.lift + by);
    this.carried.been = [];
    this.carried.pos.z = 0;
    this.settle();
  }

  /** Around the upright line through it. @param {number} by rad */
  spin(by) {
    if (!this.carried) return;
    this.carried.quat = after(fromVector([0, 0, by]), this.carried.quat);
    this.carried.foot = foot(/** @type {import("./model.js").Body} */ (this.body(this.carried.id)), this.carried.quat);
    this.settle();
  }

  /** What the hand leaves behind flies on only when it was really thrown. */
  letGo() {
    const its = this.carried;
    if (!its) return;
    clearTimeout(this.waiting);
    this.carried = null;
    this.held.value = null;
    this.live.letGo(thrown(its.been, performance.now()));
  }

  // --- a thing that fell over ---

  /** How far a thing leans from where it stood in the film, as the sine of the angle; 0 for what is round. @param {string} id */
  leans(id) {
    const thing = this.body(id);
    if (!thing || thing.shapes[0]?.kind === "sphere") return 0;
    const { w, x, y, z } = this.picture.its[id].thing.quaternion;
    const up = turned(after([w, x, y, z], back(thing.quat)), [0, 0, 1]);
    return up[2] < 0 ? 1 : Math.hypot(up[0], up[1]);
  }

  /** Stands it up where it lies. @param {string} id */
  stand(id) {
    this.hold(id);
    const its = this.carried;
    const thing = this.body(id);
    if (!its || !thing) return;
    const up = turned(after(its.quat, back(thing.quat)), [0, 0, 1]);
    const angle = Math.acos(Math.min(1, Math.max(-1, up[2])));
    const [x, y] = Math.hypot(up[0], up[1]) > 1e-6 ? [up[1], -up[0]] : [1, 0];
    const share = angle / Math.hypot(x, y);
    its.quat = after(fromVector([x * share, y * share, 0]), its.quat);
    [its.low, its.foot, its.lift] = [lowest(thing, its.quat), foot(thing, its.quat), HOVER];
    its.pos.z = 0;
    this.settle();
    this.waiting = setTimeout(() => this.letGo(), RISE_MS);
  }

  // --- keys ---

  /** Moves what is chosen. @param {KeyboardEvent} event @returns {boolean} whether the key meant something */
  key(event) {
    const id = this.chosen.peek();
    if (!id || !this.free(id) || event.ctrlKey || event.metaKey || event.altKey) return false;
    if (event.key === "Enter" || event.key === " " || event.key === "Escape") {
      if (!this.carried) return false;
      this.letGo();
      return true;
    }
    const far = event.shiftKey ? STEP.fine : STEP.move;
    const way = { ArrowLeft: [-far, 0], ArrowRight: [far, 0], ArrowUp: [0, far], ArrowDown: [0, -far] }[event.key];
    const lift = { PageUp: STEP.lift, PageDown: -STEP.lift }[event.key];
    const turn = { q: STEP.turn, e: -STEP.turn }[event.key.toLowerCase()];
    if (!way && lift === undefined && turn === undefined) return false;
    if (!this.carried) this.hold(id);
    if (way) this.shift(way[0], way[1]);
    if (lift !== undefined) this.raise(lift);
    if (turn !== undefined) this.spin(turn);
    clearTimeout(this.waiting);
    if ((this.carried?.lift ?? 0) <= 2 * HOVER) this.waiting = setTimeout(() => this.letGo(), LET_GO_MS);
    return true;
  }

  /** To the right and away from the eye, whichever way one looks. @param {number} right m @param {number} away m */
  shift(right, away) {
    const its = /** @type {Carried} */ (this.carried);
    const ahead = new THREE.Vector3(0, 0, -1).transformDirection(this.picture.eye.matrixWorld).setZ(0).normalize();
    this.bring(its.pos.x + ahead.y * right + ahead.x * away, its.pos.y - ahead.x * right + ahead.y * away);
    its.been = [];
  }
}
