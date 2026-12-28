// The hand on the stage: a mouse, a finger or the keyboard takes a thing, brings it along the table, lifts it, turns it and lets it go.
//
// A finger that lands on a thing may want to scroll the page. So it takes the thing only when it rests there for a moment or first goes
// sideways, which no page does; going up or down at once belongs to the page.

import { signal } from "@preact/signals";
import * as THREE from "three";
import { after, fromVector } from "./turns.js";

const SURE_PX = 5; // a pointer that went less far has pressed, not pulled
const REST_MS = 180; // a finger that stayed this long holds on
const FAT_PX = 14; // a finger hits what is this near
const HOVER = 2e-3; // m; what is pushed about does not scrape on the table
const FLING = { least: 0.45, most: 1.2, within_ms: 90 }; // m/s; slower than this it was no throw but a tremor
const TURN = 0.01; // rad per px, one looks around
const STEP = { move: 5e-3, fine: 1e-3, lift: 1e-2, turn: Math.PI / 12 }; // m, m, m, rad for one press of a key
const LET_GO_MS = 500; // after the last key what stands on the table is let go by itself
const REACH = 1.6; // times the eye's distance: farther away nothing is put

/** @typedef {{id: string, pos: THREE.Vector3, quat: number[], point: THREE.Vector3, ground: number, lift: number, way: {at: number, pos: THREE.Vector3}[]}} Carried
 * where the hand wants it; `point` is the place on the thing that was taken, `ground` the height of what is below it */

export class Grab {
  /** @param {HTMLElement} stage takes the pointers @param {import("./scene3d.js").Scene3D} picture @param {import("./live.js").Live} live
   * @param {import("./orbit.js").Orbit} orbit */
  constructor(stage, picture, live, orbit) {
    Object.assign(this, { stage, picture, live, orbit });
    this.stage = stage;
    this.picture = picture;
    this.live = live;
    this.orbit = orbit;
    this.pointed = signal(/** @type {string | null} */ (null));
    this.chosen = signal(/** @type {string | null} */ (null));
    this.held = signal(/** @type {string | null} */ (null));
    this.carried = /** @type {Carried | null} */ (null);
    /** @type {Map<number, {x: number, y: number, from: {x: number, y: number}, touch: boolean, does: "nothing" | "take" | "look", hit: any, resting: number}>} */
    this.pointers = new Map();
    this.waiting = 0;
    const on = (/** @type {string} */ name, /** @type {(event: any) => void} */ act, /** @type {any} */ how) => stage.addEventListener(name, act.bind(this), how);
    on("pointerdown", this.down);
    on("pointermove", this.moved);
    on("pointerup", this.up);
    on("pointercancel", this.cancelled);
    on("pointerleave", () => (this.pointed.value = null));
    on("wheel", this.wheel, { passive: false });
    on("touchmove", (event) => (this.carried || this.pointers.size > 1) && event.cancelable && event.preventDefault(), { passive: false });
    on("contextmenu", (event) => event.preventDefault());
  }

  /** Whether the hand may take it: what is moved from outside goes its own way. @param {string} id */
  free(id) {
    return this.picture.world.things.find((/** @type {any} */ thing) => thing.id === id)?.role !== "driver";
  }

  // --- pointers ---

  /** @param {{clientX: number, clientY: number}} event @returns {[number, number]} shares of the stage */
  share({ clientX, clientY }) {
    const { left, top, width, height } = this.stage.getBoundingClientRect();
    return [Math.min(1, Math.max(0, (clientX - left) / width)), Math.min(1, Math.max(0, (clientY - top) / height))];
  }

  /** What lies there; a finger also gets what is near. @param {PointerEvent} event */
  under(event) {
    const { width, height } = this.stage.getBoundingClientRect();
    const [x, y] = this.share(event);
    const right = this.picture.hit(x, y);
    if (right || event.pointerType !== "touch") return right;
    const around = Array.from({ length: 8 }, (_, k) => [x + (FAT_PX * Math.cos((k * Math.PI) / 4)) / width, y + (FAT_PX * Math.sin((k * Math.PI) / 4)) / height]);
    return around.map(([a, b]) => this.picture.hit(a, b)).find(Boolean) ?? null;
  }

  /** @param {PointerEvent} event */
  down(event) {
    if (event.button > 0 && event.pointerType === "mouse") return;
    const touch = event.pointerType === "touch";
    const place = { x: event.clientX, y: event.clientY };
    const hit = this.pointers.size ? null : this.under(event);
    const pointer = { ...place, from: place, touch, does: /** @type {"nothing" | "take" | "look"} */ ("nothing"), hit, resting: 0 };
    this.pointers.set(event.pointerId, pointer);
    this.stage.setPointerCapture(event.pointerId);
    if (touch && hit && this.free(hit.id)) pointer.resting = setTimeout(() => this.take(pointer), REST_MS);
    if (this.pointers.size > 1) for (const one of this.pointers.values()) clearTimeout(one.resting);
  }

  /** @param {PointerEvent} event */
  moved(event) {
    const pointer = this.pointers.get(event.pointerId);
    if (!pointer) return this.point(event);
    const [across, down] = [event.clientX - pointer.x, event.clientY - pointer.y];
    if (this.pointers.size > 1) this.pinch(event, pointer);
    else if (pointer.does === "take") this.aim(...this.share(event));
    else if (pointer.does === "look") this.orbit.turn(-across * TURN, down * TURN);
    else {
      const [wide, high] = [Math.abs(event.clientX - pointer.from.x), Math.abs(event.clientY - pointer.from.y)];
      if (Math.hypot(wide, high) < SURE_PX) return;
      clearTimeout(pointer.resting);
      if (pointer.touch && high > wide) return; // the page scrolls
      if (pointer.hit && this.free(pointer.hit.id)) this.take(pointer);
      else pointer.does = "look";
    }
    Object.assign(pointer, { x: event.clientX, y: event.clientY });
  }

  /** Two fingers: nearer and farther, and around. @param {PointerEvent} event @param {{x: number, y: number}} pointer */
  pinch(event, pointer) {
    const other = [...this.pointers.values()].find((one) => one !== pointer);
    if (!other || this.carried) return;
    const apart = (/** @type {number} */ x, /** @type {number} */ y) => Math.hypot(x - other.x, y - other.y);
    this.orbit.zoom(apart(pointer.x, pointer.y) / Math.max(1, apart(event.clientX, event.clientY)));
    this.orbit.turn((-(event.clientX - pointer.x) * TURN) / 2, ((event.clientY - pointer.y) * TURN) / 2);
  }

  /** @param {PointerEvent} event */
  up(event) {
    const pointer = this.pointers.get(event.pointerId);
    this.pointers.delete(event.pointerId);
    if (!pointer) return;
    clearTimeout(pointer.resting);
    if (pointer.does === "take") this.letGo();
    else if (pointer.does === "nothing" && Math.hypot(event.clientX - pointer.from.x, event.clientY - pointer.from.y) < SURE_PX) this.chosen.value = pointer.hit?.id ?? null;
  }

  /** The page took the finger for scrolling. @param {PointerEvent} event */
  cancelled(event) {
    const pointer = this.pointers.get(event.pointerId);
    this.pointers.delete(event.pointerId);
    clearTimeout(pointer?.resting);
    if (pointer?.does === "take") this.letGo();
  }

  /** @param {PointerEvent} event */
  point(event) {
    if (event.pointerType === "touch") return;
    const hit = this.picture.hit(...this.share(event));
    this.pointed.value = hit?.id ?? null;
  }

  /** @param {WheelEvent} event */
  wheel(event) {
    if (this.carried) {
      event.preventDefault();
      this.raise(-Math.sign(event.deltaY) * STEP.lift);
    } else if (event.ctrlKey || !this.orbit.atHome) {
      event.preventDefault();
      this.orbit.zoom(Math.exp(event.deltaY * 0.0015));
    }
  }

  // --- what the hand does ---

  /** @param {{does: string, hit: any, x: number, y: number}} pointer */
  take(pointer) {
    pointer.does = "take";
    this.hold(pointer.hit.id, pointer.hit.point);
    if (this.pointers.size) navigator.vibrate?.(10);
  }

  /** @param {string} id @param {THREE.Vector3} [point] where on it; its middle when nobody says */
  hold(id, point) {
    const { thing } = this.picture.its[id];
    const { x, y, z, w } = thing.quaternion;
    const pos = thing.position.clone();
    this.live.remember();
    this.carried = { id, pos: pos.clone(), quat: [w, x, y, z], point: (point ?? pos).clone().sub(pos), ground: this.ground(pos), lift: HOVER, way: [] };
    this.carried.pos.z += HOVER;
    this.chosen.value = this.held.value = id;
    this.send();
  }

  /** The height of what stands still below a place. @param {THREE.Vector3} pos */
  ground(pos) {
    return this.picture.ground(pos.x, pos.y);
  }

  send() {
    const { id, pos, quat } = /** @type {Carried} */ (this.carried);
    this.live.aim = { id, pos: pos.toArray(), quat };
  }

  /** Bring it below the pointer, at the height at which it was taken. @param {number} x @param {number} y */
  aim(x, y) {
    const its = this.carried;
    if (!its) return;
    const sight = this.picture.sight(x, y);
    const height = its.pos.z + its.point.z;
    const eye = sight.origin;
    const far = REACH * this.orbit.home.far;
    const there = sight.direction.z < -1e-3 ? (height - eye.z) / sight.direction.z : Infinity;
    const place = eye.clone().addScaledVector(sight.direction, Math.min(there > 0 ? there : Infinity, far));
    this.bring(place.x - its.point.x, place.y - its.point.y);
  }

  /** @param {number} x m @param {number} y m */
  bring(x, y) {
    const its = /** @type {Carried} */ (this.carried);
    its.pos.setX(x).setY(y);
    const ground = this.ground(its.pos);
    its.pos.z += ground - its.ground;
    its.ground = ground;
    its.way.push({ at: performance.now(), pos: its.pos.clone() });
    this.send();
  }

  /** @param {number} by m */
  raise(by) {
    const its = this.carried;
    if (!its) return;
    const lift = Math.max(HOVER, its.lift + by);
    its.pos.z += lift - its.lift;
    its.lift = lift;
    its.way = [];
    this.send();
  }

  /** Around the upright line through it. @param {number} by rad */
  spin(by) {
    if (!this.carried) return;
    this.carried.quat = after(fromVector([0, 0, by]), this.carried.quat);
    this.send();
  }

  /** What the hand leaves behind flies on only when it was really thrown. */
  letGo() {
    const its = this.carried;
    if (!its) return;
    clearTimeout(this.waiting);
    const now = performance.now();
    const way = its.way.filter(({ at }) => now - at < FLING.within_ms);
    const speed = new THREE.Vector3();
    if (way.length > 1) speed.copy(way[way.length - 1].pos).sub(way[0].pos).divideScalar(Math.max((now - way[0].at) / 1000, 0.03));
    speed.setZ(0);
    const thrown = speed.length() > FLING.least ? speed.clampLength(0, FLING.most).toArray() : [0, 0, 0];
    this.carried = null;
    this.held.value = null;
    this.live.letGo(thrown);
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
    const turn = { q: STEP.turn, e: -STEP.turn, Q: STEP.turn, E: -STEP.turn }[event.key];
    if (!way && lift === undefined && turn === undefined) return false;
    if (!this.carried) this.hold(id);
    if (way) this.shift(way[0], way[1]);
    if (lift !== undefined) this.raise(lift);
    if (turn !== undefined) this.spin(turn);
    clearTimeout(this.waiting);
    if ((this.carried?.lift ?? 0) <= HOVER) this.waiting = setTimeout(() => this.letGo(), LET_GO_MS);
    return true;
  }

  /** To the right and away from the eye, whichever way one looks. @param {number} right m @param {number} away m */
  shift(right, away) {
    const its = /** @type {Carried} */ (this.carried);
    const ahead = new THREE.Vector3(0, 0, -1).transformDirection(this.picture.eye.matrixWorld).setZ(0).normalize();
    this.bring(its.pos.x + ahead.y * right + ahead.x * away, its.pos.y - ahead.x * right + ahead.y * away);
    its.way = [];
  }
}
