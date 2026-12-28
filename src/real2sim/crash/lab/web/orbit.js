// Where one looks from: around the car by dragging, nearer by wheel or two fingers, and to a named place by a press.

import * as THREE from "three";

const [LOW, HIGH] = [-1.5, 1.52]; // rad above the floor; from below one sees through it
const [NEAR, FAR] = [1.6, 16]; // m
const GO_MS = 700;
const UP = new THREE.Vector3(0, 0, 1);

/** @typedef {{around: number, up: number, far: number, at: [number, number, number]}} Look rad, rad, m, and what one looks at */

export class Orbit {
  /** @param {HTMLElement} stage @param {Look} look @param {() => void} changed */
  constructor(stage, look, changed) {
    this.now = structuredClone(look);
    this.changed = changed;
    this.going = 0;
    /** @type {() => void} */
    this.taken = () => {}; // somebody turns it by hand
    /** @type {Map<number, {x: number, y: number}>} */
    const down = new Map();
    const spread = () => {
      const [a, b] = [...down.values()];
      return Math.hypot(a.x - b.x, a.y - b.y);
    };
    stage.addEventListener("pointerdown", (event) => {
      if (event.button || /** @type {Element} */ (event.target).closest("button, input, a")) return;
      stage.setPointerCapture(event.pointerId);
      down.set(event.pointerId, { x: event.clientX, y: event.clientY });
      this.stop();
    });
    stage.addEventListener("pointermove", (event) => {
      const last = down.get(event.pointerId);
      if (!last) return;
      const before = down.size === 2 ? spread() : 0;
      const [x, y] = [event.clientX - last.x, event.clientY - last.y];
      down.set(event.pointerId, { x: event.clientX, y: event.clientY });
      this.taken();
      if (before) this.zoom(before / Math.max(spread(), 1));
      else if (event.shiftKey) this.shift(x / stage.clientHeight, y / stage.clientHeight);
      else this.turn((-3.2 * x) / stage.clientHeight, (2.4 * y) / stage.clientHeight);
    });
    for (const end of /** @type {const} */ (["pointerup", "pointercancel"])) stage.addEventListener(end, (event) => down.delete(event.pointerId));
    stage.addEventListener(
      "wheel",
      (event) => {
        event.preventDefault();
        this.stop();
        this.taken();
        this.zoom(Math.exp(event.deltaY * (event.deltaMode ? 0.04 : 0.0012)));
      },
      { passive: false },
    );
  }

  /** @param {number} around @param {number} up rad */
  turn(around, up) {
    this.now.around += around;
    this.now.up = Math.min(HIGH, Math.max(LOW, this.now.up + up));
    this.changed();
  }

  /** @param {number} times above 1: farther away */
  zoom(times) {
    this.now.far = Math.min(FAR, Math.max(NEAR, this.now.far * times));
    this.changed();
  }

  /** @param {number} right @param {number} down shares of the picture's height */
  shift(right, down) {
    const { around, far, at } = this.now;
    at[0] += right * far * 0.55 * Math.sin(around);
    at[1] -= right * far * 0.55 * Math.cos(around);
    at[2] = Math.min(1.6, Math.max(0, at[2] + down * far * 0.55));
    this.changed();
  }

  stop() {
    cancelAnimationFrame(this.going);
  }

  /** @param {Look} look @param {boolean} [still] at once */
  go(look, still = false) {
    this.stop();
    const from = structuredClone(this.now);
    from.around = look.around + (((((from.around - look.around + Math.PI) % (2 * Math.PI)) + 2 * Math.PI) % (2 * Math.PI)) - Math.PI); // the short way round
    const began = performance.now();
    const step = (/** @type {number} */ now) => {
      const share = still ? 1 : Math.min(1, Math.max(0, (now - began) / GO_MS));
      const eased = share < 0.5 ? 4 * share ** 3 : 1 - (2 - 2 * share) ** 3 / 2;
      const between = (/** @type {number} */ a, /** @type {number} */ b) => a + (b - a) * eased;
      this.now = {
        around: between(from.around, look.around),
        up: between(from.up, look.up),
        far: between(from.far, look.far),
        at: /** @type {[number, number, number]} */ (from.at.map((value, axis) => between(value, look.at[axis]))),
      };
      this.changed();
      if (share < 1) this.going = requestAnimationFrame(step);
    };
    step(began);
  }

  /** @param {THREE.PerspectiveCamera} camera @param {number} wider how much farther away a narrow picture has to be seen from */
  place(camera, wider) {
    const { around, up, far, at } = this.now;
    const middle = new THREE.Vector3(...at);
    const eye = new THREE.Vector3(Math.cos(up) * Math.cos(around), Math.cos(up) * Math.sin(around), Math.sin(up)).multiplyScalar(far * wider).add(middle);
    camera.position.copy(eye);
    camera.up.copy(UP);
    camera.lookAt(middle);
  }
}
