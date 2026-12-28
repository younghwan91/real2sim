// Where one looks from: first the film's own camera, then anywhere around the things, and back with one press.

import * as THREE from "three";

const LOW = 0.06; // rad above the table, at least: from below there is nothing to see
const HIGH = 1.5; // rad, at most
const NEAR = 0.35; // times the film's distance
const FAR = 2.5;
const BACK_MS = 600;
const UP = new THREE.Vector3(0, 0, 1);

export class Orbit {
  /** @param {THREE.Matrix4} film world from eye @param {THREE.Vector3} middle of the things @param {(pose: THREE.Matrix4) => void} look */
  constructor(film, middle, look) {
    this.film = film;
    this.look = look;
    const [eye, turn, one] = [new THREE.Vector3(), new THREE.Quaternion(), new THREE.Vector3()];
    film.decompose(eye, turn, one);
    const ahead = new THREE.Vector3(0, 0, -1).applyQuaternion(turn);
    // One turns around what the film looks at, as far away as the things are: so nothing jumps when one begins
    this.target = eye.clone().addScaledVector(ahead, middle.clone().sub(eye).dot(ahead));
    const from = eye.clone().sub(this.target);
    this.home = { around: Math.atan2(from.y, from.x), up: Math.asin(from.z / from.length()), far: from.length() };
    this.now = { ...this.home };
    this.atHome = true;
    this.going = 0;
  }

  /** @param {number} around rad @param {number} up rad */
  turn(around, up) {
    this.now.around += around;
    this.now.up = Math.min(HIGH, Math.max(LOW, this.now.up + up));
    this.show();
  }

  /** @param {number} times above 1: farther away */
  zoom(times) {
    this.now.far = Math.min(FAR * this.home.far, Math.max(NEAR * this.home.far, this.now.far * times));
    this.show();
  }

  show() {
    cancelAnimationFrame(this.going);
    this.atHome = false;
    this.look(this.pose());
  }

  pose() {
    const { around, up, far } = this.now;
    const eye = new THREE.Vector3(Math.cos(up) * Math.cos(around), Math.cos(up) * Math.sin(around), Math.sin(up)).multiplyScalar(far).add(this.target);
    return new THREE.Matrix4().lookAt(eye, this.target, UP).setPosition(eye);
  }

  /** Back to the film's own view. @param {boolean} [still] at once */
  back(still = false) {
    cancelAnimationFrame(this.going);
    const from = { ...this.now };
    from.around = this.home.around + ((((from.around - this.home.around + Math.PI) % (2 * Math.PI)) + 2 * Math.PI) % (2 * Math.PI)) - Math.PI; // the short way round
    const began = performance.now();
    const step = (/** @type {number} */ at) => {
      const share = still ? 1 : Math.min(1, Math.max(0, (at - began) / BACK_MS));
      const eased = 1 - (1 - share) ** 3;
      for (const key of /** @type {const} */ (["around", "up", "far"])) this.now[key] = from[key] + (this.home[key] - from[key]) * eased;
      if (share < 1) this.going = requestAnimationFrame(step);
      this.atHome = share === 1;
      this.look(share < 1 ? this.pose() : this.film);
    };
    step(began);
  }
}
