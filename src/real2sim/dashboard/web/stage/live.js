// The live scene as the page sees it: it asks the worker for exactly the time that has passed since the last picture, and keeps what can be undone.

import { signal } from "@preact/signals";
import { NOTHING } from "./model.js";

const LONGEST = 1 / 15; // s; after a longer wait the scene goes on slower instead of jumping
const MOST_UNDONE = 50;

/** @typedef {{ids: string[], poses: Float32Array, running: boolean, stopped: boolean, asleep: boolean, t: number}} Now */
/** @typedef {import("./engine.js").Moment} Moment */
/** @typedef {import("./model.js").Changes} Changes */

export class Live {
  /** @param {string} library @param {any} world @param {any} ways @param {(now: Now) => void} shown called with every new state */
  constructor(library, world, ways, shown) {
    this.shown = shown;
    this.worker = new Worker(new URL("./physics.js", import.meta.url), { type: "module" });
    /** @type {{done: (value: any) => void, fail: (error: Error) => void}[]} */
    this.waiting = [];
    this.worker.onmessage = ({ data }) => {
      const { done, fail } = /** @type {any} */ (this.waiting.shift());
      if (data.error) return fail(new Error(data.error));
      this.now.value = data.now;
      this.shown(data.now);
      done(data.value);
    };
    this.worker.onerror = (event) => this.waiting.splice(0).forEach(({ fail }) => fail(new Error(event.message)));
    this.now = signal(/** @type {Now | null} */ (null));
    this.changes = signal(NOTHING);
    this.rate = signal(1);
    this.undoable = signal(/** @type {Moment[]} */ ([]));
    this.aim = /** @type {{id: string, pos: number[], quat: number[]} | null} */ (null); // where the hand wants what it holds
    this.last = 0;
    this.busy = false;
    this.ready = this.ask("open", library, world, ways);
  }

  /** @param {string} call @param {any[]} args @returns {Promise<any>} */
  ask(call, ...args) {
    return new Promise((done, fail) => {
      this.waiting.push({ done, fail });
      this.worker.postMessage({ call, args });
    });
  }

  /** Once per picture, with the time of the picture in ms. */
  tick(/** @type {number} */ at) {
    const passed = Math.min((at - this.last) / 1000, LONGEST);
    this.last = at;
    if (this.busy) return;
    this.busy = true;
    if (this.aim) this.ask("hold", this.aim.id, this.aim.pos, this.aim.quat);
    this.ask("advance", passed * this.rate.peek()).finally(() => (this.busy = false));
  }

  /** Let go of what is held; time goes on. @param {number[]} speed m/s with which it flies on */
  letGo(speed) {
    this.aim = null;
    return this.ask("release", speed);
  }

  /** Remembers how it is now, for undo. */
  async remember() {
    const moment = await this.ask("save");
    this.undoable.value = [...this.undoable.peek(), moment].slice(-MOST_UNDONE);
  }

  async undo() {
    const moment = this.undoable.peek().at(-1);
    if (!moment) return;
    this.undoable.value = this.undoable.peek().slice(0, -1);
    this.changes.value = moment.changes;
    await this.ask("restore", moment);
  }

  close() {
    this.worker.terminate();
  }
}
