// The runs of a range as small moving pictures in one row behind the video, all at the same moment: from just before the first thing happens to
// just after the last one, over and over.
//
// Every picture is drawn once and kept, so that a row of them costs no more than turning its pages.

import { signal } from "@preact/signals";
import { html } from "htm/preact";
import { useEffect, useRef } from "preact/hooks";
import { say, t } from "../../state.js";
import { apart } from "./chart.js";
import { motionOf, Painter } from "./painter.js";
import { choose, lay, measure, range, runs, shown } from "./runs.js";
import { written } from "./values.js";

/** @typedef {import("../../api.js").Scene} Scene */
/** @typedef {import("./runs.js").Run} Run */
/** @typedef {{canvas: HTMLCanvasElement, pages: Set<number>}} Reel the pages of a film side by side, and those of them that are drawn */

const SMALL = /** @type {[number, number]} */ ([192, 108]);
const PAGES = 16;
const PAGE_MS = 110;
const LAST_STAYS = 6; // pages: one looks longest at how it ends
const ORDER = [PAGES - 1, ...Array(PAGES - 1).keys()]; // how it ends is drawn first
const BEFORE_S = 0.1; // as the film is played
const AFTER_S = 0.4;
const VIDEO = "video"; // the name of its reel among those of the runs

const reels = signal(/** @type {Map<string, Reel>} */ (new Map())); // a new map whenever one more reel has its first page
const undrawn = signal(false); // this browser cannot draw the runs: then there is no row, the chart says the same without pictures

/** Draws what the rows show, as long as the view is open. @param {Scene} scene */
export function useReels(scene) {
  const its = range.value;
  useEffect(() => {
    reels.value = new Map();
    undrawn.value = false;
  }, [scene.id]);
  useEffect(() => {
    if (!its) return;
    const over = new AbortController();
    copy(scene, over.signal).catch(() => {}); // the runs have their pictures all the same
    draw(scene, over.signal).catch(() => (undrawn.value ||= !over.signal.aborted));
    return () => over.abort();
  }, [its?.id, its?.state]);
}

/** @param {{phone?: boolean}} props `phone`: the row that stands in the sheet there, under the chart */
export function Strip({ phone = false }) {
  const its = range.value;
  const box = useRef(/** @type {any} */ (null));
  useEffect(() => {
    const still = matchMedia("(prefers-reduced-motion: reduce)").matches;
    const turn = () => {
      if (document.hidden || !box.current?.checkVisibility()) return;
      const page = still ? PAGES - 1 : Math.min(PAGES - 1, Math.floor(performance.now() / PAGE_MS) % (PAGES + LAST_STAYS));
      for (const canvas of box.current.querySelectorAll("canvas")) {
        const reel = reels.peek().get(canvas.dataset.reel);
        if (reel) canvas.getContext("2d").drawImage(reel.canvas, (reel.pages.has(page) ? page : PAGES - 1) * SMALL[0], 0, ...SMALL, 0, 0, ...SMALL);
      }
    };
    const pages = setInterval(turn, PAGE_MS);
    return () => clearInterval(pages);
  }, []);
  if (!its || undrawn.value) return null;
  return html`
    <ul ref=${box} class=${`lab-strip${phone ? " phone" : ""}`} aria-label=${t("lab.runs")}>
      <li><button type="button" class="lab-tile" onClick=${() => lay(null)}><${Moving} name=${VIDEO} waits=${true} /><b>${t("common.video")}</b><small>${t("lab.to_match")}</small></button></li>
      ${runs.value.map((run) => html`<${Tile} key=${run.id} run=${run} its=${its} />`)}
    </ul>
  `;
}

/** @param {{run: Run, its: import("./runs.js").Range}} props */
function Tile({ run, its }) {
  const near = its.nearest[measure.value];
  const best = near && near.kind !== "flat" && near.values.includes(run.value);
  const far = run.far?.[measure.value] ?? null;
  const done = run.state === "done";
  const says =
    done ? (far === null ? "\u2013" : apart(far))
    : t(run.state === "running" ? "lab.running" : run.state === "waiting" ? "lab.waiting" : run.state === "failed" ? "lab.broke" : "lab.not_run");
  return html`
    <li>
      <button type="button" class="lab-tile" aria-pressed=${run.id === shown.value} aria-disabled=${!done || undefined} title=${run.why ? say(run.why) : undefined}
        onClick=${() => done && choose(run.id)}>
        <${Moving} name=${done ? run.id : null} waits=${done || run.state === "running"}>
          ${best ? html`<span class="lab-mark best">${t(near.kind === "differs" ? "lab.farthest_here" : "lab.nearest_here")}</span>` : run.id === its.own.id && html`<span class="lab-mark">${t("lab.before")}</span>`}
        <//>
        <b>${written(its.vary, run.value)}</b>
        <small>${says}</small>
      </button>
    </li>
  `;
}

/** @param {{name: string | null, waits: boolean, children?: any}} props */
function Moving({ name, waits, children }) {
  return html`
    <span class="lab-reel">
      ${name && html`<canvas data-reel=${name} width=${SMALL[0]} height=${SMALL[1]}></canvas>`}
      ${waits && !(name && reels.value.has(name)) && html`<span class="spin"></span>`}
      ${children}
    </span>
  `;
}

/** @param {string} name @param {number} page @param {CanvasImageSource} picture @param {[number, number]} size of the picture */
function put(name, page, picture, size) {
  const reel = reels.peek().get(name) ?? { canvas: Object.assign(document.createElement("canvas"), { width: PAGES * SMALL[0], height: SMALL[1] }), pages: new Set() };
  const g = /** @type {CanvasRenderingContext2D} */ (reel.canvas.getContext("2d", { alpha: false }));
  g.drawImage(picture, 0, 0, ...size, page * SMALL[0], 0, ...SMALL);
  reel.pages.add(page);
  if (reel.pages.size === 1) reels.value = new Map(reels.peek()).set(name, reel);
}

/** The pages of every run as the runs come. @param {Scene} scene @param {AbortSignal} over */
async function draw(scene, over) {
  /** The page that is wanted most. */
  const next = () => {
    const done = runs.peek().filter(({ state }) => state === "done");
    for (const page of ORDER) for (const { id } of done) if (!reels.peek().get(id)?.pages.has(page)) return { id, page };
  };
  if (!next() && range.peek()?.state !== "running") return;
  const painter = await Painter.open(`api/scenes/${scene.id}`, SMALL, over);
  const motions = /** @type {Map<string, import("./motion.js").Motion>} */ (new Map());
  const [from, to] = await when(scene, over);
  try {
    while (!over.aborted) {
      const [wanted, computing] = [next(), range.peek()?.state === "running"];
      if (!wanted && !computing) return;
      await new Promise((done) => requestAnimationFrame(done));
      const isLast = wanted?.page === PAGES - 1; // how it ends is there at once
      if (!wanted || !(isLast ? painter.ready() : painter.rested(computing))) continue;
      const { id, page } = wanted;
      if (!motions.has(id)) motions.set(id, await motionOf(`api/tries/${id}/motion.bin`, over));
      put(id, page, painter.draw(/** @type {import("./motion.js").Motion} */ (motions.get(id)), from + ((to - from) * page) / (PAGES - 1)), SMALL);
    }
  } finally {
    painter.close();
  }
}

/** The pages of the video itself. @param {Scene} scene @param {AbortSignal} over */
async function copy({ film, ...scene }, over) {
  const missing = ORDER.filter((page) => !reels.peek().get(VIDEO)?.pages.has(page));
  if (!missing.length) return;
  const video = Object.assign(document.createElement("video"), { muted: true, preload: "auto", src: film.both }); // the real side is its upper half
  over.addEventListener("abort", () => video.removeAttribute("src"));
  const [from, to] = await when({ film, ...scene }, over);
  for (const page of missing) {
    const there = new Promise((done, fail) => {
      video.addEventListener("seeked", done, { once: true });
      for (const [what, event] of /** @type {const} */ ([[video, "error"], [over, "abort"]])) what.addEventListener(event, fail, { once: true });
    });
    const picture = Math.round((from + ((to - from) * page) / (PAGES - 1) - film.t0) * film.fps);
    video.currentTime = (picture + 0.5) / film.plays;
    await there;
    put(VIDEO, page, video, film.size);
  }
}

/** From just before the first thing moves in the scene as it was to just after the last has come to rest, in clip time. What is moved from
 * outside does not count: it may go round long before it touches anything. @param {Pick<Scene, "id" | "film" | "things">} scene @param {AbortSignal} over
 * @returns {Promise<[number, number]>} */
async function when({ id, film, things }, over) {
  const motion = await motionOf(`api/scenes/${id}/motion.bin`, over);
  const [from, to] = motion.moves(things.filter(({ role }) => role === "dynamic").map((thing) => thing.id));
  const slower = film.fps / film.plays;
  return [Math.max(film.t0, from - BEFORE_S / slower), Math.min(film.t0 + (film.frames - 1) / film.fps, to + AFTER_S / slower)];
}
