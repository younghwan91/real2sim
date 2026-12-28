// The stage of what is tried out: the run beside the video, both at the same moment. The film is that of the tab Compare, and so is the way
// in which two pictures are laid beside or over each other; the run is drawn while the film plays.

import { computed, effect, signal } from "@preact/signals";
import { html } from "htm/preact";
import { useEffect, useRef } from "preact/hooks";
import { useHands } from "../../stage/hands.js";
import { laid, paint, WHOLE } from "../../stage/pair.js";
import { filmPlayer } from "../../stage/player.js";
import { say, t } from "../../state.js";
import { Menu, Segmented, Transport } from "../../ui/parts.js";
import { Motion, Painter } from "./painter.js";
import { about, alone, lay, other, range, runs, shown } from "./runs.js";
import { Unfolds, written } from "./values.js";

/** @typedef {import("../../api.js").Scene} Scene */

const LINE_STEP = 0.02;
const LOOKS = /** @type {const} */ ([
  { value: "beside", word: "compare.beside", icon: "beside" },
  { value: "over", word: "compare.over", icon: "wipe" },
]);

const look = signal(/** @type {"beside" | "over"} */ ("beside"));
const line = signal(0.5);
export const player = signal(/** @type {import("../../stage/player.js").FilmPlayer | null} */ (null));
/** Why the run is not in the picture: null, it is; else a sentence, empty while it is on its way. */
const missing = signal(/** @type {string | null} */ (""));

/** The world that a try is drawn in: that of its scene, unless things were added, taken away or enlarged. @param {string} scene @param {string} id */
export const worldOf = (scene, id) => (alone.peek()?.id === id && alone.peek()?.own_world ? `/api/tries/${id}` : `/api/scenes/${scene}`);

/** Whether the motion of a try can be fetched. @param {string} id */
function isDone(id) {
  if (id === about.value?.original.id) return about.value.original.state === "done";
  return alone.value?.id === id ? alone.value.state === "done" : runs.value.some((run) => run.id === id && run.state === "done");
}

/** @param {{scene: Scene}} props */
export function Picture({ scene }) {
  const canvas = useRef(/** @type {any} */ (null));
  const video = useRef(/** @type {any} */ (null));
  const { film } = scene;

  useEffect(() => {
    const over = new AbortController();
    const [width, height] = film.size;
    const both = document.createElement("canvas"); // the left side above the right one, as `paint` wants it, and no larger than it is shown
    const g = /** @type {CanvasRenderingContext2D} */ (both.getContext("2d", { alpha: false }));
    let size = /** @type {[number, number]} */ ([width, height]);
    /** @type {{film: boolean, motion: Motion | null, painter: Painter | null}[]} */
    const sides = [{ film: true, motion: null, painter: null }, { film: false, motion: null, painter: null }];
    const painters = /** @type {Map<string, Promise<Painter>>} */ (new Map());
    let picture = /** @type {CanvasImageSource | null} */ (null);
    let asked = 0;

    /** Both sides change together, or one would see two different moments. A side whose picture is not there stays empty. */
    const draw = () => {
      asked = 0;
      const computing = range.peek()?.state === "running";
      if (sides.some(({ painter }) => painter && !painter.rested(computing))) return void soon();
      const at = film.t0 + (player.peek()?.at.peek() ?? 0);
      sides.forEach((side, k) => {
        if (side.motion && side.painter) g.drawImage(side.painter.draw(side.motion, at), 0, k * size[1], ...size);
        else if (side.film && picture) g.drawImage(picture, 0, 0, width, height, 0, k * size[1], ...size);
        else g.clearRect(0, k * size[1], ...size);
      });
      paint(canvas.current, both, size, { look: look.peek(), line: line.peek(), eye: WHOLE });
    };
    const soon = () => (asked ||= requestAnimationFrame(draw));

    const fit = () => {
      const { clientWidth, clientHeight } = canvas.current;
      if (!clientWidth || !clientHeight) return; // not laid out yet, or away
      canvas.current.width = Math.round(clientWidth * devicePixelRatio);
      canvas.current.height = Math.round(clientHeight * devicePixelRatio);
      const [{ whole }] = laid(look.peek(), [clientWidth, clientHeight], film.size, WHOLE);
      const share = Math.min(1, (whole.width * devicePixelRatio) / width);
      size = [Math.round(width * share), Math.round(height * share)];
      [both.width, both.height] = [size[0], 2 * size[1]];
      painters.forEach((made) => made.then((painter) => painter.resize(size), () => {}));
      soon();
    };

    const its = filmPlayer(video.current, { address: film.both, fps: film.fps, frames: film.frames }, (next) => {
      picture = next;
      soon();
    });
    player.value = its;
    const first = Object.assign(new Image(), { src: film.first });
    first.onload = () => {
      picture ??= first;
      soon();
    };

    /** @param {string} address */
    const painterOf = (address) => {
      if (!painters.has(address)) painters.set(address, Painter.open(address, size, over.signal));
      return /** @type {Promise<Painter>} */ (painters.get(address));
    };
    // What each side shows, whenever another run is asked for. One that is still on its way comes when it is done.
    const chosen = [other, shown].map((which, k) => {
      const ready = computed(() => Boolean(which.value && isDone(which.value))); // changes once, however often the server is asked
      return effect(() => {
        const id = which.value;
        const late = new AbortController();
        sides[k] = { film: k === 0 && !id, motion: null, painter: null };
        if (k) missing.value = "";
        soon();
        if (!id || !ready.value) return;
        const gone = AbortSignal.any([over.signal, late.signal]);
        Promise.all([Motion.of(`/api/tries/${id}/motion.bin`, gone), painterOf(worldOf(scene.id, id))]).then(([motion, painter]) => {
          if (gone.aborted) return;
          sides[k] = { film: false, motion, painter };
          if (k) missing.value = null;
          soon();
        }, (error) => gone.aborted || (missing.value = error.code === "bends" ? t("lab.bends") : error.say ? say(error.say) : t("lab.no_picture")));
        return () => late.abort();
      });
    });
    const slid = effect(() => {
      line.value;
      soon();
    });
    const turned = effect(() => {
      look.value;
      fit();
    });
    const seen = new ResizeObserver(fit);
    seen.observe(canvas.current);
    if (!matchMedia("(prefers-reduced-motion: reduce)").matches) its.play();

    return () => {
      over.abort();
      [slid, turned, ...chosen].forEach((end) => end());
      seen.disconnect();
      cancelAnimationFrame(asked);
      its.end();
      painters.forEach((made) => made.then((painter) => painter.close(), () => {}));
      player.value = null;
    };
  }, [scene.id]);

  const slide = (/** @type {number} */ x) => (line.value = Math.min(1, Math.max(0, x / canvas.current.clientWidth)));
  const wipes = look.value === "over";
  const held = useHands({ slide: wipes ? slide : undefined });
  return html`
    <video ref=${video} hidden></video>
    <canvas ref=${canvas} class="lab-picture" role="img" aria-label=${t("lab.picture")} ...${held}></canvas>
    <${Sides} drawn=${scene.drawn} />
    ${missing.value !== null && html`<p class="lab-missing" role="status">${missing.value || html`<span class="spin"></span>`}</p>`}
    ${wipes && html`<${Line} />`}
  `;
}

/** What a run is called on the stage: the value that it has, or what it is. @param {string | null} id */
export function called(id) {
  const its = range.value;
  if (id === about.value?.original.id || id === its?.own.id) return t("lab.before");
  const run = its && runs.value.find((one) => one.id === id);
  return run ? written(its.vary, run.value) : (alone.value?.name ?? t("lab.this_try"));
}

/** @param {boolean} drawn whether the video itself was made by a program */
export const calledVideo = (drawn) => t(drawn ? "stage.drawn" : "stage.real");

/** What each side shows; on the left another run can take the place of the video. @param {{drawn: boolean}} props */
function Sides({ drawn }) {
  const original = about.value?.original;
  const done = runs.value.filter(({ state }) => state === "done").map(({ id }) => id);
  if (original?.state === "done" && !done.includes(original.id)) done.unshift(original.id);
  const items = [
    { say: calledVideo(drawn), checked: other.value === null, onPress: () => lay(null) },
    ...done.map((id) => ({ say: called(id), checked: other.value === id, onPress: () => lay(id) })),
  ];
  return html`
    <div class="lab-side"><${Menu} kind="film" items=${items}><${Unfolds}>${other.value ? called(other.value) : calledVideo(drawn)}<//><//></div>
    <span class="stage-tag right">${called(shown.value)} · ${t("stage.exact")}</span>
  `;
}

/** The line between both sides, for the arrow keys; mouse and fingers slide it on the picture itself. */
function Line() {
  const percent = Math.round(line.value * 100);
  const press = (/** @type {KeyboardEvent} */ event) => {
    const by = { ArrowLeft: -LINE_STEP, ArrowRight: LINE_STEP, PageUp: 5 * LINE_STEP, PageDown: -5 * LINE_STEP }[event.key];
    if (!by) return;
    event.preventDefault();
    line.value = Math.min(1, Math.max(0, line.value + by));
  };
  return html`<div class="lab-line-over" style=${`--line: ${line.value}`} role="slider" tabindex="0" aria-label=${t("both.line")} aria-valuemin="0" aria-valuemax="100"
    aria-valuenow=${percent} aria-valuetext=${t("both.line_at", { n: percent })} onKeyDown=${press}></div>`;
}

/** Below the stage: time, and how both sides lie. @param {{scene: Scene}} props */
export function Time({ scene }) {
  if (!player.value) return null;
  return html`
    <${Transport} player=${player.value} moments=${scene.moments}>
      <${Segmented} label=${t("compare.look")} value=${look.value} onChange=${(/** @type {any} */ to) => (look.value = to)}
        options=${LOOKS.map(({ value, word, icon }) => ({ value, icon, say: t(word) }))} />
    <//>
  `;
}
