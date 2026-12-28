// The stage of what is tried out: the run beside the video, both at the same moment. The film is that of the tab Compare, and so is the way
// in which two pictures are laid beside or over each other; the run is drawn while the film plays.

import { computed, effect, signal } from "@preact/signals";
import { html } from "htm/preact";
import { useEffect, useMemo, useRef } from "preact/hooks";
import { Line } from "../../stage/both.js";
import { useHands } from "../../stage/hands.js";
import { onLine } from "../../stage/moments.js";
import { beginOf, laid, paint, WHOLE } from "../../stage/pair.js";
import { filmPlayer, noPlayer } from "../../stage/player.js";
import { say, t } from "../../state.js";
import { Menu, Segmented, Transport } from "../../ui/parts.js";
import { motionOf, Painter } from "./painter.js";
import { about, alone, isBefore, lay, other, range, runs, shown } from "./runs.js";
import { Unfolds, written } from "./values.js";

/** @typedef {import("../../api.js").Scene} Scene */

const LOOKS = /** @type {const} */ ([
  { value: "over", word: "compare.over", icon: "wipe" },
  { value: "beside", word: "compare.beside", icon: "beside" },
]);
const [REAL, SIMULATED] = [0, 1]; // the sides of the film in Compare, the first at its upper edge and the second at its lower one

const look = signal(/** @type {"over" | "beside"} */ ("over"));
const line = signal(0.5);
let lined = ""; // the scene that the line was set for
const room = signal(/** @type {[number, number]} */ ([0, 0])); // of the stage, in CSS pixels
export const player = signal(/** @type {import("../../stage/player.js").FilmPlayer | null} */ (null));
/** Why the run is not in the picture: null, it is; else a sentence, empty while it is on its way. */
const missing = signal(/** @type {string | null} */ (""));
/** Whether the film can be played: the server makes it when somebody first asks for it. */
const filmThere = signal(false);

/** The world that a try is drawn in: that of its scene, unless things were added, taken away or enlarged. @param {string} scene @param {string} id */
export const worldOf = (scene, id) => (alone.peek()?.id === id && alone.peek()?.own_world ? `api/tries/${id}` : `api/scenes/${scene}`);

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
  if (lined !== scene.id) line.value = film.middle; // where things move, so that both sides have something to show
  lined = scene.id;

  useEffect(() => {
    const over = new AbortController();
    const [width, height] = film.size;
    const both = document.createElement("canvas"); // the left side above the right one, as `paint` wants it, and no larger than it is shown
    const g = /** @type {CanvasRenderingContext2D} */ (both.getContext("2d", { alpha: false }));
    let size = /** @type {[number, number]} */ ([width, height]);
    /** What each side shows: a half of the film, or a run and who draws it. @typedef {{half: number | null, motion?: import("./motion.js").Motion, painter?: Painter}} Side */
    const sides = /** @type {[Side, Side]} */ ([{ half: REAL }, { half: SIMULATED }]);
    const painters = /** @type {Map<string, Promise<Painter>>} */ (new Map());
    let picture = /** @type {CanvasImageSource | null} */ (null);
    let asked = 0;

    /** Both sides change together, or one would see two different moments. A side whose picture is not there stays empty. */
    const draw = () => {
      asked = 0;
      const computing = range.peek()?.state === "running";
      if (sides.some(({ painter }) => painter && !painter.rested(computing))) return void soon();
      const at = film.t0 + (player.peek()?.at.peek() ?? 0);
      const plays = player.peek()?.playing.peek();
      sides.forEach(({ half, motion, painter }, k) => {
        if (motion && painter) g.drawImage(painter.draw(motion, at, plays), 0, k * size[1], ...size);
        else if (half !== null && picture) g.drawImage(picture, 0, beginOf(picture, half, film.size), width, height, 0, k * size[1], ...size);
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
      room.value = [clientWidth, clientHeight];
      const [{ whole }] = laid(look.peek(), room.peek(), film.size, WHOLE);
      const share = Math.min(1, (whole.width * devicePixelRatio) / width);
      size = [Math.round(width * share), Math.round(height * share)];
      [both.width, both.height] = [size[0], 2 * size[1]];
      painters.forEach((made) => made.then((painter) => painter.resize(size), () => {}));
      soon();
    };

    filmThere.value = false;
    const its = filmPlayer(video.current, { ...film, address: film.both }, (next) => {
      picture = next;
      filmThere.value = true;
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
    // What each side shows, whenever another run is asked for. One that is still on its way comes when it is done. The scene as it was is in the
    // film of Compare: that is there at once, until the same hands that draw the tries have drawn it, too.
    const chosen = [other, shown].map((which, k) => {
      const ready = computed(() => Boolean(which.value && isDone(which.value))); // changes once, however often the server is asked
      const filmed = computed(() => (which.value ? (isBefore(which.value) ? SIMULATED : null) : k ? SIMULATED : REAL));
      return effect(() => {
        const [id, half] = [which.value, filmed.value];
        const late = new AbortController();
        sides[k] = { half };
        if (k) missing.value = half === null ? "" : null;
        soon();
        if (!id || !ready.value) return;
        const gone = AbortSignal.any([over.signal, late.signal]);
        Promise.all([motionOf(`api/tries/${id}/motion.bin`, gone), painterOf(worldOf(scene.id, id))]).then(([motion, painter]) => {
          if (gone.aborted) return;
          sides[k] = { half, motion, painter };
          if (k) missing.value = null;
          soon();
        }, (error) => {
          if (k && half === null && !gone.aborted) missing.value = error.say ? say(error.say) : t("lab.no_picture");
        });
        return () => late.abort();
      });
    });
    const slid = effect(() => {
      line.value;
      its.playing.value; // what stands still is drawn once more, as sharp as it can be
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

  const [wide] = room.value;
  const put = (/** @type {number} */ to) => (line.value = Math.min(1, Math.max(0, to)));
  const slide = (/** @type {number} */ x) => put(x / wide);
  const wipes = look.value === "over";
  const held = useHands({ slide: wipes ? slide : undefined });
  return html`
    <video ref=${video} class="decoded" aria-hidden="true"></video>
    <div class="compare-hands" ...${held}>
      <canvas ref=${canvas} class=${`lab-picture ${look.value}`} role="img" aria-label=${t("lab.picture")}></canvas>
      ${wipes && html`<${Line} at=${line.value} put=${put} />`}
    </div>
    ${wide > 0 && html`<${Sides} scene=${scene} />`}
    ${!filmThere.value && html`<p class="compare-wait" role="status"><span class="spin"></span>${t("both.preparing")}</p>`}
  `;
}

/** What a run is called on the stage: the value that it has, or what it is. @param {string | null} id */
export function called(id) {
  if (isBefore(id)) return t("lab.before");
  const run = runs.value.find((one) => one.id === id);
  return run ? written(/** @type {import("./runs.js").Range} */ (range.value).vary, run.value) : (alone.value?.name ?? t("lab.this_try"));
}

/** @param {boolean} drawn whether the video itself was made by a program */
export const calledVideo = (drawn) => t(drawn ? "stage.drawn" : "stage.real");

/** What each side shows, on its own picture and cut off at the line; on the left another run can take the place of the video. @param {{scene: Scene}} props */
function Sides({ scene: { drawn, film } }) {
  const original = about.value?.original;
  const done = runs.value.filter(({ state }) => state === "done").map(({ id }) => id);
  if (original?.state === "done" && !done.some(isBefore)) done.unshift(original.id);
  const items = [
    { say: calledVideo(drawn), checked: other.value === null, onPress: () => lay(null) },
    ...done.map((id) => ({ say: called(id), checked: other.value === id, onPress: () => lay(id) })),
  ];
  const at = line.value * room.value[0];
  const [one, two] = laid(look.value, room.value, film.size, WHOLE).map(({ pane }) => pane);
  const [left, right] = (two ? [one, two] : [{ ...one, width: at }, { ...one, x: at, width: one.width - at }]).map(
    ({ x, y, width, height }) => `left: ${x}px; top: ${y}px; width: ${width}px; height: ${height}px`,
  );
  return html`
    <div class="lab-side" style=${left}><${Menu} kind="film" items=${items}><${Unfolds}>${other.value ? called(other.value) : calledVideo(drawn)}<//><//></div>
    <div class="lab-side" style=${right}>
      <span class="stage-tag right">${called(shown.value)} \u00b7 ${t("stage.exact")}</span>
      ${missing.value !== null && html`<p class="lab-missing" role="status">${missing.value || html`<span class="spin"></span>`}</p>`}
    </div>
  `;
}

/** Below the stage: time, and how both sides lie. @param {{scene: Scene}} props */
export function Time({ scene }) {
  const moments = useMemo(() => onLine(scene), [scene]);
  const none = useMemo(() => noPlayer(scene.film), [scene]); // stands there from the start, or all below it would move
  return html`
    <${Transport} player=${player.value ?? none} moments=${moments}>
      <${Segmented} label=${t("compare.look")} value=${look.value} onChange=${(/** @type {any} */ to) => (look.value = to)}
        options=${LOOKS.map(({ value, word, icon }) => ({ value, icon, say: t(word) }))} />
    <//>
  `;
}
