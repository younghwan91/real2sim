// The stage of what is tried out: the run beside the video, both at the same moment. The film is that of the tab Compare, and so is the way
// in which two pictures are laid beside or over each other; the run is drawn while the film plays.

import { effect, signal } from "@preact/signals";
import { html } from "htm/preact";
import { useEffect, useRef, useState } from "preact/hooks";
import { hands } from "../../stage/hands.js";
import { paint, panes, placed, WHOLE } from "../../stage/pair.js";
import { filmPlayer } from "../../stage/player.js";
import { t } from "../../state.js";
import { Lost, Menu, Segmented, Transport } from "../../ui/parts.js";
import { Motion, Painter } from "./painter.js";
import { about, lay, other, range, runs, shown } from "./runs.js";
import { Unfolds, written } from "./values.js";

const LINE_STEP = 0.02;
const LOOKS = /** @type {const} */ ([
  { value: "beside", word: "compare.beside", icon: "beside" },
  { value: "over", word: "compare.over", icon: "wipe" },
]);

const look = signal(/** @type {"beside" | "over"} */ ("beside"));
const line = signal(0.5);
export const player = signal(/** @type {import("../../stage/player.js").FilmPlayer | null} */ (null));

/** @param {{scene: import("../../api.js").Scene}} props */
export function Picture({ scene }) {
  const canvas = useRef(/** @type {any} */ (null));
  const video = useRef(/** @type {any} */ (null));
  const [trouble, setTrouble] = useState(/** @type {any} */ (null));
  const { film } = scene;

  useEffect(() => {
    const over = new AbortController();
    const [width, height] = film.size;
    const both = document.createElement("canvas"); // the video above the run, as `paint` wants it, and no larger than it is shown
    const g = /** @type {CanvasRenderingContext2D} */ (both.getContext("2d", { alpha: false }));
    let size = /** @type {[number, number]} */ ([width, height]);
    const sides = [null, null].map(() => ({ motion: /** @type {Motion | null} */ (null) })); // null: the film itself, or not there yet
    let painter = /** @type {Painter | null} */ (null);
    let picture = /** @type {CanvasImageSource | null} */ (null);
    let asked = 0;

    /** Both sides change together, or one would see two different moments. */
    const draw = () => {
      asked = 0;
      if (painter && !painter.rested(range.peek()?.state === "running")) return void soon();
      const at = film.t0 + (player.peek()?.at.peek() ?? 0);
      sides.forEach(({ motion }, side) => {
        if (motion && painter) g.drawImage(painter.draw(motion, at), 0, side * size[1], ...size);
        else if (picture) g.drawImage(picture, 0, 0, width, height, 0, side * size[1], ...size);
      });
      paint(canvas.current, both, size, { look: look.peek(), line: line.peek(), eye: WHOLE });
    };
    const soon = () => (asked ||= requestAnimationFrame(draw));
    const fit = () => {
      const { clientWidth, clientHeight } = canvas.current;
      if (!clientWidth || !clientHeight) return; // not laid out yet, or away
      canvas.current.width = Math.round(clientWidth * devicePixelRatio);
      canvas.current.height = Math.round(clientHeight * devicePixelRatio);
      const [pane] = panes(look.peek(), clientWidth, clientHeight);
      const share = Math.min(1, (placed(pane, film.size, WHOLE).width * devicePixelRatio) / width);
      size = [Math.round(width * share), Math.round(height * share)];
      [both.width, both.height] = [size[0], 2 * size[1]];
      painter?.resize(size);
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

    Painter.open(`/api/scenes/${scene.id}`, size, over.signal).then((made) => {
      if (over.signal.aborted) return made.close();
      painter = made;
      fit();
    }, (error) => over.signal.aborted || setTrouble(error));

    // The motions of both sides, whenever another run is asked for. A run that is still on its way comes when it is done.
    const chosen = [other, shown].map((which, side) =>
      effect(() => {
        const id = which.value;
        const done = !id || id === about.value?.original.id ? about.value?.original.state === "done" : runs.value.some((run) => run.id === id && run.state === "done");
        if (!id) sides[side].motion = null;
        if (!id || !done) return void soon();
        const late = new AbortController();
        Motion.of(`/api/tries/${id}/motion.bin`, AbortSignal.any([over.signal, late.signal])).then((motion) => {
          sides[side].motion = motion;
          soon();
        }, () => late.signal.aborted || over.signal.aborted || setTrouble({ say: { en: t("lab.no_motion"), ko: t("lab.no_motion") } }));
        return () => late.abort();
      }),
    );
    const slid = effect(() => {
      line.value;
      soon();
    });
    const laid = effect(() => {
      look.value;
      fit();
    });
    const seen = new ResizeObserver(fit);
    seen.observe(canvas.current);
    if (!matchMedia("(prefers-reduced-motion: reduce)").matches) its.play();

    return () => {
      over.abort();
      [slid, laid, ...chosen].forEach((end) => end());
      seen.disconnect();
      cancelAnimationFrame(asked);
      its.end();
      painter?.close();
      player.value = null;
    };
  }, [scene.id]);

  if (trouble) return html`<${Lost} trouble=${trouble.say ? trouble : { say: { en: t("lab.no_picture"), ko: t("lab.no_picture") } }} />`;
  const slide = (/** @type {number} */ x) => (line.value = Math.min(1, Math.max(0, x / canvas.current.clientWidth)));
  const wipes = look.value === "over";
  return html`
    <video ref=${video} hidden></video>
    <canvas ref=${canvas} class="lab-picture" role="img" aria-label=${t("lab.picture")} ...${wipes ? hands({ slide }) : {}}></canvas>
    <${Sides} film=${film} />
    ${wipes && html`<${Line} />`}
  `;
}

/** What each side shows; on the left another run can take the place of the video. @param {{film: any}} props */
function Sides({ film }) {
  const its = range.value;
  const called = (/** @type {string | null} */ id) => {
    const run = runs.value.find((one) => one.id === id);
    return !run || !its || run.id === its.own.id ? t("lab.before") : written(its.vary, run.value);
  };
  const real = t(film.drawn ? "stage.drawn" : "stage.real");
  const items = [
    { say: real, checked: other.value === null, onPress: () => lay(null) },
    ...runs.value.filter(({ state }) => state === "done").map(({ id }) => ({ say: called(id), checked: other.value === id, onPress: () => lay(id) })),
  ];
  return html`
    <div class="lab-side"><${Menu} kind="film" items=${items}><${Unfolds}>${other.value ? called(other.value) : real}<//><//></div>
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
  return html`<div class="lab-line-over" style=${`--line: ${line.value}`} role="slider" tabindex="0" aria-label=${t("compare.line")} aria-valuemin="0" aria-valuemax="100"
    aria-valuenow=${percent} aria-valuetext=${t("compare.line_at", { n: percent })} onKeyDown=${press}></div>`;
}

/** Below the stage: time, and how both sides lie. @param {{scene: import("../../api.js").Scene}} props */
export function Time({ scene }) {
  if (!player.value) return null;
  return html`
    <${Transport} player=${player.value} moments=${scene.moments}>
      <${Segmented} label=${t("compare.look")} value=${look.value} onChange=${(/** @type {any} */ to) => (look.value = to)}
        options=${LOOKS.map(({ value, word, icon }) => ({ value, icon, say: t(word) }))} />
    <//>
  `;
}

