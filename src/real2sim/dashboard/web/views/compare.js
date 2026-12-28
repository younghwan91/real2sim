// The film and its simulation at the same moment: laid over each other with a line that one drags, side by side, or their difference.

import { effect, signal } from "@preact/signals";
import { html } from "htm/preact";
import { useEffect, useMemo, useRef } from "preact/hooks";
import { hands } from "../stage/hands.js";
import { CLOSEST, moved, paint, panes, STRONGER, WHOLE } from "../stage/pair.js";
import { filmPlayer } from "../stage/player.js";
import { keep, query, say, t } from "../state.js";
import { amount, Button, Icon, Segmented, Transport } from "../ui/parts.js";

/** @typedef {{scene: import("../api.js").Scene}} Props */
/** @typedef {import("../stage/pair.js").Look} Look */

const LOOKS = /** @type {const} */ ([
  { value: "over", word: "compare.over", icon: "wipe" },
  { value: "beside", word: "compare.beside", icon: "beside" },
  { value: "difference", word: "compare.difference", icon: "difference" },
]);
const LINE_STEP = 0.02;
const ZOOM_STEP = 1.6;
const PULL_PX = 60; // for one press of an arrow key
const SETTLED_MS = 400;

// What the stage, the line of time and the controls share. How one looks stays when one comes back to the tab.
const look = signal(/** @type {Look} */ ("over"));
const line = signal(0.5);
const eye = signal(WHOLE);
const player = signal(/** @type {import("../stage/player.js").FilmPlayer | null} */ (null));
const ready = signal(false);

/** Fills the stage. @param {Props} props */
export function Stage({ scene }) {
  const { film } = scene;
  const canvas = useRef(/** @type {any} */ (null));
  const video = useRef(/** @type {any} */ (null));

  useEffect(() => {
    let picture = /** @type {CanvasImageSource | null} */ (null);
    let asked = 0;
    const draw = () => {
      asked = 0;
      if (picture) paint(canvas.current, picture, film.size, { look: look.peek(), line: line.peek(), eye: eye.peek() });
    };
    const soon = () => (asked ||= requestAnimationFrame(draw));

    const first = new Image();
    first.onload = () => {
      picture ??= first;
      soon();
    };
    first.src = film.first;

    const its = filmPlayer(video.current, { address: film.both, fps: film.fps, frames: film.frames }, (next) => {
      picture = next;
      ready.value = true;
      draw();
    });
    const from = query.peek().get("t");
    const asked_look = LOOKS.find(({ value }) => value === query.peek().get("look"));
    if (asked_look) look.value = asked_look.value;
    if (from !== null) its.seek(Number(from) || 0);
    else if (!matchMedia("(prefers-reduced-motion: reduce)").matches) its.play();
    eye.value = WHOLE;
    player.value = its;

    const seen = new ResizeObserver(() => {
      const { clientWidth, clientHeight } = canvas.current;
      canvas.current.width = Math.round(clientWidth * devicePixelRatio);
      canvas.current.height = Math.round(clientHeight * devicePixelRatio);
      draw();
    });
    seen.observe(canvas.current);
    const changed = effect(() => {
      [look, line, eye].forEach((one) => one.value);
      soon();
    });
    return () => {
      changed();
      seen.disconnect();
      cancelAnimationFrame(asked);
      its.end();
      player.value = null;
      ready.value = false;
    };
  }, [film.both]);

  /** @param {number} x */
  const slide = (x) => put(x / canvas.current.clientWidth);
  /** @param {{x?: number, y?: number, factor?: number, dx?: number, dy?: number}} act at the middle of the stage unless it says where */
  const move = (act) => {
    const { clientWidth: width, clientHeight: height } = canvas.current;
    const all = panes(look.peek(), width, height);
    const under = all.find((pane) => within(pane, act)) ?? all[0];
    eye.value = moved(eye.peek(), under, film.size, { x: under.x + under.width / 2, y: under.y + under.height / 2, ...act });
  };
  /** @param {KeyboardEvent} event */
  const press = (event) => {
    const act = {
      "+": { factor: ZOOM_STEP }, "=": { factor: ZOOM_STEP }, "-": { factor: 1 / ZOOM_STEP }, 0: { factor: 0 },
      ArrowLeft: { dx: PULL_PX }, ArrowRight: { dx: -PULL_PX }, ArrowUp: { dy: PULL_PX }, ArrowDown: { dy: -PULL_PX },
    }[event.key];
    if (!act || (eye.peek().zoom === 1 && event.key.startsWith("Arrow"))) return;
    event.preventDefault();
    move(act);
  };
  const { zoom } = eye.value;
  const over = look.value === "over";
  return html`
    <video ref=${video} hidden></video>
    <canvas ref=${canvas} class=${`compare-picture ${look.value}${zoom > 1 ? " close" : ""}`} tabindex="0" role="img" aria-label=${t("compare.picture")}
      onKeyDown=${press} ...${hands({ slide: over ? slide : undefined, move, close: () => eye.peek().zoom > 1 })}></canvas>
    <${Names} drawn=${scene.drawn} />
    ${over && html`<${Line} slide=${slide} />`}
    <div class="compare-closer">
      ${zoom > 1 && html`<${Button} kind="film" icon="expand" label=${t("compare.whole")} onPress=${() => (eye.value = WHOLE)} />`}
      <${Button} kind="film" icon="minus" label=${t("compare.further")} off=${zoom <= 1} onPress=${() => move({ factor: 1 / ZOOM_STEP })} />
      <${Button} kind="film" icon="plus" label=${t("compare.closer")} off=${zoom >= CLOSEST} onPress=${() => move({ factor: ZOOM_STEP })} />
    </div>
    ${!ready.value && html`<p class="stage-tag compare-wait" role="status"><span class="spin"></span>${t("compare.preparing")}</p>`}
  `;
}

/** What each side is, on it. @param {{drawn: boolean}} props */
function Names({ drawn }) {
  const real = t(drawn ? "compare.drawn" : "compare.real");
  if (look.value === "difference") return html`<span class="stage-tag">${t("compare.stronger", { n: STRONGER })}</span>`;
  const over = look.value === "over";
  return html`
    <span class="stage-tag" hidden=${over && line.value < 0.1}>${real}</span>
    <span class="stage-tag right" hidden=${over && line.value > 0.9}>${t("compare.simulated")}</span>
  `;
}

/** The line between real and simulated: with the mouse, a finger, or the arrow keys. @param {{slide: (x: number) => void}} props */
function Line({ slide }) {
  /** @param {KeyboardEvent} event */
  const press = (event) => {
    const to = {
      ArrowLeft: line.value - LINE_STEP, ArrowRight: line.value + LINE_STEP, PageUp: line.value + 5 * LINE_STEP, PageDown: line.value - 5 * LINE_STEP,
      Home: 0, End: 1,
    }[event.key];
    if (to === undefined) return;
    event.preventDefault();
    put(to);
  };
  const percent = Math.round(line.value * 100);
  return html`
    <div class="compare-line" style=${`--line: ${line.value}`} role="slider" tabindex="0" aria-label=${t("compare.line")} aria-orientation="horizontal"
      aria-valuemin="0" aria-valuemax="100" aria-valuenow=${percent} aria-valuetext=${t("compare.line_at", { n: percent })}
      onKeyDown=${press} ...${hands({ slide })}>
      <span><${Icon} name="wipe" /></span>
    </div>
  `;
}

/** @param {number} to */
const put = (to) => (line.value = Math.min(1, Math.max(0, to)));

/** @param {import("../stage/pair.js").Box} pane @param {{x?: number, y?: number}} point */
const within = (pane, { x = -1, y = -1 }) => x >= pane.x && x < pane.x + pane.width && y >= pane.y && y < pane.y + pane.height;

/** Right below the stage. @param {Props} props */
export function Under({ scene }) {
  const { film, moments } = scene;
  const named = useMemo(() => moments.map((moment) => ({ ...moment, t: moment.t - film.t0 })), [scene]);
  const its = player.value;
  useAddress(its);
  if (!its) return null;
  return html`
    <${Transport} player=${its} moments=${named}>
      <${Segmented} label=${t("compare.look")} value=${look.value} onChange=${(/** @type {Look} */ to) => (look.value = to)}
        options=${LOOKS.map(({ value, word, icon }) => ({ value, icon, say: t(word) }))} />
    <//>
  `;
}

/** The address names how one looks and, while the film stands still, its picture: so a reload and a copied link show the same.
 * @param {import("../stage/player.js").FilmPlayer | null} its */
function useAddress(its) {
  useEffect(() => {
    if (!its) return;
    let later = 0;
    const heard = effect(() => {
      const stands = ready.value && !its.playing.value;
      const now = { t: stands ? its.at.value.toFixed(3) : null, look: look.value === "over" ? null : look.value };
      clearTimeout(later);
      later = setTimeout(keep, SETTLED_MS, now);
    });
    return () => {
      heard();
      clearTimeout(later);
    };
  }, [its]);
}

/** Next to the stage. @param {Props} props */
export function Beside({ scene }) {
  return html`
    <h2>${t("compare.how_close")}</h2>
    <dl class="compare-facts">
      ${scene.facts.map((fact) => html`
        <div key=${fact.say.en}><dt>${say(fact.say)}</dt><dd><b>${amount(fact.value, fact.unit)}</b><small>${say(fact.measured_by)}</small></dd></div>
      `)}
    </dl>
  `;
}
