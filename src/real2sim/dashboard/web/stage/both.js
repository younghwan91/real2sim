// The stage for a film, or a still, that holds both sides in one picture: laid over each other with a line that one drags, side by side, or as
// their difference; closer and further with mouse, fingers and keys, always at the same place on both sides.

import { effect, signal } from "@preact/signals";
import { html } from "htm/preact";
import { useEffect, useRef, useState } from "preact/hooks";
import { get, Trouble } from "../api.js";
import { t } from "../state.js";
import { Button, Icon, Lost, Tag } from "../ui/parts.js";
import { hands } from "./hands.js";
import { CLOSEST, moved, paint, panes, placed, STRONGER, WHOLE } from "./pair.js";
import { filmPlayer } from "./player.js";

/** @typedef {import("./pair.js").Look} Look */
/** @typedef {import("./player.js").FilmPlayer} FilmPlayer */
/** @template T @typedef {import("@preact/signals").Signal<T>} Signal */
/** How one looks at it. Whoever shows the stage keeps it. @typedef {{look: Signal<Look>, line: Signal<number>, eye: Signal<import("./pair.js").Eye>,
 *   room: Signal<[number, number]>}} View `room` is the size of the stage in CSS pixels, once it is there */
/** `both` is a film and `first` a picture that is there sooner; a still has no film. `size` is that of one side.
 * @typedef {{both?: string, first?: string, fps: number, frames: number, size: [number, number]}} Pictures */

const LINE_STEP = 0.02;
const ZOOM_STEP = 1.6;
const PULL_PX = 60; // for one press of an arrow key
const AGAIN_MS = 10_000;

/** @param {Look} look @returns {View} */
export const newView = (look) => ({ look: signal(look), line: signal(0.5), eye: signal(WHOLE), room: signal([0, 0]) });

/** @typedef {"real" | "drawn" | "simulated"} Side */

/** @param {{film: Pictures, view: View, sides?: [Side, Side], onPlayer?: (player: FilmPlayer | null) => void}} props `sides`: what the two are;
 *   without that nothing says it. `onPlayer` gets the player of a film once it can be told to go somewhere, and null at the end */
export function Both({ film, view, sides, onPlayer }) {
  const { look, line, eye, room } = view;
  const [width, height] = room.value;
  const canvas = useRef(/** @type {any} */ (null));
  const video = useRef(/** @type {any} */ (null));
  const player = useRef(/** @type {FilmPlayer | null} */ (null));
  const [there, setThere] = useState(false);
  const [trouble, setTrouble] = useState(/** @type {Trouble | null} */ (null));
  const [tries, setTries] = useState(0);
  const again = () => {
    setTrouble(null);
    setTries(tries + 1);
  };

  useEffect(() => {
    const on = /** @type {HTMLCanvasElement} */ (canvas.current);
    let picture = /** @type {CanvasImageSource | null} */ (null);
    let asked = 0;
    const draw = () => {
      asked = 0;
      if (picture && on.width) paint(on, picture, film.size, { look: look.peek(), line: line.peek(), eye: eye.peek() });
    };
    const soon = () => (asked ||= requestAnimationFrame(draw));

    const first = new Image();
    first.onload = () => {
      picture ??= first;
      if (!film.both) setThere(true);
      soon();
    };
    if (film.first) first.src = film.first;

    if (film.both) {
      player.current = filmPlayer(video.current, { address: film.both, fps: film.fps, frames: film.frames }, (next) => {
        picture = next;
        setThere(true);
        draw();
      });
      onPlayer?.(player.current);
    }

    const sized = new ResizeObserver(() => {
      on.width = Math.round(on.clientWidth * devicePixelRatio);
      on.height = Math.round(on.clientHeight * devicePixelRatio);
      room.value = [on.clientWidth, on.clientHeight];
      draw();
    });
    sized.observe(on);
    const looked = effect(() => {
      [look, line, eye].forEach((one) => one.value);
      soon();
    });
    return () => {
      looked();
      sized.disconnect();
      first.onload = null; // it may still be on its way
      cancelAnimationFrame(asked);
      player.current?.end();
      player.current = null;
      onPlayer?.(null);
      setThere(false);
    };
  }, [film.both, film.first, tries]);

  useEffect(() => {
    if (!trouble) return;
    const later = setTimeout(again, AGAIN_MS);
    return () => clearTimeout(later);
  }, [trouble]);
  /** A video element does not say why it has no film. The server does. */
  const why = () =>
    get(/** @type {string} */ (film.both).replace("/api/", "")).then(again, (error) => (error instanceof Trouble ? setTrouble(error) : again()));

  const all = panes(look.value, width, height);
  /** @param {number} x */
  const slide = (x) => put(x / width);
  /** @param {number} to */
  const put = (to) => (line.value = Math.min(1, Math.max(0, to)));
  /** @param {{x?: number, y?: number, factor?: number, dx?: number, dy?: number}} act in the middle of the stage unless it says where */
  const move = (act) => {
    const under = all.find((pane) => within(pane, act)) ?? all[0];
    eye.value = moved(eye.peek(), under, film.size, { x: under.x + under.width / 2, y: under.y + under.height / 2, ...act });
  };
  /** @param {KeyboardEvent} event */
  const press = (event) => {
    const close = eye.peek().zoom > 1;
    const act = {
      "+": { factor: ZOOM_STEP }, "=": { factor: ZOOM_STEP }, "-": { factor: 1 / ZOOM_STEP }, 0: { factor: 0 },
      ArrowLeft: close && { dx: PULL_PX }, ArrowRight: close && { dx: -PULL_PX }, ArrowUp: close && { dy: PULL_PX }, ArrowDown: close && { dy: -PULL_PX },
    }[event.key];
    if (event.key === " " && player.current) player.current.playing.peek() ? player.current.pause() : player.current.play();
    else if (act) move(act);
    else return;
    event.preventDefault();
  };

  const { zoom } = eye.value;
  const over = look.value === "over";
  const at = line.value * width;
  return html`
    ${film.both && html`<video ref=${video} hidden onError=${why}></video>`}
    <canvas ref=${canvas} class=${`compare-picture ${look.value}${zoom > 1 ? " close" : ""}`} tabindex="0" role="img" aria-label=${t("both.picture")}
      onKeyDown=${press} ...${hands({ slide: over ? slide : undefined, move, close: () => eye.peek().zoom > 1 })}></canvas>
    ${sides && width > 0 && look.value !== "difference" && named(sides)}
    ${look.value === "difference" && html`<p class="compare-note">${t("both.stronger", { n: STRONGER })}</p>`}
    ${over && html`<${Line} at=${line.value} put=${put} slide=${slide} />`}
    <div class="compare-closer">
      ${zoom > 1 && html`
        <${Button} kind="film" icon="expand" label=${t("both.whole")} onPress=${() => (eye.value = WHOLE)} />
        <${Button} kind="film" icon="minus" label=${t("both.further")} onPress=${() => move({ factor: 1 / ZOOM_STEP })} />
      `}
      <${Button} kind="film" icon="plus" label=${t("both.closer")} off=${zoom >= CLOSEST} onPress=${() => move({ factor: ZOOM_STEP })} />
    </div>
    ${!there && !trouble && html`<p class="compare-wait" role="status"><span class="spin"></span>${t("both.preparing")}</p>`}
    ${trouble && html`<div class="compare-lost"><${Lost} trouble=${trouble} again=${again} /></div>`}
  `;

  /** What each side is, on its picture and nowhere else: at the line a word is cut off. @param {[Side, Side]} sides */
  function named([left, right]) {
    const boxes = over ? [{ ...all[0], width: at }, { ...all[0], x: at, width: width - at }] : all.map((pane) => shared(pane, placed(pane, film.size, eye.value)));
    return boxes.map((box, side) => html`
      <div class="compare-side" style=${`left: ${box.x}px; top: ${box.y}px; width: ${box.width}px; height: ${box.height}px`}>
        <${Tag} is=${side ? right : left} right=${over && side === 1} />
      </div>
    `);
  }
}

/** The line between the two sides: with the mouse, a finger, or the arrow keys.
 * @param {{at: number, put: (to: number) => void, slide: (x: number) => void}} props */
function Line({ at, put, slide }) {
  /** @param {KeyboardEvent} event */
  const press = (event) => {
    const to = {
      ArrowLeft: at - LINE_STEP, ArrowRight: at + LINE_STEP, PageDown: at - 5 * LINE_STEP, PageUp: at + 5 * LINE_STEP, Home: 0, End: 1,
    }[event.key];
    if (to === undefined) return;
    event.preventDefault();
    put(to);
  };
  const percent = Math.round(at * 100);
  return html`
    <div class="compare-line" style=${`--line: ${at}`} role="slider" tabindex="0" aria-label=${t("both.line")} aria-orientation="horizontal"
      aria-valuemin="0" aria-valuemax="100" aria-valuenow=${percent} aria-valuetext=${t("both.line_at", { n: percent })}
      onKeyDown=${press} ...${hands({ slide })}>
      <span><${Icon} name="wipe" /></span>
    </div>
  `;
}

/** The part that two boxes have in common. @param {import("./pair.js").Box} a @param {import("./pair.js").Box} b */
function shared(a, b) {
  const [x, y] = [Math.max(a.x, b.x), Math.max(a.y, b.y)];
  return { x, y, width: Math.min(a.x + a.width, b.x + b.width) - x, height: Math.min(a.y + a.height, b.y + b.height) - y };
}

/** @param {import("./pair.js").Box} pane @param {{x?: number, y?: number}} point */
const within = (pane, { x = -1, y = -1 }) => x >= pane.x && x < pane.x + pane.width && y >= pane.y && y < pane.y + pane.height;
