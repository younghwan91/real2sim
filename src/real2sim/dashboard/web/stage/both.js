// The stage for a film, or a still, that holds both sides in one picture: laid over each other with a line that one drags, side by side, or as
// their difference; closer and further with mouse, fingers and keys, always at the same place on both sides.

import { effect, signal } from "@preact/signals";
import { html } from "htm/preact";
import { useEffect, useLayoutEffect, useRef, useState } from "preact/hooks";
import { file, Trouble } from "../api.js";
import { t } from "../state.js";
import { Button, Icon, Lost, Nothing, Tag } from "../ui/parts.js";
import { useHands } from "./hands.js";
import { CLOSEST, laid, moved, paint, sideAt, STRONGER, WHOLE } from "./pair.js";
import { filmPlayer } from "./player.js";

/** @typedef {import("./pair.js").Look} Look */
/** @typedef {import("./player.js").FilmPlayer} FilmPlayer */
/** @template T @typedef {import("@preact/signals").Signal<T>} Signal */
/** How one looks at it. Whoever shows the stage keeps it. @typedef {{look: Signal<Look>, line: Signal<number>, eye: Signal<import("./pair.js").Eye>,
 *   room: Signal<[number, number]>}} View `room` is the size of the stage in CSS pixels, once it is there */
/** `both` is a film and `first` a picture that is there sooner; a still has no film. `size` is that of one side.
 * @typedef {{both?: string, first?: string, fps: number, plays: number, frames: number, size: [number, number]}} Pictures */

const LINE_STEP = 0.02;
const ZOOM_STEP = 1.6;
const PULL_PX = 60; // for one press of an arrow key
const AGAIN_MS = 10_000;

/** @param {Look} look @returns {View} */
export const newView = (look) => ({ look: signal(look), line: signal(0.5), eye: signal(WHOLE), room: signal([0, 0]) });

/** @typedef {"real" | "drawn" | "simulated"} Side */

/** `sides`: what the two are; without that nothing says it. `onPick`: a press on a picture chooses it. `onPlayer` gets the player of a film once it
 * can be told to go somewhere, and null at the end.
 * @param {{film: Pictures, view: View, sides?: [Side, Side], onPick?: (side: 0 | 1) => void, onPlayer?: (player: FilmPlayer | null) => void}} props */
export function Both({ film, view, sides, onPick, onPlayer }) {
  const { look, line, eye, room } = view;
  const [width, height] = room.value;
  const canvas = useRef(/** @type {any} */ (null));
  const video = useRef(/** @type {any} */ (null));
  const player = useRef(/** @type {FilmPlayer | null} */ (null));
  const [there, setThere] = useState(false);
  const [pointed, setPointed] = useState(/** @type {0 | 1 | null} */ (null));
  const [trouble, setTrouble] = useState(/** @type {Trouble | "unplayable" | null} */ (null));
  const [tries, setTries] = useState(0);
  const again = () => {
    setTrouble(null);
    setTries(tries + 1);
  };

  useLayoutEffect(() => {
    const on = /** @type {HTMLCanvasElement} */ (canvas.current);
    let picture = /** @type {CanvasImageSource | null} */ (null);
    let asked = 0;
    const draw = () => {
      cancelAnimationFrame(asked); // drawn now, it need not be drawn again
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
      player.current = filmPlayer(video.current, { ...film, address: film.both }, (next) => {
        picture = next;
        setThere(true);
        draw();
      });
      onPlayer?.(player.current);
    }

    const measure = () => {
      on.width = Math.round(on.clientWidth * devicePixelRatio);
      on.height = Math.round(on.clientHeight * devicePixelRatio);
      room.value = [on.clientWidth, on.clientHeight];
      draw();
    };
    measure(); // an observer calls a picture later, and by then somebody may have pressed on one of the two
    const sized = new ResizeObserver(measure);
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
    if (!(trouble instanceof Trouble)) return;
    const later = setTimeout(again, AGAIN_MS);
    return () => clearTimeout(later);
  }, [trouble]);
  /** A video does not say why it shows nothing. The server knows whether there is a film; when there is, this browser cannot play it. */
  const why = () => {
    const [, path] = film.both?.split("api/") ?? [];
    if (path) file(path, { range: "bytes=0-0" }).then(() => setTrouble("unplayable"), setTrouble);
    else setTrouble("unplayable");
  };

  /** @param {number} x */
  const slide = (x) => put(x / width);
  /** @param {number} to */
  const put = (to) => (line.value = Math.min(1, Math.max(0, to)));
  /** @param {{x?: number, y?: number, factor?: number, dx?: number, dy?: number}} act */
  const move = (act) => (eye.value = moved(eye.peek(), look.peek(), room.peek(), film.size, act));
  /** @param {KeyboardEvent} event */
  const press = (event) => {
    const close = eye.peek().zoom > 1;
    const act = {
      "+": { factor: ZOOM_STEP }, "=": { factor: ZOOM_STEP }, "-": { factor: 1 / ZOOM_STEP }, 0: { factor: 0 },
      ArrowLeft: close && { dx: PULL_PX }, ArrowRight: close && { dx: -PULL_PX }, ArrowUp: close && { dy: PULL_PX }, ArrowDown: close && { dy: -PULL_PX },
    }[event.key];
    if (!act) return;
    event.preventDefault();
    move(act);
  };

  const { zoom } = eye.value;
  const over = look.value === "over";
  /** @param {{x: number, y: number}} point */
  const under = (point) => sideAt(look.peek(), room.peek(), film.size, eye.peek(), point);
  /** @param {{x: number, y: number}} point */
  const choose = (point) => {
    const side = under(point);
    if (side !== null) onPick?.(side);
  };
  const held = useHands({ slide: over ? slide : undefined, move, close: () => eye.peek().zoom > 1, pick: onPick && choose });
  /** @param {any} event */
  const point = ({ offsetX: x, offsetY: y }) => onPick && matchMedia("(hover: hover)").matches && setPointed(under({ x, y }));
  const at = line.value * width;
  return html`
    ${film.both && html`<video ref=${video} class="decoded" aria-hidden="true" onError=${why}></video>`}
    <div class="compare-hands" onMouseMove=${point} onMouseLeave=${() => setPointed(null)} ...${held}>
      <canvas ref=${canvas} class=${["compare-picture", look.value, zoom > 1 && "close", pointed !== null && "pointed"].filter(Boolean).join(" ")} tabindex="0"
        role="img" aria-label=${t("both.picture")} onKeyDown=${press}></canvas>
      ${over && !trouble && html`<${Line} at=${line.value} put=${put} />`}
    </div>
    ${pointed !== null && html`<div class="compare-pointed" style=${placed(laid(look.value, room.value, film.size, eye.value)[pointed].pane)}></div>`}
    ${sides && width > 0 && look.value !== "difference" && named(sides)}
    ${look.value === "difference" && html`<p class="compare-note">${t("both.stronger", { n: STRONGER })}</p>`}
    ${!trouble && html`
      <div class="compare-closer">
        ${zoom > 1 && html`<${Button} kind="film" icon="expand" label=${t("both.whole")} onPress=${() => (eye.value = WHOLE)} />`}
        <span class="compare-steps-closer">
          ${zoom > 1 && html`<${Button} kind="film" icon="minus" label=${t("both.further")} onPress=${() => move({ factor: 1 / ZOOM_STEP })} />`}
          <${Button} kind="film" icon="plus" label=${t("both.closer")} off=${zoom >= CLOSEST} onPress=${() => move({ factor: ZOOM_STEP })} />
        </span>
      </div>
    `}
    ${!there && !trouble && html`<p class="compare-wait" role="status"><span class="spin"></span>${t("both.preparing")}</p>`}
    ${trouble && html`
      <div class="compare-lost">
        ${trouble === "unplayable" ? html`<${Nothing} title=${t("both.unplayable")} />` : html`<${Lost} trouble=${trouble} again=${again} />`}
      </div>
    `}
  `;

  /** What each side is, on its picture and nowhere else: at the line a word is cut off. @param {[Side, Side]} sides */
  function named([left, right]) {
    const panes = laid(look.value, room.value, film.size, eye.value).map(({ pane }) => pane);
    const [{ x, width: wide, ...its }] = panes;
    const line = Math.min(x + wide, Math.max(x, at));
    const boxes = over ? [{ x, width: line - x, ...its }, { x: line, width: x + wide - line, ...its }] : panes;
    return boxes.map((box, side) => html`
      <div class="compare-side" style=${placed(box)}>
        <${Tag} is=${side ? right : left} right=${over && side === 1} />
      </div>
    `);
  }
}

/** The line between the two sides. Mouse and fingers slide it as part of the picture, here are the arrow keys.
 * @param {{at: number, put: (to: number) => void}} props */
export function Line({ at, put }) {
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
      onKeyDown=${press}>
      <span><${Icon} name="wipe" /></span>
    </div>
  `;
}

/** @param {import("./pair.js").Box} box */
const placed = ({ x, y, width, height }) => `left: ${x}px; top: ${y}px; width: ${width}px; height: ${height}px`;
