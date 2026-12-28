// The film on the stage while somebody answers: what the question is about stands out of it, the rest stands back. On it one marks things, draws a
// box around one, or a line along something whose length is known, or puts four points on the corners of a sheet of paper.

import { signal } from "@preact/signals";
import { html } from "htm/preact";
import { useEffect, useRef } from "preact/hooks";
import { t } from "../../state.js";

/** @typedef {[number, number]} Point px of the film */
/** @typedef {{id: string, outline: Point[][], aside?: boolean}} Mark */
/** @typedef {{kind: "box" | "line" | "sheet", px: Point[]}} Drawing two corners of a box, both ends of a line, all corners of a sheet, one after the other */

export const clock = signal(0); // seconds of the used part, while somebody looks for a moment or for a picture

const STEP_PX = 4;
const FAST = 5;
const BEGINS_PX = 8; // of the film: who pulls less far has pressed
const KEYS = { box: "make.box_keys", line: "make.line_keys", sheet: "make.sheet_keys" };

/** `lit` things stand out, `chosen` ones carry the accent, those `aside` are only outlined. While there is a `drawing` the pointer draws it anew, and the
 * arrow keys move it: alone the whole, with Shift its second corner or end. Of a sheet the pointer pulls the nearest corner along, from wherever it is
 * put down, so that no finger hides it, and the arrow keys move the corner that has the focus. With a `film` it shows that at `clock`.
 * `mayBegin`: a mouse that is pulled across the picture begins a box; a finger that does so scrolls.
 * @param {{src: string, film?: string | null, size: Point, says: string, marks?: Mark[], chosen?: string[], onPress?: (id: string) => void, wall?: Point[] | null,
 *   drawing?: Drawing | null, mayBegin?: boolean, onDraw?: (drawing: Drawing) => void, onDone?: () => void}} props */
export function Picture({ src, film, size, says, marks = [], chosen = [], onPress, wall, drawing, mayBegin = false, onDraw, onDone }) {
  const board = useRef(/** @type {any} */ (null));
  const held = useRef(/** @type {{from: Point, corner: number, was: Point} | null} */ (null));
  const [width, height] = size;
  const lit = marks.filter((mark) => !mark.aside);

  /** @param {PointerEvent} event @returns {Point} */
  const at = ({ clientX, clientY }) => {
    const { left, top, width: wide, height: high } = board.current.getBoundingClientRect();
    return [inside(((clientX - left) / wide) * width, width), inside(((clientY - top) / high) * height, height)];
  };
  /** So far from where it was, and still in the picture. @param {Point} was @param {number} x @param {number} y @returns {Point} */
  const beside = (was, x, y) => [inside(was[0] + x, width), inside(was[1] + y, height)];
  /** @param {any} event */
  const draw = (event) => {
    if (!event.buttons) held.current = null; // let go outside of the window
    if (!held.current) return;
    const { from, corner, was } = held.current;
    const to = at(event);
    if (drawing?.kind === "sheet") return onDraw?.({ ...drawing, px: drawing.px.with(corner, beside(was, to[0] - from[0], to[1] - from[1])) });
    if (drawing) return onDraw?.({ ...drawing, px: drawing.kind === "box" ? corners(from, to) : [from, to] });
    if (Math.hypot(to[0] - from[0], to[1] - from[1]) < BEGINS_PX) return;
    board.current.setPointerCapture(event.pointerId); // not before: a press on a thing would never reach it
    onDraw?.({ kind: "box", px: corners(from, to) });
  };
  /** @param {KeyboardEvent} event @param {(point: number) => boolean} goes which points of the drawing go along */
  const key = (event, goes) => {
    if (!drawing) return;
    if (event.key === "Enter") return onDone?.();
    const way = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }[event.key];
    if (!way) return;
    event.preventDefault();
    const by = STEP_PX * (event.ctrlKey ? FAST : 1);
    onDraw?.({ ...drawing, px: drawing.px.map((one, i) => (goes(i) ? beside(one, way[0] * by, way[1] * by) : one)) });
  };
  const pen = (drawing || mayBegin) && {
    onPointerDown: (/** @type {any} */ event) => {
      if (!drawing && event.pointerType !== "mouse") return;
      event.preventDefault();
      if (drawing) board.current.setPointerCapture(event.pointerId);
      const from = at(event);
      const corner = drawing ? nearest(drawing.px, from) : 0;
      held.current = { from, corner, was: drawing?.px[corner] ?? from };
      (board.current.querySelectorAll(".make-corner")[corner] ?? board.current).focus();
    },
    onPointerMove: draw,
    onPointerUp: () => (held.current = null),
    onPointerCancel: () => (held.current = null),
    onKeyDown: (/** @type {KeyboardEvent} */ event) => drawing?.kind !== "sheet" && key(event, (point) => point === 1 || !event.shiftKey),
  };
  const isSheet = drawing?.kind === "sheet";
  return html`
    <div class=${drawing ? "make-picture drawing" : "make-picture"}>
      ${film ? html`<${Standing} film=${film} says=${says} />` : html`<img src=${src} alt=${says} />`}
      <svg ref=${board} viewBox=${`0 0 ${width} ${height}`} tabindex=${drawing && !isSheet ? 0 : undefined} role=${drawing ? (isSheet ? "group" : "application") : undefined}
        aria-label=${drawing ? t(KEYS[drawing.kind]) : undefined} aria-hidden=${drawing ? undefined : "true"} ...${pen ?? {}}>
        ${lit.length > 0 && html`<path class="make-veil" fill-rule="evenodd" d=${`M0 0H${width}V${height}H0Z${lit.map(lines).join("")}`} />`}
        ${wall && html`<line class="make-wall" x1=${wall[0][0]} y1=${wall[0][1]} x2=${wall[1][0]} y2=${wall[1][1]} />`}
        ${marks.map((mark) => html`
          <path key=${mark.id} d=${lines(mark)} class=${`make-thing${mark.aside ? " aside" : ""}${chosen.includes(mark.id) ? " chosen" : ""}`}
            onClick=${onPress && !drawing ? () => onPress(mark.id) : undefined} />
        `)}
        ${drawing && html`<${Drawn} drawing=${drawing} unit=${width / 100} onKey=${key} />`}
      </svg>
    </div>
  `;
}

/** The film, standing at `clock`. @param {{film: string, says: string}} props */
function Standing({ film, says }) {
  const video = useRef(/** @type {any} */ (null));
  useEffect(() => clock.subscribe((at) => void (video.current.currentTime = at)), []);
  return html`<video ref=${video} src=${film} muted playsinline preload="auto" aria-label=${says}></video>`;
}

/** An outline as a path. @param {{outline: Point[][]}} mark */
const lines = ({ outline }) => outline.map((line) => `M${line.map(([x, y]) => `${x} ${y}`).join("L")}Z`).join("");

/** @param {{drawing: Drawing, unit: number, onKey: (event: KeyboardEvent, goes: (point: number) => boolean) => void}} props */
function Drawn({ drawing, unit, onKey }) {
  const [[x0, y0], [x1, y1]] = drawing.px;
  if (drawing.kind === "box") return html`<rect class="make-drawn" x=${x0} y=${y0} width=${x1 - x0} height=${y1 - y0} />`;
  if (drawing.kind === "sheet")
    return html`
      <path class="make-drawn" d=${lines({ outline: [drawing.px] })} />
      ${drawing.px.map(([x, y], i) => html`
        <circle key=${i} class="make-corner" cx=${x} cy=${y} r=${1.6 * unit} tabindex="0" role="button" aria-label=${t("make.corner", { n: i + 1 })}
          onKeyDown=${(/** @type {KeyboardEvent} */ event) => onKey(event, (point) => point === i)} />
      `)}
    `;
  return html`
    <line class="make-drawn" x1=${x0} y1=${y0} x2=${x1} y2=${y1} />
    <circle class="make-end" cx=${x0} cy=${y0} r=${unit} /><circle class="make-end" cx=${x1} cy=${y1} r=${unit} />
  `;
}

/** @param {number} value @param {number} most */
const inside = (value, most) => Math.round(Math.min(most, Math.max(0, value)));

/** @param {Point} a @param {Point} b @returns {Point[]} the upper left corner and the lower right one */
const corners = ([ax, ay], [bx, by]) => [[Math.min(ax, bx), Math.min(ay, by)], [Math.max(ax, bx), Math.max(ay, by)]];

/** Which of the points is next to this place. @param {Point[]} px @param {Point} place */
const nearest = (px, [x, y]) => px.reduce((best, one, i) => (Math.hypot(one[0] - x, one[1] - y) < Math.hypot(px[best][0] - x, px[best][1] - y) ? i : best), 0);
