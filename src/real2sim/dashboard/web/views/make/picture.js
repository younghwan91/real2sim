// The film on the stage while somebody answers: what the question is about stands out of it, the rest stands back. On it one marks things, draws a
// box around one, or a line along something whose length is known.

import { html } from "htm/preact";
import { useId, useRef } from "preact/hooks";
import { t } from "../../state.js";

/** @typedef {[number, number]} Point px of the film */
/** @typedef {{id: string, outline: Point[][], aside?: boolean}} Mark */
/** @typedef {{kind: "box" | "line", from: Point, to: Point}} Drawing two corners, or two ends */

const STEP_PX = 4;
const FAST = 5;

/** `lit` things stand out, `chosen` ones carry the accent, those `aside` are only outlined. While there is a `drawing` the pointer draws it anew, and the
 * arrow keys move it: alone the whole, with Shift its second corner or end.
 * @param {{src: string, size: Point, says: string, marks?: Mark[], chosen?: string[], onPress?: (id: string) => void, wall?: Point[] | null,
 *   drawing?: Drawing | null, onDraw?: (drawing: Drawing) => void, onDone?: () => void}} props */
export function Picture({ src, size, says, marks = [], chosen = [], onPress, wall, drawing, onDraw, onDone }) {
  const veil = useId();
  const board = useRef(/** @type {any} */ (null));
  const from = useRef(/** @type {Point | null} */ (null));
  const [width, height] = size;
  const lit = marks.filter((mark) => !mark.aside);

  /** @param {PointerEvent} event @returns {Point} */
  const at = ({ clientX, clientY }) => {
    const { left, top, width: wide, height: high } = board.current.getBoundingClientRect();
    return [inside(((clientX - left) / wide) * width, width), inside(((clientY - top) / high) * height, height)];
  };
  /** @param {Point} to */
  const draw = (to) => drawing && from.current && onDraw?.({ ...drawing, ...(drawing.kind === "box" ? corners(from.current, to) : { from: from.current, to }) });
  const pen = drawing && {
    onPointerDown: (/** @type {any} */ event) => {
      event.preventDefault();
      event.currentTarget.setPointerCapture(event.pointerId);
      from.current = at(event);
      board.current.focus();
    },
    onPointerMove: (/** @type {any} */ event) => draw(at(event)),
    onPointerUp: () => (from.current = null),
    onPointerCancel: () => (from.current = null),
    onKeyDown: (/** @type {KeyboardEvent} */ event) => {
      if (event.key === "Enter") return onDone?.();
      const way = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }[event.key];
      if (!way) return;
      event.preventDefault();
      const by = STEP_PX * (event.ctrlKey ? FAST : 1);
      const moved = (/** @type {Point} */ [x, y]) => /** @type {Point} */ ([inside(x + way[0] * by, width), inside(y + way[1] * by, height)]);
      onDraw?.({ ...drawing, from: event.shiftKey ? drawing.from : moved(drawing.from), to: moved(drawing.to) });
    },
  };
  return html`
    <div class=${drawing ? "make-picture drawing" : "make-picture"} style=${`--film: ${width} / ${height}`}>
      <img src=${src} alt=${says} />
      <svg ref=${board} viewBox=${`0 0 ${width} ${height}`} tabindex=${drawing ? 0 : undefined} role=${drawing ? "application" : undefined}
        aria-label=${drawing ? t(drawing.kind === "box" ? "make.box_keys" : "make.line_keys") : undefined} aria-hidden=${drawing ? undefined : "true"} ...${pen ?? {}}>
        ${lit.length > 0 && html`
          <mask id=${veil}><rect width=${width} height=${height} fill="white" />${lit.map((mark) => html`<${Shape} mark=${mark} fill="black" />`)}</mask>
          <rect class="make-veil" width=${width} height=${height} mask=${`url(#${veil})`} />
        `}
        ${wall && html`<line class="make-wall" x1=${wall[0][0]} y1=${wall[0][1]} x2=${wall[1][0]} y2=${wall[1][1]} />`}
        ${marks.map((mark) => html`
          <${Shape} key=${mark.id} mark=${mark} class=${`make-thing${mark.aside ? " aside" : ""}${chosen.includes(mark.id) ? " chosen" : ""}`}
            onClick=${onPress && !drawing ? () => onPress(mark.id) : undefined} />
        `)}
        ${drawing && html`<${Drawn} drawing=${drawing} unit=${width / 100} />`}
      </svg>
    </div>
  `;
}

/** @param {{mark: Mark, [more: string]: any}} props */
function Shape({ mark, ...more }) {
  const path = mark.outline.map((line) => `M${line.map(([x, y]) => `${x} ${y}`).join("L")}Z`).join("");
  return html`<path d=${path} ...${more} />`;
}

/** @param {{drawing: Drawing, unit: number}} props */
function Drawn({ drawing, unit }) {
  const [[x0, y0], [x1, y1]] = [drawing.from, drawing.to];
  if (drawing.kind === "box") return html`<rect class="make-drawn" x=${x0} y=${y0} width=${x1 - x0} height=${y1 - y0} />`;
  return html`
    <line class="make-drawn" x1=${x0} y1=${y0} x2=${x1} y2=${y1} />
    <circle class="make-end" cx=${x0} cy=${y0} r=${unit} /><circle class="make-end" cx=${x1} cy=${y1} r=${unit} />
  `;
}

/** @param {number} value @param {number} most */
const inside = (value, most) => Math.round(Math.min(most, Math.max(0, value)));

/** @param {Point} a @param {Point} b @returns {{from: Point, to: Point}} the upper left corner and the lower right one */
const corners = ([ax, ay], [bx, by]) => ({ from: [Math.min(ax, bx), Math.min(ay, by)], to: [Math.max(ax, bx), Math.max(ay, by)] });
