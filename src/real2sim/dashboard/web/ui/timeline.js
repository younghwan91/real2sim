import { computed } from "@preact/signals";
import { html } from "htm/preact";
import { useLayoutEffect, useMemo, useRef, useState } from "preact/hooks";
import { say, t } from "../state.js";
import { Rail } from "./rail.js";

const GAP_PX = 10;
const LEAD_PX = 14;

/** Seconds, with as many digits as tell one picture from the next. @param {number} t @param {number} fps */
export const exactly = (t, fps) => t.toFixed(fps > 100 ? 3 : 2);

/** One line of time with the moments that matter named below it; a press on a name goes there. `at` is a signal in seconds, so that the
 * line moves without drawing the page anew. Arrow keys go picture by picture. `onHold` says when the thumb is taken and let go; `note` stands
 * in the place of the names, which keep their room, so that nothing below goes up or down.
 * @param {{at: import("@preact/signals").ReadonlySignal<number>, seconds: number, fps: number, moments?: import("../api.js").Moment[],
 *   note?: string, onSeek: (t: number) => void, onHold?: (held: boolean) => void}} props */
export function Timeline({ at, seconds, fps, moments = [], note, onSeek, onHold }) {
  const steps = Math.max(1, Math.round(seconds * fps));
  const step = useMemo(() => computed(() => Math.min(steps, Math.round(at.value * fps))), [at, fps, steps]);
  const says = useMemo(() => computed(() => t("unit.s", { n: exactly(step.value / fps, fps) })), [step, fps]);
  return html`
    <div class="timeline">
      <${Rail} label=${t("ui.time")} steps=${steps} at=${step} says=${says} onMove=${(/** @type {number} */ to) => onSeek(to / fps)} onHold=${onHold} />
      <div class=${note ? "timeline-below noted" : "timeline-below"}>
        ${moments.length > 0 && html`<${Names} moments=${moments} step=${step} seconds=${seconds} fps=${fps} onSeek=${onSeek} />`}
        ${note && html`<p>${note}</p>`}
      </div>
    </div>
  `;
}

/** The names in one row, each tied by a line to its place on the line of time.
 * @param {{moments: import("../api.js").Moment[], step: import("@preact/signals").ReadonlySignal<number>, seconds: number, fps: number, onSeek: (t: number) => void}} props */
function Names({ moments, step, seconds, fps, onSeek }) {
  const row = useRef(/** @type {any} */ (null));
  const [its, setIts] = useState({ room: 0, high: 0, widths: /** @type {number[]} */ ([]) });
  const passed = useMemo(() => computed(() => moments.filter((moment) => Math.round(moment.t * fps) <= step.value).length - 1), [step, moments, fps]);
  const names = moments.map((moment) => say(moment.say));
  useLayoutEffect(() => {
    const measure = () => {
      const all = /** @type {HTMLElement[]} */ ([...row.current.querySelectorAll("button")]);
      setIts({ room: row.current.offsetWidth, high: Math.max(...all.map((one) => one.offsetHeight)), widths: all.map((one) => one.offsetWidth) });
    };
    const watch = new ResizeObserver(measure);
    watch.observe(row.current);
    measure();
    return () => watch.disconnect();
  }, [names.join()]);
  const shares = moments.map((moment) => moment.t / seconds);
  const lefts = its.widths.length === shares.length ? spread(shares, its.widths, its.room) : shares.map(() => 0);
  return html`
    <ol ref=${row} style=${`--count: ${moments.length}; --between: ${GAP_PX}px; height: ${LEAD_PX + its.high}px`}>
      <svg aria-hidden="true">
        ${lefts.map((left, i) => html`<path key=${i} d=${`M${shares[i] * its.room} 0v4L${left + (its.widths[i] ?? 0) / 2} ${LEAD_PX}`} />`)}
      </svg>
      ${moments.map((moment, i) => html`
        <li key=${moment.t} style=${`left: ${lefts[i]}px; top: ${LEAD_PX}px`}>
          <button type="button" aria-current=${i === passed.value ? "step" : undefined} onClick=${() => onSeek(moment.t)}>${names[i]}</button>
        </li>
      `)}
    </ol>
  `;
}

/** Where names begin in a row of width `room` below marks at `shares` of it: each under its mark, and those that would lie on one another
 * moved apart evenly, in their order. @param {number[]} shares @param {number[]} widths @param {number} room @returns {number[]} */
export function spread(shares, widths, room) {
  /** @typedef {{members: number[], width: number, sum: number, left: number}} Block names that touch, and move as one */
  /** @param {Omit<Block, "left">} block @returns {Block} */
  const placed = (block) => ({ ...block, left: Math.max(0, Math.min(room - block.width, block.sum / block.members.length)) });
  const blocks = /** @type {Block[]} */ ([]);
  shares.forEach((share, i) => {
    let block = placed({ members: [i], width: widths[i], sum: share * room - widths[i] / 2 });
    for (let before = blocks.at(-1); before && before.left + before.width + GAP_PX > block.left; before = blocks.at(-1)) {
      const shift = before.width + GAP_PX;
      block = placed({
        members: [...before.members, ...block.members],
        width: shift + block.width,
        sum: before.sum + block.sum - block.members.length * shift,
      });
      blocks.pop();
    }
    blocks.push(block);
  });
  return blocks.flatMap(({ members, left }) => members.map((_, i) => Math.round(left + members.slice(0, i).reduce((sum, one) => sum + widths[one] + GAP_PX, 0))));
}
