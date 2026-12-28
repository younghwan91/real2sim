import { computed } from "@preact/signals";
import { html } from "htm/preact";
import { useLayoutEffect, useMemo, useRef, useState } from "preact/hooks";
import { say, t } from "../state.js";
import { Rail } from "./rail.js";

const GAP_PX = 10;
const ROWS = 3;

/** One line of time with the moments that matter named below it; a press on a name goes there. `at` is a signal in seconds, so that the
 * line moves without drawing the page anew. Arrow keys go picture by picture. `onHold` says when the thumb is taken and let go.
 * @param {{at: import("@preact/signals").ReadonlySignal<number>, seconds: number, fps: number, moments?: import("../api.js").Moment[],
 *   onSeek: (t: number) => void, onHold?: (held: boolean) => void}} props */
export function Timeline({ at, seconds, fps, moments = [], onSeek, onHold }) {
  const steps = Math.max(1, Math.round(seconds * fps));
  const step = useMemo(() => computed(() => Math.min(steps, Math.round(at.value * fps))), [at, fps, steps]);
  const passed = useMemo(() => computed(() => moments.filter((moment) => Math.round(moment.t * fps) <= step.value).length - 1), [step, moments]);
  const says = useMemo(() => computed(() => t("unit.s", { n: (step.value / fps).toFixed(2) })), [step, fps]);
  const [row, places] = usePlaces(moments, seconds);
  return html`
    <div class="timeline" style=${`--rows: ${moments.length ? Math.max(...places.map((place) => place.row)) + 1 : 0}`}>
      <${Rail} label=${t("ui.time")} steps=${steps} at=${step} says=${says} onMove=${(/** @type {number} */ to) => onSeek(to / fps)} onHold=${onHold} />
      ${moments.length > 0 && html`
        <ol ref=${row}>
          ${moments.map((moment, i) => html`
            <li key=${moment.t} style=${`--x: ${moment.t / seconds}; --row: ${places[i].row}`}>
              <button type="button" style=${`--shift: ${places[i].shift}px`} aria-current=${i === passed.value ? "step" : undefined}
                onClick=${() => onSeek(moment.t)}>${say(moment.say)}</button>
            </li>
          `)}
        </ol>
      `}
    </div>
  `;
}

/** @typedef {{row: number, shift: number}} Spot a row below the line, and by how much the word stands beside its mark */

/** Measures the names as they are drawn, in the chosen language, and puts them where none lies on another.
 * @param {import("../api.js").Moment[]} moments @param {number} seconds @returns {[any, Spot[]]} */
function usePlaces(moments, seconds) {
  const list = useRef(/** @type {any} */ (null));
  const [places, setPlaces] = useState(/** @type {Spot[]} */ ([]));
  const names = moments.map((moment) => say(moment.say)).join();
  useLayoutEffect(() => {
    if (!list.current) return;
    const measure = () => {
      const buttons = /** @type {HTMLElement[]} */ ([...list.current.querySelectorAll("button")]);
      setPlaces(spread(moments.map((moment) => moment.t / seconds), buttons.map((button) => button.offsetWidth), list.current.offsetWidth));
    };
    const watch = new ResizeObserver(measure);
    watch.observe(list.current);
    return () => watch.disconnect();
  }, [names, seconds]);
  return [list, moments.map((_, i) => places[i] ?? { row: 0, shift: 0 })];
}

/** Names below a line of width `room`, at `shares` of it from the left: in as few rows as let every name still stand under its own mark.
 * @param {number[]} shares @param {number[]} widths @param {number} room @returns {Spot[]} */
export function spread(shares, widths, room) {
  for (let rows = 1; ; rows++) {
    const ends = Array(rows).fill(-GAP_PX);
    const spots = shares.map((share, i) => {
      const row = i % rows;
      const wanted = Math.max(0, Math.min(room - widths[i], share * room - widths[i] / 2));
      const left = Math.max(wanted, ends[row] + GAP_PX);
      ends[row] = left + widths[i];
      return { row, shift: Math.round(left - (share * room - widths[i] / 2)) };
    });
    const apart = spots.every(({ shift }, i) => Math.abs(shift) <= widths[i] / 2) && ends.every((end) => end <= room);
    if (apart || rows === ROWS) return spots;
  }
}
