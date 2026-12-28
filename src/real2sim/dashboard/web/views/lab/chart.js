// How far every run is from the video, by the value that was changed: a point for each, zero is the video itself, the nearest stands out. The
// scene's own number is a line, and the band around it is as far as the fit is sure of it. Between two points nobody has computed anything, so
// the line that joins them is straight.

import { html } from "htm/preact";
import { useLayoutEffect, useRef, useState } from "preact/hooks";
import { say, t } from "../../state.js";
import { plain, readable, withUnit } from "../../ui/amount.js";
import { written } from "./values.js";

/** @typedef {import("./runs.js").Run} Run */

const HEIGHT = 196;
const ROOM = { left: 30, right: 12, top: 34, bottom: 20 };
const LETTER_PX = 7; // of a tick, about
const MM = 1e3;
const AIR = 1.08; // above the highest point
const LEAST_MM = 1; // that the scale goes to: what is less is nothing to look at

/** A distance as this view writes it: always mm, so that one can compare, and no finer than anybody can see. @param {number} metres */
export const apart = (metres) => withUnit(plain(Number((metres * MM).toFixed(metres * MM < 1 ? 2 : 1))), "mm");

/** @param {{its: import("./runs.js").Range, which: import("./runs.js").Measure, runs: Run[], shown: string | null, onChoose: (id: string) => void}} props */
export function Chart({ its, which, runs, shown, onChoose }) {
  const box = useRef(/** @type {any} */ (null));
  const width = useWidth(box);
  const [under, setUnder] = useState(/** @type {string | null} */ (null)); // the run that the pointer or the focus is at
  const knob = its.vary;
  const far = (/** @type {Run} */ run) => run.far?.[which] ?? null;
  const known = runs.filter((run) => far(run) !== null);
  const ends = [runs[0].value, runs[runs.length - 1].value];
  const log = knob.factors && ends[0] > 0;
  const grid = known.length ? ticks(Math.max(LEAST_MM, AIR * Math.max(...known.map((run) => /** @type {number} */ (far(run)) * MM)))) : [0]; // no scale before there is something on it
  const top = grid[grid.length - 1] || 1;

  const inner = width - ROOM.left - ROOM.right;
  /** @param {number} value */
  const x = (value) => {
    const [a, b, v] = log ? [ends[0], ends[1], value].map(Math.log) : [ends[0], ends[1], value];
    return ROOM.left + LETTER_PX + Math.min(1, Math.max(0, (v - a) / (b - a || 1))) * (inner - 2 * LETTER_PX);
  };
  /** @param {number} mm */
  const y = (mm) => HEIGHT - ROOM.bottom - (mm / top) * (HEIGHT - ROOM.top - ROOM.bottom);
  const spot = (/** @type {Run} */ run) => ({ cx: x(run.value), cy: y(/** @type {number} */ (far(run)) * MM) });

  const near = its.nearest[which];
  const is = (/** @type {Run} */ run) => (near && near.kind !== "flat" && near.values.includes(run.value) ? near.kind : "other");
  const best = near && near.kind !== "flat" ? known.find((run) => far(run) === near.far) : null;
  const mark = t(near?.kind === "differs" ? "lab.farthest_here" : "lab.nearest_here");
  const looked = runs.find((run) => run.id === under) ?? null;

  /** The run whose value is nearest to a place on the chart. @param {any} event */
  const at = (event) => {
    const place = event.clientX - box.current.getBoundingClientRect().left;
    return known.reduce((a, b) => (Math.abs(x(b.value) - place) < Math.abs(x(a.value) - place) ? b : a), known[0])?.id ?? null;
  };
  /** @param {KeyboardEvent} event */
  const key = (event) => {
    const now = known.findIndex((run) => run.id === (under ?? shown));
    const next = { ArrowRight: now + 1, ArrowUp: now + 1, ArrowLeft: now - 1, ArrowDown: now - 1, Home: 0, End: known.length - 1 }[event.key];
    if (next === undefined || !known.length) return;
    event.preventDefault();
    const run = known[Math.min(known.length - 1, Math.max(0, next))];
    onChoose(run.id);
    box.current.querySelector(`[data-run="${run.id}"]`)?.focus();
  };
  const reachable = known.some((run) => run.id === shown) ? shown : known[0]?.id;
  const [from, to] = knob.band ?? [knob.value, knob.value];

  return html`
    <div ref=${box} class="lab-chart">
      ${width > 0 && html`
        <svg width=${width} height=${HEIGHT} role="radiogroup" aria-label=${t("lab.chart")} onKeyDown=${key}>
          ${knob.band && html`<rect class="lab-band" x=${x(from)} width=${Math.max(2, x(to) - x(from))} y=${ROOM.top} height=${HEIGHT - ROOM.top - ROOM.bottom} />`}
          ${grid.map((mm) => html`
            <line key=${mm} class=${mm ? "lab-grid" : "lab-grid zero"} x1=${ROOM.left} x2=${width - ROOM.right} y1=${y(mm)} y2=${y(mm)} />
            <text x=${ROOM.left - 6} y=${y(mm)} dy="0.32em" text-anchor="end">${plain(mm)}</text>
          `)}
          <line class="lab-own-line" x1=${x(its.own.value)} x2=${x(its.own.value)} y1=${ROOM.top - 6} y2=${y(0)} />
          <text x=${x(its.own.value)} y=${ROOM.top - 12} text-anchor=${anchor(x(its.own.value), width)}>
            ${t("lab.own", { value: written(knob, its.own.value) })}${best?.id === its.own.id && html`<tspan class="lab-best"> · ${mark}</tspan>`}
          </text>
          ${pairs(runs, far).map(([a, b]) => html`<line key=${a.id} class="lab-line" x1=${spot(a).cx} y1=${spot(a).cy} x2=${spot(b).cx} y2=${spot(b).cy} />`)}
          ${runs.filter((run) => far(run) === null).map((run) => html`<circle key=${run.id} class=${`lab-to-come ${run.state}`} cx=${x(run.value)} cy=${y(0)} r="3" />`)}
          ${known.map((run) => html`
            <g key=${run.id} data-run=${run.id} role="radio" aria-checked=${run.id === shown} tabindex=${run.id === reachable ? 0 : -1}
              aria-label=${t("lab.run_says", { value: written(knob, run.value), far: apart(/** @type {number} */ (far(run))) })}
              onFocus=${() => setUnder(run.id)} onBlur=${() => setUnder(null)}>
              ${run.id === shown && html`<circle class="lab-ring" ...${spot(run)} r="10" />`}
              <circle class=${`lab-point ${is(run)}`} ...${spot(run)} r=${is(run) === "other" ? 4.5 : 6} />
            </g>
          `)}
          ${best && best.id !== its.own.id && html`<text class="lab-best" x=${spot(best).cx} y=${Math.max(ROOM.top + 8, spot(best).cy - 14)} text-anchor=${anchor(spot(best).cx, width)}>${mark}</text>`}
          ${scale(ends, log, inner).map((value) => html`<text key=${value} x=${x(value)} y=${HEIGHT - 4} text-anchor="middle">${plain(value / readable(knob.unit, knob.value || ends[1]).factor)}</text>`)}
          <rect class="lab-field" x="0" y="0" width=${width} height=${HEIGHT} onPointerMove=${(/** @type {any} */ event) => event.pointerType === "mouse" && setUnder(at(event))}
            onPointerLeave=${() => setUnder(null)} onClick=${(/** @type {any} */ event) => at(event) && onChoose(/** @type {string} */ (at(event)))} />
        </svg>
        ${looked && far(looked) !== null && html`
          <p class="lab-tip" style=${`--x: ${spot(looked).cx / width}; --y: ${spot(looked).cy}px`} aria-hidden="true">
            <b>${apart(/** @type {number} */ (far(looked)))}</b> ${written(knob, looked.value)}
          </p>
        `}
      `}
    </div>
    <div class="lab-ends"><span>${say(knob.ends[0])}</span><span>${say(knob.ends[1])}</span></div>
  `;
}

/** Neighbours that both have a point: where a run broke or is still to come, the line breaks, too. @param {Run[]} runs @param {(run: Run) => number | null} far */
const pairs = (runs, far) => runs.slice(1).map((run, i) => [runs[i], run]).filter(([a, b]) => far(a) !== null && far(b) !== null);

/** @param {number} place @param {number} width */
const anchor = (place, width) => (place < width * 0.25 ? "start" : place > width * 0.75 ? "end" : "middle");

/** Three or four round numbers from 0 to a little more than `most`. @param {number} most */
export function ticks(most) {
  const rough = most / 3;
  const size = 10 ** Math.floor(Math.log10(rough));
  const step = [1, 2, 5, 10].map((times) => times * size).find((one) => one >= rough) ?? most;
  return Array.from({ length: Math.ceil(most / step - 1e-9) + 1 }, (_, i) => Number((i * step).toPrecision(6)));
}

/** Round values between the ends, as many as there is room for. @param {number[]} ends @param {boolean} log @param {number} room px */
export function scale([low, high], log, room) {
  const fits = Math.max(2, Math.floor(room / 48));
  const found = [];
  if (log) {
    for (let power = Math.floor(Math.log10(low)); power <= Math.log10(high); power++) for (const times of [1, 2, 5]) found.push(Number((times * 10 ** power).toPrecision(3)));
  } else {
    const step = ticks(high - low)[1];
    for (let k = Math.ceil(low / step); k * step <= high; k++) found.push(Number((k * step).toPrecision(6)));
  }
  const inside = found.filter((value) => value >= low * 0.999 && value <= high * 1.001);
  const every = Math.ceil(inside.length / fits);
  return inside.length < 2 ? [low, high] : inside.filter((_, i) => i % every === 0);
}

/** How wide the box is, now and later. @param {{current: any}} box */
function useWidth(box) {
  const [width, setWidth] = useState(0);
  useLayoutEffect(() => {
    const watch = new ResizeObserver(() => setWidth(box.current?.clientWidth ?? 0));
    watch.observe(box.current);
    return () => watch.disconnect();
  }, []);
  return width;
}
