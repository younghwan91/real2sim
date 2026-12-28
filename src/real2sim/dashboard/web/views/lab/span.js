// The two ends of a range on one line, and on it the place where the scene's own number lies. Typed in, the ends can be upside down for a
// moment, when somebody changes both; whoever uses the range has to say so.

import { html } from "htm/preact";
import { say, t } from "../../state.js";
import { plain, readable, withUnit } from "../../ui/amount.js";
import { NumberField } from "../../ui/parts.js";
import { exact } from "./values.js";

const NOTCHES = 200;
const APART = 8; // notches that always lie between the ends
const TIMES = 20; // the line goes from a twentieth of the number to twenty times as much

/** @param {{knob: import("./runs.js").Knob, low: number, high: number, onChange: (low: number, high: number) => void}} props */
export function Span({ knob, low, high, onChange }) {
  const [least, most] = reach(knob);
  const its = readable(knob.unit, knob.value || most);
  /** @param {number} value */
  const toNotch = (value) =>
    Math.round(NOTCHES * Math.min(1, Math.max(0, knob.factors ? Math.log(value / least) / Math.log(most / least) : (value - least) / (most - least))));
  /** @param {number} notch */
  const toValue = (notch) => {
    const share = notch / NOTCHES;
    const value = knob.factors ? least * (most / least) ** share : least + (most - least) * share;
    return Math.min(most, Math.max(least, Number(value.toPrecision(2))));
  };
  const ends = [toNotch(low), toNotch(high)];
  /** @param {0 | 1} which @param {any} event */
  const pulled = (which, event) => {
    const notch = which ? Math.max(event.target.value, ends[0] + APART) : Math.min(event.target.value, ends[1] - APART);
    event.target.value = notch;
    onChange(which ? low : toValue(notch), which ? toValue(notch) : high);
  };
  const thumbs = /** @type {const} */ ([
    { which: 0, word: t("lab.from"), value: low },
    { which: 1, word: t("lab.to"), value: high },
  ]);
  const fields = [
    { label: t("lab.from"), value: low, give: (/** @type {number} */ value) => onChange(value, high) },
    { label: t("lab.to"), value: high, give: (/** @type {number} */ value) => onChange(low, value) },
  ];
  return html`
    <div class="lab-span" role="group" aria-label=${t("lab.range")}>
      <div class="lab-span-top">
        <span>${t("lab.range")} <small>${exact(knob.kind)}</small></span>
        <span class="lab-span-fields">
          ${fields.map(({ label, value, give }) => html`
            <${NumberField} key=${label} label=${label} value=${value / its.factor} low=${knob.least / its.factor} high=${knob.most / its.factor} unit=${its.unit}
              by=${(value || most / 10) / its.factor / 20} onChange=${(/** @type {number} */ shown) => give(shown * its.factor)} />
          `)}
        </span>
      </div>
      <div class="lab-span-line" style=${`--low: ${ends[0] / NOTCHES}; --high: ${ends[1] / NOTCHES}; --was: ${toNotch(knob.value || least) / NOTCHES}`}>
        <i></i>
        ${thumbs.map(({ which, word, value }) => html`
          <input key=${which} type="range" min="0" max=${NOTCHES} step="1" value=${ends[which]} aria-label=${word}
            aria-valuetext=${withUnit(plain(value / its.factor), its.unit)} onInput=${(/** @type {any} */ event) => pulled(which, event)} />
        `)}
      </div>
      <div class="lab-ends"><span>${say(knob.ends[0])}</span><span>${say(knob.ends[1])}</span></div>
    </div>
  `;
}

/** From where to where the line goes. @param {import("./runs.js").Knob} knob @returns {[number, number]} */
function reach({ factors, value, low, high, least, most }) {
  if (!factors) return [least, most];
  return [Math.max(least, Math.min(low, value / TIMES)), Math.min(most, Math.max(high, value * TIMES))];
}
