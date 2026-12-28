import { html } from "htm/preact";
import { useId, useRef, useState } from "preact/hooks";
import { t } from "../state.js";
import { plain, readable, unitAlone, withUnit } from "./amount.js";
import { Button } from "./button.js";
import { Rail } from "./rail.js";

const NOTCHES = 200;

/** A number that one drags or types. All numbers come and go in the server's units; the page shows those that read best.
 * `exact` is the proper name of the quantity, `word` says the value in words, `was` is the value it came with and `source` where that is from.
 * `onInput` hears every step on the way, `onChange` only where it ends.
 * @param {{label: string, exact?: string, value: number, low: number, high: number, step?: number, log?: boolean, unit?: string, word?: string,
 *   was?: number, source?: string, onInput?: (value: number) => void, onChange?: (value: number) => void}} props */
export function Slider({ label, exact, value, low, high, step, log = false, unit = "", word, was, source, onInput, onChange }) {
  const id = useId();
  const its = readable(unit, was ?? high);
  const steps = step && !log ? Math.round((high - low) / step) : NOTCHES;
  /** @param {number} notch */
  const toValue = (notch) => {
    const raw = log ? low * (high / low) ** (notch / steps) : low + ((high - low) * notch) / steps;
    return notch <= 0 ? low : notch >= steps ? high : Number(raw.toPrecision(3));
  };
  /** @param {number} number */
  const toNotch = (number) => Math.round(steps * (log ? Math.log(number / low) / Math.log(high / low) : (number - low) / (high - low)));
  /** @param {number} number */
  const inWords = (number) => withUnit(plain(number / its.factor), its.unit);
  /** @param {number} next */
  const finish = (next) => (onChange ?? onInput)?.(next);
  const changed = was !== undefined && toNotch(value) !== toNotch(was);

  return html`
    <div class="slider">
      <div class="slider-top">
        <label for=${id}>${label}${exact && html` <small>${exact}</small>`}</label>
        ${word && html`<span class="slider-word">${word}</span>`}
        <${NumberField} label=${t("ui.typed", { what: label })} value=${value / its.factor} low=${low / its.factor} high=${high / its.factor}
          unit=${its.unit} by=${(high - low) / its.factor / 100} onChange=${(/** @type {number} */ shown) => finish(shown * its.factor)} />
      </div>
      <${Rail} id=${id} steps=${steps} at=${toNotch(value)} was=${was === undefined ? undefined : toNotch(was)}
        says=${[inWords(value), word].filter(Boolean).join(", ")}
        onMove=${(/** @type {number} */ notch) => onInput?.(toValue(notch))} onDone=${(/** @type {number} */ notch) => finish(toValue(notch))} />
      ${(source || changed) && html`
        <p class="slider-note">
          <span>${source}</span>
          ${changed && html`<${Button} kind="quiet" icon="undo" onPress=${() => finish(was)}>${t("ui.back_to", { value: inWords(was) })}<//>`}
        </p>
      `}
    </div>
  `;
}

/** A number to type, with its unit. What cannot be read brings the old number back; what lies outside becomes the nearest that is allowed.
 * @param {{label: string, value: number, low: number, high: number, unit?: string, by?: number, onChange: (value: number) => void}} props */
export function NumberField({ label, value, low, high, unit = "", by = 1, onChange }) {
  const [typed, setTyped] = useState(/** @type {string | null} */ (null));
  const field = useRef(/** @type {any} */ (null));
  const shown = typed ?? plain(value);
  const number = Number(shown.replace(",", ".").replace("\u2212", "-") || NaN);
  const wrong = !(number >= low && number <= high);

  /** @param {number} next */
  const give = (next) => {
    const allowed = Math.min(high, Math.max(low, next));
    if (Number.isFinite(allowed) && allowed !== value) onChange(allowed);
    setTyped(null);
  };
  /** @param {KeyboardEvent} event */
  const key = (event) => {
    const way = { ArrowUp: 1, ArrowDown: -1 }[event.key];
    if (way) give(Number((number + way * by * (event.shiftKey ? 10 : 1)).toPrecision(3)));
    else if (event.key === "Enter") give(number);
    else if (event.key === "Escape" && typed !== null) setTyped(null);
    else return;
    event.preventDefault();
    event.stopPropagation();
  };
  const limits = t("ui.between", { low: withUnit(plain(low), unit), high: withUnit(plain(high), unit) });
  return html`
    <span class="number">
      <input ref=${field} type="text" inputmode="decimal" autocomplete="off" size=${Math.max(2, shown.length)} value=${shown}
        aria-label=${`${label}${unit && `, ${unitAlone(unit)}`}`} aria-invalid=${wrong} aria-description=${limits} title=${limits}
        onFocus=${() => field.current.select()} onInput=${() => setTyped(field.current.value)} onKeyDown=${key} onBlur=${() => typed !== null && give(number)} />
      ${unit && html`<span class="unit" aria-hidden="true">${unitAlone(unit)}</span>`}
      ${wrong && html`<span class="number-limits" role="status">${limits}</span>`}
    </span>
  `;
}
