import { html } from "htm/preact";
import { useId } from "preact/hooks";
import { t } from "../state.js";
import { plain, readable, withUnit } from "./amount.js";
import { Button } from "./button.js";
import { NumberField } from "./field.js";
import { Rail } from "./rail.js";

const NOTCHES = 200;

/** A number that one drags or types. All numbers come and go in the server's units; the page shows those that read best.
 * `exact` is the proper name of the quantity, `word` says the value in words, `was` is the value it came with and `source` where that is from.
 * `ends` are the names of its two ends: they stand below it, and the word is only spoken then.
 * `onInput` hears every step on the way, `onChange` only where it ends.
 * @param {{label: string, exact?: string, value: number, low: number, high: number, step?: number, log?: boolean, unit?: string, word?: string, ends?: [string, string],
 *   was?: number, source?: string, onInput?: (value: number) => void, onChange?: (value: number) => void}} props */
export function Slider({ label, exact, value, low, high, step, log = false, unit = "", word, ends, was, source, onInput, onChange }) {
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
        ${word && !ends && html`<span class="slider-word">${word}</span>`}
        <${NumberField} label=${t("ui.typed", { what: label })} value=${value / its.factor} low=${low / its.factor} high=${high / its.factor}
          unit=${its.unit} by=${(high - low) / its.factor / 100} onChange=${(/** @type {number} */ shown) => finish(shown * its.factor)} />
      </div>
      <${Rail} id=${id} steps=${steps} at=${toNotch(value)} was=${was === undefined ? undefined : toNotch(was)}
        says=${[inWords(value), word].filter(Boolean).join(", ")}
        onMove=${(/** @type {number} */ notch) => onInput?.(toValue(notch))} onDone=${(/** @type {number} */ notch) => finish(toValue(notch))} />
      ${ends && html`<p class="slider-ends" aria-hidden="true"><span>${ends[0]}</span><span>${ends[1]}</span></p>`}
      ${(source || changed) && html`
        <p class="slider-note">
          <span>${source}</span>
          ${changed && html`<${Button} kind="quiet" icon="undo" onPress=${() => finish(was)}>${t("ui.back_to", { value: inWords(was) })}<//>`}
        </p>
      `}
    </div>
  `;
}
