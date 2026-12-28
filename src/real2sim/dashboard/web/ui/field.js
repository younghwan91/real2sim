import { html } from "htm/preact";
import { useId, useRef, useState } from "preact/hooks";
import { t } from "../state.js";
import { plain, unitAlone, withUnit } from "./amount.js";

/** A few words to type, with their name above. `onChange` hears them when the field is left or Enter is pressed; `suggest` are answers to choose
 * from, `most` how many letters there may be.
 * @param {{label: string, value: string, placeholder?: string, most?: number, suggest?: string[], onChange: (value: string) => void}} props */
export function TextField({ label, value, placeholder, most, suggest = [], onChange }) {
  const id = useId();
  /** @param {any} event */
  const give = ({ currentTarget }) => currentTarget.value.trim() !== value && onChange(currentTarget.value.trim());
  return html`
    <div class="field">
      <label for=${id}>${label}</label>
      <input type="text" id=${id} value=${value} placeholder=${placeholder} maxlength=${most} autocomplete="off" list=${suggest.length ? `${id}-list` : undefined}
        onBlur=${give} onKeyDown=${(/** @type {KeyboardEvent} */ event) => event.key === "Enter" && !event.isComposing && give(event)} />
      ${suggest.length > 0 && html`<datalist id=${`${id}-list`}>${suggest.map((one) => html`<option key=${one} value=${one} />`)}</datalist>`}
    </div>
  `;
}

/** A number to type, with its unit. What cannot be read brings the old number back; what lies outside becomes the nearest that is allowed, and the
 * limits stay beside the field until somebody types again. A `value` of null is one that nobody has said yet: the field is empty, and that is not
 * wrong.
 * @param {{label: string, value: number | null, low: number, high: number, unit?: string, by?: number, onChange: (value: number) => void}} props */
export function NumberField({ label, value, low, high, unit = "", by = 1, onChange }) {
  const [typed, setTyped] = useState(/** @type {string | null} */ (null));
  const [cut, setCut] = useState(false); // it was given something else than what was typed
  const field = useRef(/** @type {any} */ (null));
  const shown = typed ?? (value === null ? "" : plain(value));
  const number = Number(shown.trim().replace(",", ".").replace("\u2212", "-") || NaN);
  const wrong = shown.trim() !== "" && !(number >= low && number <= high);

  /** @param {number} next */
  const give = (next) => {
    const allowed = Math.min(high, Math.max(low, next));
    setCut(typed !== null && typed.trim() !== "" && allowed !== next);
    if (Number.isFinite(allowed) && allowed !== value) onChange(allowed);
    setTyped(null);
  };
  /** @param {KeyboardEvent} event */
  const key = (event) => {
    const way = { ArrowUp: 1, ArrowDown: -1 }[event.key];
    if (way) give(Number.isNaN(number) ? low : Number((number + way * by * (event.shiftKey ? 10 : 1)).toPrecision(3)));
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
        onFocus=${() => field.current.select()} onInput=${() => (setCut(false), setTyped(field.current.value))} onKeyDown=${key} onBlur=${() => typed !== null && give(number)} />
      ${unit && html`<span class="unit" aria-hidden="true">${unitAlone(unit)}</span>`}
      ${(wrong || cut) && html`<span class="number-limits" role="status">${limits}</span>`}
    </span>
  `;
}
