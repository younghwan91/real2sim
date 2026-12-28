// One of a few, or several of a few. The browser's own radio buttons and ticks lie under them, so the arrow keys work by themselves.

import { html } from "htm/preact";
import { useId } from "preact/hooks";
import { Icon } from "./icon.js";
import { Link } from "./link.js";

/** `exact` is the proper name of what `say` calls plainly. @template T @typedef {{value: T, say: string, exact?: string, icon?: import("./icon.js").IconName}} Option */

/** Two to four ways to look at the same thing. @template T
 * @param {{label: string, options: Option<T>[], value: T, onChange: (value: T) => void}} props */
export function Segmented({ label, options, value, onChange }) {
  return html`<div class="segmented" role="radiogroup" aria-label=${label}>${radios(options, value, onChange)}</div>`;
}

/** The places of one thing, as links: the address changes with them. One that is `off` cannot be gone to yet.
 * @param {{label: string, places: import("../state.js").Places}} props */
export function Tabs({ label, places }) {
  return html`
    <nav class="segmented" aria-label=${label}>
      ${places.map(({ to, say, here, off }) => {
        const inside = html`<span>${say}</span>`;
        return off ? html`<span key=${to} class="off">${inside}</span>` : html`<${Link} key=${to} to=${to} aria-current=${here ? "page" : undefined}>${inside}<//>`;
      })}
    </nav>
  `;
}

/** What to choose from, in as many lines as it needs. With `many`, `value` is a list and every chip goes on and off by itself. @template T
 * @param {{label: string, options: Option<T>[], value: T | T[], many?: boolean, onChange: (value: any) => void}} props */
export function Chips({ label, options, value, many = false, onChange }) {
  if (!many) return html`<div class="chips" role="radiogroup" aria-label=${label}>${radios(options, value, onChange)}</div>`;
  const chosen = /** @type {T[]} */ (value);
  /** @param {T} one */
  const turn = (one) => onChange(chosen.includes(one) ? chosen.filter((other) => other !== one) : [...chosen, one]);
  return html`
    <div class="chips" role="group" aria-label=${label}>
      ${options.map((one) => html`
        <label key=${one.value}>
          <input type="checkbox" checked=${chosen.includes(one.value)} onChange=${() => turn(one.value)} />${inside(one)}
        </label>
      `)}
    </div>
  `;
}

/** @template T @param {Option<T>[]} options @param {T | T[]} value @param {(value: T) => void} onChange */
function radios(options, value, onChange) {
  const name = useId();
  return options.map((one) => html`
    <label key=${one.value}>
      <input type="radio" name=${name} checked=${one.value === value} onChange=${() => onChange(one.value)} />${inside(one)}
    </label>
  `);
}

/** @param {Option<any>} option */
const inside = ({ say, exact, icon }) => html`<span>${icon && html`<${Icon} name=${icon} />`}${say}${exact && html`<small>${exact}</small>`}</span>`;
