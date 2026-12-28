// What the page is made of. Names, properties and classes are those of the dashboard's own parts, which take their place when this page becomes one of its views.

import { html } from "htm/preact";
import { useEffect, useId, useRef } from "preact/hooks";

const LINES = {
  sun: "M10 6.6a3.4 3.4 0 1 0 0 6.8 3.4 3.4 0 0 0 0-6.8M10 2v1.5M10 16.5V18M2 10h1.5M16.5 10H18M4.35 4.35l1.05 1.05M14.6 14.6l1.05 1.05M4.35 15.65l1.05-1.05M14.6 5.4l1.05-1.05",
  moon: "M16.5 11.8A7 7 0 0 1 8.2 3.5a7 7 0 1 0 8.3 8.3",
  film: "M4.5 4h11A1.5 1.5 0 0 1 17 5.5v9a1.5 1.5 0 0 1-1.5 1.5h-11A1.5 1.5 0 0 1 3 14.5v-9A1.5 1.5 0 0 1 4.5 4M8.5 7.5v5l4-2.5z",
  lock: "M5 9h10v7.5H5zM7 9V6.5a3 3 0 0 1 6 0V9",
  undo: "M7.5 4 4 7.5 7.5 11M4.3 7.5h7.2a4.5 4.5 0 0 1 0 9H8",
};
const SOLID = {
  play: "M6 4.3v11.4c0 .7.7 1.1 1.3.7l8.8-5.7a.8.8 0 0 0 0-1.4L7.3 3.6C6.7 3.2 6 3.6 6 4.3",
  pause: "M6 4h2.2c.3 0 .6.3.6.6v10.8c0 .3-.3.6-.6.6H6a.6.6 0 0 1-.6-.6V4.6c0-.3.3-.6.6-.6M11.8 4H14c.3 0 .6.3.6.6v10.8c0 .3-.3.6-.6.6h-2.2a.6.6 0 0 1-.6-.6V4.6c0-.3.3-.6.6-.6",
};
/** @typedef {keyof typeof LINES | keyof typeof SOLID} IconName */

/** @param {{name: IconName}} props */
export function Icon({ name }) {
  const path = /** @type {Record<string, string>} */ ({ ...LINES, ...SOLID })[name];
  return html`<svg class=${name in SOLID ? "icon solid" : "icon"} viewBox="0 0 20 20" aria-hidden="true"><path d=${path} /></svg>`;
}

/** @param {{kind?: "main" | "plain" | "quiet" | "film" | "play", icon?: IconName, label?: string, pressed?: boolean, onPress?: () => void, children?: any, [more: string]: any}} props */
export function Button({ kind = "plain", icon, label, pressed, onPress, children, ...more }) {
  return html`<button type="button" class=${`button ${kind}${children ? "" : " bare"}`} aria-label=${label} title=${children ? undefined : label} aria-pressed=${pressed} onClick=${onPress} ...${more}>
    ${icon && html`<${Icon} name=${icon} />`}${children && html`<span>${children}</span>`}
  </button>`;
}

/** @template T @param {{label: string, options: {value: T, say: string}[], value: T, onChange: (value: T) => void}} props */
export function Segmented({ label, options, value, onChange }) {
  const name = useId();
  const row = useRef(/** @type {any} */ (null));
  useEffect(() => { // a row that is wider than its place shows what is chosen
    const [all, one] = [row.current, row.current.querySelector("input:checked")?.parentElement].map((its) => its?.getBoundingClientRect());
    if (one) row.current.scrollLeft += one.left + one.width / 2 - (all.left + all.width / 2);
  }, [value, options.length]);
  return html`
    <div ref=${row} class="segmented" role="radiogroup" aria-label=${label}>
      ${options.map((one) => html`<label key=${one.value}><input type="radio" name=${name} checked=${one.value === value} onChange=${() => onChange(one.value)} /><span>${one.say}</span></label>`)}
    </div>
  `;
}

/** A number that one drags. `says` is what it is now, in words; `under` lies below the thumb: marks, for example. `off` holds it where it is.
 * @param {{label: string, value: number, low: number, high: number, step: number, says: string, onInput: (value: number) => void, under?: any, off?: boolean}} props */
export function Slider({ label, value, low, high, step, says, onInput, under, off = false }) {
  const id = useId();
  return html`
    <div class="slider">
      <div class="slider-top"><label for=${id}>${label}</label><output for=${id}>${says}</output></div>
      <div class="rail">
        ${under}
        <input id=${id} type="range" min=${low} max=${high} step=${step} value=${value} disabled=${off} aria-valuetext=${says} onInput=${(/** @type {any} */ event) => onInput(Number(event.currentTarget.value))} />
      </div>
    </div>
  `;
}
