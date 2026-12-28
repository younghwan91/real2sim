import { html } from "htm/preact";
import { useId, useRef } from "preact/hooks";
import { Button } from "./button.js";
import { Icon } from "./icon.js";

const GAP_PX = 6;

/** @typedef {{say: string, icon?: import("./icon.js").IconName, checked?: boolean, onPress: () => void}} Item */

/** Several acts behind one button. The browser opens and closes it (Esc, a press elsewhere); arrow keys go through the items.
 * @param {{label?: string, icon?: import("./icon.js").IconName, kind?: "plain" | "quiet" | "film", items: Item[], children?: any}} props */
export function Menu({ label, icon, kind = "plain", items, children }) {
  const id = useId();
  const list = useRef(/** @type {any} */ (null));
  const opener = () => /** @type {HTMLElement} */ (document.getElementById(`${id}-button`));
  const buttons = () => /** @type {HTMLElement[]} */ ([...list.current.querySelectorAll("button")]);

  /** Below the button, above it when there is no room; never outside the window. @param {any} event */
  const place = (event) => {
    opener().setAttribute("aria-expanded", String(event.newState === "open"));
    if (event.newState !== "open") return;
    const at = opener().getBoundingClientRect();
    const { offsetWidth: width, offsetHeight: height } = list.current;
    const below = at.bottom + GAP_PX + height <= innerHeight;
    list.current.style.left = `${Math.max(GAP_PX, Math.min(at.left, innerWidth - width - GAP_PX))}px`;
    list.current.style.top = `${Math.max(GAP_PX, below ? at.bottom + GAP_PX : at.top - GAP_PX - height)}px`;
    (buttons().find((one) => one.getAttribute("aria-checked") === "true") ?? buttons()[0])?.focus();
  };
  /** @param {KeyboardEvent} event */
  const walk = (event) => {
    const all = buttons();
    const now = all.indexOf(/** @type {HTMLElement} */ (document.activeElement));
    const next = { ArrowDown: now + 1, ArrowUp: now - 1, Home: 0, End: all.length - 1 }[event.key];
    if (event.key === "Tab") list.current.hidePopover();
    if (next === undefined) return;
    event.preventDefault();
    all[(next + all.length) % all.length].focus();
  };
  return html`
    <${Button} id=${`${id}-button`} kind=${kind} icon=${icon} label=${label} aria-haspopup="menu" aria-expanded="false" popovertarget=${id}>${children}<//>
    <div ref=${list} id=${id} class="menu" role="menu" popover="auto" onToggle=${place} onKeyDown=${walk}>
      ${items.map(({ say, icon, checked, onPress }) => html`
        <button key=${say} type="button" role=${checked === undefined ? "menuitem" : "menuitemradio"} aria-checked=${checked} tabindex="-1"
          onClick=${() => { list.current.hidePopover(); onPress(); }}>
          ${icon && html`<${Icon} name=${icon} />`}<span>${say}</span>${checked && html`<${Icon} name="check" />`}
        </button>
      `)}
    </div>
  `;
}
