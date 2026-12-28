import { html } from "htm/preact";
import { useId, useRef } from "preact/hooks";
import { t, useLayer } from "../state.js";
import { Button } from "./button.js";

const CLOSE_PX = 80;
const isPhone = () => matchMedia("(width < 900px)").matches;

/** What belongs to the stage and stands beside it. With `onClose` it is something one has opened: on a phone it then rises as a sheet from below,
 * leaves the stage in sight and goes away when it is pulled down.
 * @param {{title: string, onClose?: () => void, children?: any}} props */
export function Panel({ title, onClose, children }) {
  const name = useId();
  const sheet = useRef(/** @type {any} */ (null));
  const from = useRef(0);
  useLayer(Boolean(onClose) && isPhone(), () => onClose?.());
  /** @param {PointerEvent} event */
  const pulled = (event) => Math.max(0, event.clientY - from.current);
  /** @param {number} px */
  const lower = (px) => sheet.current.style.setProperty("--pulled", `${px}px`);
  const pull = {
    onPointerDown: (/** @type {any} */ event) => {
      from.current = event.clientY;
      event.currentTarget.setPointerCapture(event.pointerId);
    },
    onPointerMove: (/** @type {any} */ event) => event.currentTarget.hasPointerCapture(event.pointerId) && lower(pulled(event)),
    onPointerUp: (/** @type {any} */ event) => (pulled(event) > CLOSE_PX ? onClose?.() : lower(0)),
    onPointerCancel: () => lower(0),
  };
  return html`
    <section ref=${sheet} class=${onClose ? "panel opened" : "panel"} aria-labelledby=${name}>
      ${onClose && html`<div class="panel-grip" ...${pull}></div>`}
      <header>
        <h2 id=${name}>${title}</h2>
        ${onClose && html`<${Button} kind="quiet" icon="close" label=${t("common.close")} onPress=${onClose} />`}
      </header>
      ${children}
    </section>
  `;
}
