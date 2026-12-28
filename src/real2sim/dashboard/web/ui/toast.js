// What was just done, said once: for eyes in a strip at the foot of the page, for ears in a region that is always there.

import { signal } from "@preact/signals";
import { html, render } from "htm/preact";
import { useEffect, useRef } from "preact/hooks";
import { Button } from "./button.js";

const STAYS_MS = 6000;

/** @typedef {{text: string, act?: {say: string, onPress: () => void}}} Note */
const note = signal(/** @type {Note | null} */ (null));
const spoken = signal("");

/** Say what was done, with the way back when there is one. Never the only sign of something that matters.
 * @param {string} text @param {Note["act"]} [act] such as { say: "Undo", onPress } */
export function toast(text, act) {
  note.value = { text, act };
  said(text);
}

/** For screen readers only. The same sentence twice is spoken twice. @param {string} text */
export function said(text) {
  spoken.value = "";
  setTimeout(() => (spoken.value = text), 50);
}

function Toast() {
  const strip = useRef(/** @type {any} */ (null));
  const waiting = useRef(0);
  const now = note.value;
  const stay = () => clearTimeout(waiting.current);
  const wait = () => {
    stay();
    waiting.current = setTimeout(() => (note.value = null), STAYS_MS);
  };
  useEffect(() => {
    if (!now) return;
    strip.current.showPopover(); // the top layer: it lies over a dialog, too
    wait();
    return stay;
  }, [now]);
  const act = () => {
    note.value = null;
    now?.act?.onPress();
  };
  return html`
    ${now && html`
      <div ref=${strip} class="toast" popover="manual" onPointerEnter=${stay} onPointerLeave=${wait} onFocusIn=${stay} onFocusOut=${wait}>
        <span>${now.text}</span>
        ${now.act && html`<${Button} kind="quiet" onPress=${act}>${now.act.say}<//>`}
      </div>
    `}
    <p class="unseen" aria-live="polite">${spoken}</p>
  `;
}

const place = document.body.appendChild(document.createElement("div"));
render(html`<${Toast} />`, place);
