// What to film, drawn: the scenes that the page can make today.

import { html } from "htm/preact";
import { useAnswer } from "../../state.js";

/** What to film. A phone on a stand looks at things on a table: at blocks in a row, whose first one a stick on a turntable is about to touch, or at several
 * things that a ball is rolling to. */
export function Sketch() {
  const { value } = useAnswer("drafts");
  if (!value) return null;
  return html`
    <svg class="make-sketch" viewBox="0 0 320 132" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
      <path d="M8 104h304" />
      <path d="M36 52 24 104M36 52l12 52M36 52v52" />
      <rect x="28" y="22" width="16" height="32" rx="3" /><circle cx="40" cy="30" r="1.5" />
      <path d="m52 30 26-10M52 46l26 14" stroke-dasharray="2 5" />
      ${value.several
        ? html`
            <circle class="thing" cx="114" cy="92" r="12" /><path d="M134 92h22m-7-6 7 6-7 6" />
            <rect class="thing" x="172" y="60" width="13" height="44" rx="2" />
            <rect class="thing" x="204" y="84" width="46" height="20" rx="2" /><path class="thing" d="M216 54h22v30h-22z" />
            <path class="thing" d="m264 62 5 42h20l5-42z" />
          `
        : html`
            ${[96, 118, 140, 162, 184].map((x) => html`<rect class="thing" key=${x} x=${x} y="64" width="11" height="40" rx="2" />`)}
            <path d="M222 88v10c0 6 18 11 40 11s40-5 40-11V88" />
            <ellipse cx="262" cy="88" rx="40" ry="11" />
            <path class="thing" d="m203 76 62 13" stroke-width="4" />
            <path d="M286 66c-6-8-20-12-34-9m0 0 7-5m-7 5 5 7" />
          `}
    </svg>
  `;
}
