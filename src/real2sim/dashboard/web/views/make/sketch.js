// What to film, drawn: the scenes that the page can make today.

import { html } from "htm/preact";

/** What to film: a phone on a stand looks at blocks in a row, and a stick on a turntable is about to touch the first of them. */
export function Sketch() {
  return html`
    <svg class="make-sketch" viewBox="0 0 320 132" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
      <path d="M8 104h304" />
      <path d="M36 52 24 104M36 52l12 52M36 52v52" />
      <rect x="28" y="22" width="16" height="32" rx="3" /><circle cx="40" cy="30" r="1.5" />
      <path d="m52 30 26-10M52 46l26 14" stroke-dasharray="2 5" />
      ${[96, 118, 140, 162, 184].map((x) => html`<rect class="thing" key=${x} x=${x} y="64" width="11" height="40" rx="2" />`)}
      <path d="M222 88v10c0 6 18 11 40 11s40-5 40-11V88" />
      <ellipse cx="262" cy="88" rx="40" ry="11" />
      <path class="thing" d="m203 76 62 13" stroke-width="4" />
      <path d="M286 66c-6-8-20-12-34-9m0 0 7-5m-7 5 5 7" />
    </svg>
  `;
}
