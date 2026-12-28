import { html } from "htm/preact";

/** Lines on a field of 20 x 20; those in SOLID are filled instead. */
const LINES = {
  start: "M5 4.5v11M16 5.2v9.6L8.2 10z",
  back: "M15 4.5v11M12 5.2v9.6L5.2 10z",
  next: "M5 4.5v11M8 5.2v9.6l6.8-4.8z",
  undo: "M7.5 4 4 7.5 7.5 11M4.3 7.5h7.2a4.5 4.5 0 0 1 0 9H8",
  redo: "M12.5 4 16 7.5 12.5 11M15.7 7.5H8.5a4.5 4.5 0 0 0 0 9H12",
  plus: "M10 4v12M4 10h12",
  minus: "M4 10h12",
  close: "m5 5 10 10M15 5 5 15",
  check: "m4 10.5 4 4L16 6",
  down: "m5 7.5 5 5 5-5",
  right: "m7.5 5 5 5-5 5",
  left: "m12.5 5-5 5 5 5",
  sun: "M10 6.6a3.4 3.4 0 1 0 0 6.8 3.4 3.4 0 0 0 0-6.8M10 2v1.5M10 16.5V18M2 10h1.5M16.5 10H18M4.35 4.35l1.05 1.05M14.6 14.6l1.05 1.05M4.35 15.65l1.05-1.05M14.6 5.4l1.05-1.05",
  moon: "M16.5 11.8A7 7 0 0 1 8.2 3.5a7 7 0 1 0 8.3 8.3",
  download: "M10 3.5v9M6 9l4 4 4-4M4 16.5h12",
  film: "M4.5 4h11A1.5 1.5 0 0 1 17 5.5v9a1.5 1.5 0 0 1-1.5 1.5h-11A1.5 1.5 0 0 1 3 14.5v-9A1.5 1.5 0 0 1 4.5 4M8.5 7.5v5l4-2.5z",
  move: "M10 3v14M3 10h14M7.8 5.2 10 3l2.2 2.2M7.8 14.8 10 17l2.2-2.2M5.2 7.8 3 10l2.2 2.2M14.8 7.8 17 10l-2.2 2.2",
  lift: "M10 3v14M6.8 6.2 10 3l3.2 3.2M6.8 13.8 10 17l3.2-3.2",
  turn: "M16 10a6 6 0 1 1-1.8-4.3M16.2 3v3.2H13",
  remove: "M4 6h12M8 6V4h4v2M5.5 6l.7 10h7.6l.7-10M8.5 9v4.5M11.5 9v4.5",
  ruler: "M3.2 13.2 13.2 3.2l3.6 3.6-10 10zM6.2 10.2l1.6 1.6M8.7 7.7l1.6 1.6M11.2 5.2l1.6 1.6",
  wipe: "M10 3v14M6.5 7 3.5 10l3 3M13.5 7l3 3-3 3",
  beside: "M3 5h6v10H3zM11 5h6v10h-6z",
  difference: "M7.8 5.2a4.8 4.8 0 1 0 0 9.6 4.8 4.8 0 0 0 0-9.6M12.2 5.2a4.8 4.8 0 1 0 0 9.6 4.8 4.8 0 0 0 0-9.6",
  expand: "M3.5 7.5v-4h4M12.5 3.5h4v4M16.5 12.5v4h-4M7.5 16.5h-4v-4",
  pencil: "m4 16 .7-3.2L13.5 4l2.5 2.5-8.8 8.8zM11.7 5.8l2.5 2.5",
  alert: "M10 3.2 17.5 16.3h-15zM10 8v4M10 14.2v.1",
};

const SOLID = {
  play: "M6 4.3v11.4c0 .7.7 1.1 1.3.7l8.8-5.7a.8.8 0 0 0 0-1.4L7.3 3.6C6.7 3.2 6 3.6 6 4.3",
  pause: "M6 4h2.2c.3 0 .6.3.6.6v10.8c0 .3-.3.6-.6.6H6a.6.6 0 0 1-.6-.6V4.6c0-.3.3-.6.6-.6M11.8 4H14c.3 0 .6.3.6.6v10.8c0 .3-.3.6-.6.6h-2.2a.6.6 0 0 1-.6-.6V4.6c0-.3.3-.6.6-.6",
  stop: "M6 5h8a1 1 0 0 1 1 1v8a1 1 0 0 1-1 1H6a1 1 0 0 1-1-1V6a1 1 0 0 1 1-1",
  more: "M4.5 8.5a1.5 1.5 0 1 0 0 3 1.5 1.5 0 0 0 0-3M10 8.5a1.5 1.5 0 1 0 0 3 1.5 1.5 0 0 0 0-3M15.5 8.5a1.5 1.5 0 1 0 0 3 1.5 1.5 0 0 0 0-3",
};

/** @typedef {keyof typeof LINES | keyof typeof SOLID} IconName */

/** A sign beside a word, or alone inside a control that has a name. It is never the only thing that says something.
 * @param {{name: IconName}} props */
export function Icon({ name }) {
  const path = /** @type {Record<string, string>} */ ({ ...LINES, ...SOLID })[name];
  return html`<svg class=${name in SOLID ? "icon solid" : "icon"} viewBox="0 0 20 20" aria-hidden="true"><path d=${path} /></svg>`;
}
