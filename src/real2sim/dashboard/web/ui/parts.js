// What every view is made of. Lane dash-design goes on here.

import { html } from "htm/preact";
import { go, say } from "../state.js";

/** A link inside the page: a real address, without loading the page anew. @param {any} props */
export function Link({ to, children, ...rest }) {
  /** @param {MouseEvent} event */
  const follow = (event) => {
    if (event.button || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
    event.preventDefault();
    go(to);
  };
  return html`<a href=${to} onClick=${follow} ...${rest}>${children}</a>`;
}

/** Where there is nothing to show: one sentence, and below it what to do next. @param {any} props */
export function Nothing({ title, children }) {
  return html`<div class="nothing"><p>${title}</p>${children}</div>`;
}

/** What went wrong, in the server's words. @param {{trouble: import("../api.js").Trouble}} props */
export function Lost({ trouble }) {
  return html`<div class="nothing" role="alert"><p>${say(trouble.say)}</p></div>`;
}
