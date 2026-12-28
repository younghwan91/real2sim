import { html } from "htm/preact";
import { at, go } from "../state.js";

/** A link inside the page: a real address, without loading the page anew. @param {any} props */
export function Link({ to, children, ...rest }) {
  /** @param {MouseEvent} event */
  const follow = (event) => {
    if (event.button || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
    event.preventDefault();
    go(to);
  };
  return html`<a href=${at(to)} onClick=${follow} ...${rest}>${children}</a>`;
}
