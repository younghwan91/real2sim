import { html } from "htm/preact";
import { Icon } from "./icon.js";
import { Link } from "./link.js";

/** What one presses. `kind` is "main" for the one act that a view is about, "plain" for the others, "quiet" for what stands back, "film" for
 * what lies on a film, "play" for the round one below a stage. With an icon and no children it needs a `label`, its name. `to` leads to a place in the page, `href` to a file.
 * While `busy` or `off` it does nothing and keeps the focus.
 * @param {{kind?: "main" | "plain" | "quiet" | "film" | "play", icon?: import("./icon.js").IconName, label?: string, pressed?: boolean, busy?: boolean,
 *   off?: boolean, to?: string, href?: string, onPress?: (event: MouseEvent) => void, children?: any, [more: string]: any}} props */
export function Button({ kind = "plain", icon, label, pressed, busy = false, off = false, to, href, onPress, children, ...more }) {
  const its = {
    ...more,
    class: `button ${kind}${children ? "" : " bare"}`,
    "aria-label": label,
    title: children ? undefined : label,
    "aria-pressed": pressed,
    "aria-busy": busy || undefined,
    "aria-disabled": off || undefined,
  };
  /** @param {MouseEvent} event */
  const press = (event) => (busy || off ? event.preventDefault() : onPress?.(event));
  const sign = busy ? html`<span class="spin"></span>` : icon && html`<${Icon} name=${icon} />`;
  const words = children && html`<span>${children}</span>`;
  const inside = icon === "right" ? [words, sign] : [sign, words]; // what leads on stands behind the words
  if (to && !busy && !off) return html`<${Link} to=${to} ...${its}>${inside}<//>`;
  if (href) return html`<a href=${href} onClick=${press} ...${its}>${inside}</a>`;
  return html`<button type="button" onClick=${press} ...${its}>${inside}</button>`;
}
