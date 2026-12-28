// Two films beside each other, with a line that one drags, or their difference; the player is stage/player.js. Lane dash-compare goes on here.

import { html } from "htm/preact";
import { t } from "../state.js";
import { Nothing } from "../ui/parts.js";

/** @typedef {{scene: import("../api.js").Scene}} Props */

/** Fills the stage. @param {Props} props */
export function Stage({ scene }) {
  return html`<${Nothing} title=${t("common.building")} />`;
}

/** Right below the stage. @param {Props} props */
export function Under({ scene }) {
  return null;
}

/** Next to the stage. @param {Props} props */
export function Beside({ scene }) {
  return null;
}
