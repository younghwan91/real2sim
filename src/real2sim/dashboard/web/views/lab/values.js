// How the numbers that one varies are written.

import { html } from "htm/preact";
import { say, t } from "../../state.js";
import { amount, Icon } from "../../ui/parts.js";

/** @typedef {import("./runs.js").Knob} Knob */

/** The proper name of each kind, for whoever knows it. */
const EXACT = /** @type {Record<string, string>} */ ({
  friction: "lab.exact_friction",
  stiffness: "lab.exact_stiffness",
  weight: "lab.exact_weight",
  gap: "lab.exact_gap",
  speed: "lab.exact_speed",
  hand: "lab.exact_hand",
  height: "lab.exact_height",
  bounce: "lab.exact_bounce",
  rolling: "lab.exact_rolling",
  gravity: "lab.exact_gravity",
});

/** @param {string} kind */
export const exact = (kind) => t(EXACT[kind]);

/** @param {Knob} knob @param {number} value */
export const written = (knob, value) => amount(value, knob.unit);

/** What is varied, in one line: "Slipperiness, block on the table". @param {Knob} knob */
export const named = (knob) => (knob.of ? `${say(knob.say)}, ${say(knob.of)}` : say(knob.say));

/** The words on a button that unfolds. @param {{children: any}} props */
export const Unfolds = ({ children }) => html`<span class="lab-unfolds">${children}<${Icon} name="down" /></span>`;
