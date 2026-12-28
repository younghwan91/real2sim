import { html } from "htm/preact";
import { t } from "../state.js";

const WORDS = { real: "stage.real", drawn: "stage.drawn", simulated: "stage.simulated", live: "stage.live", exact: "stage.exact" };

/** Says on a stage what its picture is; there is none without it. "drawn" is a film that we drew ourselves and know the truth of, "exact" is
 * what the scene's own engine computed, "live" what the browser computes. @param {{is: keyof typeof WORDS, right?: boolean}} props */
export function Tag({ is, right = false }) {
  return html`<span class=${right ? "stage-tag right" : "stage-tag"}>${t(WORDS[is])}</span>`;
}
