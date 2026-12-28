import { html } from "htm/preact";
import { t } from "../state.js";

const WORDS = { real: "stage.real", drawn: "stage.drawn", simulated: "stage.simulated", live: "stage.live", here: "stage.here", exact: "stage.exact" };

/** Says on a stage what its picture is; there is none without it. "drawn" is a film that we drew ourselves and know the truth of, "exact" is
 * what the scene's own engine computed, "here" what the browser computes just as that engine does, "live" what it only computes about like it. @param {{is: keyof typeof WORDS, right?: boolean, hidden?: boolean}} props */
export function Tag({ is, right = false, hidden = false }) {
  return html`<span class=${right ? "stage-tag right" : "stage-tag"} hidden=${hidden}>${t(WORDS[is])}</span>`;
}
