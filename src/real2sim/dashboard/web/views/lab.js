// Try out: one number through a range, and which value is nearest to the video. What is asked stands in lab/ask.js, what came out of it in
// lab/found.js with lab/chart.js, a single try in lab/alone.js, the pictures in lab/stage.js, lab/strip.js and lab/film.js, and what the server
// says in lab/runs.js.

import { html } from "htm/preact";
import { useEffect } from "preact/hooks";
import { query } from "../state.js";
import { Alone } from "./lab/alone.js";
import { Ask } from "./lab/ask.js";
import { Found } from "./lab/found.js";
import { filmed } from "./lab/film.js";
import { open } from "./lab/runs.js";
import { Picture, Time } from "./lab/stage.js";
import { Strip, useReels } from "./lab/strip.js";

/** @typedef {{scene: import("../api.js").Scene}} Props */

/** Fills the stage. @param {Props} props */
export function Stage({ scene }) {
  useEffect(() => {
    filmed.value = scene;
    return open(scene.id);
  }, [scene.id]);
  return html`<${Picture} scene=${scene} />`;
}

/** Right below the stage. @param {Props} props */
export function Under({ scene }) {
  useReels(scene);
  return html`<${Time} scene=${scene} /><${Strip} />`;
}

/** Next to the stage: the question, and once it is asked the answer. */
export function Beside() {
  if (query.value.get("range")) return html`<${Found} />`;
  return query.value.get("run") ? html`<${Alone} />` : html`<${Ask} />`;
}
