// From a video to a scene in three steps, the film, the things, and what it costs; then the steps of the run as they happen.

import { html } from "htm/preact";
import { useEffect } from "preact/hooks";
import { say, t, useAnswer } from "../state.js";
import { Begin } from "./make/begin.js";
import { DraftView } from "./make/draft.js";
import { JobView } from "./make/job.js";

/** `/new`, and `/new/<id>` for a film that came in. @param {{id: string | null}} props */
export function Make({ id }) {
  return html`<${Head} draft=${id} />${id ? html`<${DraftView} key=${id} id=${id} />` : html`<${Begin} />`}`;
}

/** `/job/<id>`: a scene on its way. @param {{id: string}} props */
export function Job({ id }) {
  return html`<${Head} draft=${id.replace(/-[^-]*$/, "")} /><${JobView} key=${id} id=${id} />`;
}

/** @param {{draft: string | null}} props */
function Head({ draft }) {
  const { value } = useAnswer(draft ? `drafts/${draft}` : "drafts");
  const name = draft && value?.title ? say(value.title) : t("make.title");
  useEffect(() => {
    document.title = `${name} · real2sim`;
  }, [name]);
  return html`<h1 class="make-head">${name}</h1>`;
}
