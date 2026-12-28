// From a video to a scene in three steps, the film, the things, and what it costs; then the steps of the run as they happen.

import { html } from "htm/preact";
import { Begin } from "./make/begin.js";
import { DraftView } from "./make/draft.js";
import { JobView } from "./make/job.js";

/** `/new`, and `/new/<id>` for a film that came in. @param {{id: string | null}} props */
export const Make = ({ id }) => (id ? html`<${DraftView} key=${id} id=${id} />` : html`<${Begin} />`);

/** `/job/<id>`: a scene on its way. @param {{id: string}} props */
export const Job = ({ id }) => html`<${JobView} key=${id} id=${id} />`;
