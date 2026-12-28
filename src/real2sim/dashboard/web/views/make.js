// From a video to a scene in three steps, and then the steps of the run as they happen. Lane dash-make goes on here.

import { html } from "htm/preact";
import { t } from "../state.js";
import { Nothing } from "../ui/parts.js";

/** `/new`, and `/new/<id>` for a draft that was begun. @param {{id: string | null}} props */
export function Make({ id }) {
  return html`<h1>${t("make.title")}</h1><${Nothing} title=${t("common.building")} />`;
}

/** `/job/<id>`: a run on its way. @param {{id: string}} props */
export function Job({ id }) {
  return html`<${Nothing} title=${t("common.building")} />`;
}
