// The scenes, as large moving previews. Lane dash-design goes on here.

import { html } from "htm/preact";
import { say, t, useAnswer } from "../state.js";
import { Link, Lost, Nothing } from "../ui/parts.js";

export function Home() {
  const { value: scenes, trouble } = useAnswer("scenes");
  return html`
    <h1>${t("home.title")}</h1>
    <ul class="home-scenes">
      <li><${Link} to="/new" class="home-new">${t("home.drop")}<//></li>
      ${scenes?.map(
        (/** @type {import("../api.js").Card} */ scene) => html`
          <li key=${scene.id}>
            <${Link} to=${`/scene/${scene.id}/compare`}>
              <video src=${scene.preview} autoplay muted loop playsinline></video>
              <span>${say(scene.title)}</span>
            <//>
          </li>
        `,
      )}
    </ul>
    ${trouble && html`<${Lost} trouble=${trouble} />`}
    ${scenes?.length === 0 && html`<${Nothing} title=${t("home.none")} />`}
  `;
}
