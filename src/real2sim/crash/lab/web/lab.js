// The page: the car on its stage with the line of time below it, and beside it what one can change.

import { html } from "htm/preact";
import { Changes } from "./changes.js";
import { Button } from "./parts.js";
import { about, language, t, theme } from "./state.js";
import { Theatre } from "./theatre.js";
import { Time } from "./time.js";

export function Lab() {
  return html`
    <header class="top">
      <h1>${t("title")} <small>${t("title_more")}</small></h1>
      <div class="top-choices">
        <${Button} kind="quiet" lang=${other()} onPress=${() => (language.value = other())}>${t("other_language")}<//>
        <${Button} kind="quiet" icon=${dark() ? "sun" : "moon"} label=${t(dark() ? "light" : "dark")} onPress=${() => (theme.value = dark() ? "light" : "dark")} />
      </div>
    </header>
    <main class="lab">
      <div class="lab-seen"><${Theatre} /><${Time} /></div>
      <div class="lab-beside"><${Changes} /><${Made} /></div>
    </main>
  `;
}

const other = () => (language.value === "ko" ? "en" : "ko");
const dark = () => (theme.value === "auto" ? matchMedia("(prefers-color-scheme: dark)").matches : theme.value === "dark");

/** Who made what one sees. */
function Made() {
  const its = about.value;
  if (!its) return null;
  return html`<footer class="lab-made">${its.credit.map((/** @type {string} */ line) => html`<p key=${line}>${line}</p>`)}</footer>`;
}
