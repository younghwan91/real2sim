// The frame around every view: the way home, language and theme, and the view that the address names.

import { html, render } from "htm/preact";
import { useEffect, useState } from "preact/hooks";
import { language, place, t, theme } from "./state.js";
import { Button, Link } from "./ui/parts.js";

/** Every view is loaded when it is first needed. Each module exports one component under the name of its view. */
const VIEWS = {
  home: () => import("./views/home.js").then((module) => module.Home),
  scene: () => import("./views/scene.js").then((module) => module.Scene),
  make: () => import("./views/make.js").then((module) => module.Make),
  job: () => import("./views/make.js").then((module) => module.Job),
  nowhere: async () => () => html`<div class="nothing"><h1>${t("common.nowhere")}</h1><${Button} to="/">${t("common.home")}<//></div>`,
};

function App() {
  const { view, ...its } = place.value;
  const [shown, setShown] = useState(/** @type {{view: string, View: any} | null} */ (null));
  useEffect(() => {
    VIEWS[view]().then((View) => setShown({ view, View }));
  }, [view]);
  return html`
    <header class="top">
      <${Link} to="/" class="top-name">real2sim<//>
      <div class="top-choices">
        <${Button} kind="quiet" lang=${other()} onPress=${() => (language.value = other())}>${t("common.other_language")}<//>
        <${Button} kind="quiet" icon=${dark() ? "sun" : "moon"} label=${t(dark() ? "common.light" : "common.dark")}
          onPress=${() => (theme.value = dark() ? "light" : "dark")} />
      </div>
    </header>
    <main>${shown?.view === view && html`<${shown.View} ...${its} />`}</main>
  `;
}

/** @returns {import("./state.js").Language} */
const other = () => (language.value === "ko" ? "en" : "ko");
const dark = () => (theme.value === "auto" ? matchMedia("(prefers-color-scheme: dark)").matches : theme.value === "dark");

render(html`<${App} />`, /** @type {HTMLElement} */ (document.getElementById("page")));
