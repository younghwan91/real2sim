// The frame around every view: the way home, language and theme, and the view that the address names.

import { html, render } from "htm/preact";
import { useEffect, useRef, useState } from "preact/hooks";
import { arrived, language, place, t, theme } from "./state.js";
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
  const id = "id" in its ? its.id : null;
  const [shown, setShown] = useState(/** @type {{view: string, View: any} | null} */ (null));
  const main = useRef(/** @type {HTMLElement | null} */ (null));
  useEffect(() => {
    VIEWS[view]().then((View) => setShown({ view, View }));
  }, [view]);
  useEffect(() => {
    document.title = "real2sim"; // until the view has a name of its own
  }, [view, id]);
  useEffect(() => {
    if (!arrived.value.times) return;
    main.current?.focus({ preventScroll: true });
    return scrollWhenThere(arrived.value.to);
  }, [arrived.value]);
  return html`
    <header class="top">
      <${Link} to="/" class="top-name">real2sim<//>
      <div class="top-choices">
        <${Button} kind="quiet" lang=${other()} onPress=${() => (language.value = other())}>${t("common.other_language")}<//>
        <${Button} kind="quiet" icon=${dark() ? "sun" : "moon"} label=${t(dark() ? "common.light" : "common.dark")}
          onPress=${() => (theme.value = dark() ? "light" : "dark")} />
      </div>
    </header>
    <main ref=${main} tabindex="-1">${shown?.view === view && html`<${shown.View} ...${its} />`}</main>
  `;
}

const PATIENCE_MS = 2000;

/** To this place on the page as soon as there is so much of it, unless the person has begun to scroll. @param {number} to @returns {() => void} ends it */
function scrollWhenThere(to) {
  scrollTo(0, to);
  const grown = new ResizeObserver(() => scrollTo(0, to));
  grown.observe(document.body);
  const end = () => grown.disconnect();
  for (const own of ["wheel", "touchmove", "keydown", "pointerdown"]) addEventListener(own, end, { once: true, passive: true });
  setTimeout(end, PATIENCE_MS);
  return end;
}

/** @returns {import("./state.js").Language} */
const other = () => (language.value === "ko" ? "en" : "ko");
const dark = () => (theme.value === "auto" ? matchMedia("(prefers-color-scheme: dark)").matches : theme.value === "dark");

render(html`<${App} />`, /** @type {HTMLElement} */ (document.getElementById("page")));
