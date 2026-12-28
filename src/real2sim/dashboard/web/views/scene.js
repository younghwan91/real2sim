// A scene: its name, the three tabs, and one stage that stays where it is when the tab changes.
//
// A tab is a module with three components, each of which gets `scene`: `Stage` fills the stage, `Under` stands right below it (time, play),
// `Beside` next to it (facts, numbers). What they share, a module keeps in signals of its own.

import { html } from "htm/preact";
import { useEffect, useState } from "preact/hooks";
import { say, t, useAnswer } from "../state.js";
import { Lost, Tabs, Waiting } from "../ui/parts.js";

const TABS = /** @type {const} */ ([
  { tab: "compare", word: "scene.compare", load: () => import("./compare.js") },
  { tab: "move", word: "scene.move", load: () => import("./move.js") },
  { tab: "lab", word: "scene.lab", load: () => import("./lab.js") },
]);

/** @param {{id: string, tab: import("../state.js").Tab}} props */
export function Scene({ id, tab }) {
  const { value: scene, trouble, ask } = useAnswer(`scenes/${id}`);
  const [view, setView] = useState(/** @type {any} */ (null));
  const name = scene && say(scene.title);
  useEffect(() => {
    TABS.find((one) => one.tab === tab)?.load().then((module) => setView({ tab, module }));
  }, [tab]);
  useEffect(() => {
    if (name) document.title = `${name} · real2sim`;
  }, [name]);
  if (!scene) return trouble ? html`<${Lost} trouble=${trouble} again=${ask} />` : html`<${Waiting} what=${t("scene.reading")} />`;
  const [width, height] = scene.film.size;
  const { Stage, Under, Beside } = view?.tab === tab ? view.module : EMPTY;
  return html`
    <div class="scene-head">
      <h1>${name}</h1>
      <${Tabs} label=${name} places=${TABS.map((one) => ({ to: `/scene/${id}/${one.tab}`, say: t(one.word), here: one.tab === tab }))} />
    </div>
    <div class="scene" style=${{ "--film": width / height }}>
      <div class="stage"><${Stage} key=${id} scene=${scene} /></div>
      <div class="scene-under"><${Under} key=${id} scene=${scene} /></div>
      <aside class="scene-beside"><${Beside} key=${id} scene=${scene} /></aside>
    </div>
    <footer class="scene-foot">
      ${scene.credit && html`<p lang="en">${scene.credit}</p>`}
      ${scene.terms.map((/** @type {string} */ text) => html`<p>${t("scene.terms", { terms: text })}</p>`)}
    </footer>
  `;
}

const EMPTY = { Stage: () => null, Under: () => null, Beside: () => null };
