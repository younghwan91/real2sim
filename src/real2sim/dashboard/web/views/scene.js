// A scene: its name, the three tabs, and one stage that stays where it is when the tab changes.
//
// A tab is a module with three components, each of which gets `scene`: `Stage` fills the stage, `Under` stands right below it (time, play),
// `Beside` next to it (facts, numbers). What they share, a module keeps in signals of its own.

import { html } from "htm/preact";
import { useEffect, useState } from "preact/hooks";
import { say, t, TABS, useAnswer } from "../state.js";
import { Link, Lost } from "../ui/parts.js";

const MODULES = {
  compare: () => import("./compare.js"),
  move: () => import("./move.js"),
  lab: () => import("./lab.js"),
};

/** @param {{id: string, tab: import("../state.js").Tab}} props */
export function Scene({ id, tab }) {
  const { value: scene, trouble } = useAnswer(`scenes/${id}`);
  const [view, setView] = useState(/** @type {any} */ (null));
  useEffect(() => {
    MODULES[tab]().then((module) => setView({ tab, module }));
  }, [tab]);
  if (!scene) return trouble && html`<${Lost} trouble=${trouble} />`;
  const [width, height] = scene.film.size;
  const { Stage, Under, Beside } = view?.tab === tab ? view.module : EMPTY;
  return html`
    <div class="scene-head">
      <h1>${say(scene.title)}</h1>
      <nav class="tabs">
        ${TABS.map((one) => html`<${Link} to=${`/scene/${id}/${one}`} aria-current=${one === tab ? "page" : null}>${t(`scene.${one}`)}<//>`)}
      </nav>
    </div>
    <div class="scene" style=${{ "--film": `${width} / ${height}` }}>
      <div class="stage"><${Stage} key=${id} scene=${scene} /></div>
      <div class="scene-under"><${Under} key=${id} scene=${scene} /></div>
      <aside class="scene-beside"><${Beside} key=${id} scene=${scene} /></aside>
    </div>
  `;
}

const EMPTY = { Stage: () => null, Under: () => null, Beside: () => null };
