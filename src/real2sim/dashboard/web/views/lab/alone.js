// One try by itself: what was changed in the scene, how far that is from the video, and what happens. Such a one comes from Move, or from the list
// of what was kept.

import { html } from "htm/preact";
import { say, t } from "../../state.js";
import { Button, Lost, Note, Panel, Waiting } from "../../ui/parts.js";
import { apart } from "./chart.js";
import { Facts } from "./facts.js";
import { Keep, Take, told } from "./found.js";
import { about, alone, leave, trouble } from "./runs.js";

export function Alone() {
  const its = alone.value;
  // Both are asked for at once, and which answer comes first is luck
  if (!its || !about.value) return trouble.value ? html`<${Lost} trouble=${trouble.value} />` : html`<${Waiting} what=${t("lab.reading")} />`;
  const changed = its.say.map(say);
  const film = about.value.measured_from !== "original";
  const [far, word] = film ? [its.against?.real, "lab.far_way"] : [its.against?.original, "lab.far_way_scene"];
  return html`
    <${Panel} title=${its.name ?? t("lab.changed")} onClose=${leave}>
      <ul class="lab-changes">${changed.length ? changed.map((line) => html`<li key=${line}>${line}</li>`) : html`<li>${t("lab.nothing_changed")}</li>`}</ul>
      ${its.why && html`<${Note} kind="warn">${say(its.why)}<//>`}
      ${(its.state === "waiting" || its.state === "running") && html`<p class="lab-quiet" role="status"><span class="spin"></span>${t("lab.running")}</p>`}
      ${its.tells && changed.length > 0 && html`<p class="lab-verdict"><b>${told(its.tells)}</b></p>`}
      ${far && far.way !== null && html`<p class="lab-quiet">${t(word, { far: apart(far.way) })}</p>`}
      ${its.state === "done" && html`<${Facts} id=${its.id} />`}
      <div class="acts">
        ${its.state === "done" && html`<${Keep} name=${its.name} proposal=${changed.join(", ").slice(0, 80)} /><${Take} />`}
        <${Button} kind="quiet" onPress=${leave}>${t("lab.other_thing")}<//>
      </div>
    <//>
  `;
}
