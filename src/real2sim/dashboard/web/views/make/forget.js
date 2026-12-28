import { html } from "htm/preact";
import { send } from "../../api.js";
import { say, t } from "../../state.js";
import { Button, Dialog } from "../../ui/parts.js";

/** The question before the copy of a video and the answers to it are deleted. @param {{film: {id: string, title: import("../../api.js").Say},
 * onClose: () => void, onGone: () => void}} props */
export function Forget({ film, onClose, onGone }) {
  const forget = async () => {
    await send(`drafts/${film.id}`, {}, "DELETE");
    onClose();
    onGone();
  };
  return html`
    <${Dialog} title=${t("make.forget_title", { name: say(film.title) })} onClose=${onClose}
      actions=${html`<${Button} onPress=${onClose}>${t("common.cancel")}<//><${Button} kind="main" onPress=${forget}>${t("make.forget_yes")}<//>`}>
      <p>${t("make.forget_what")}</p>
    <//>
  `;
}
