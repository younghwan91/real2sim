// The account that a rented computer needs. The page notices by itself when it is there.

import { html } from "htm/preact";
import { t, useAnswer } from "../../state.js";
import { Note } from "../../ui/parts.js";

const LOOK_S = 3;

/** Whether a computer can be rented from here; null: that is not known yet. @returns {boolean | null} */
export const useAccount = () => useAnswer("here", (now) => (now.account ? null : LOOK_S)).value?.account ?? null;

/** What is missing on this computer, and how one gets it. */
export function NoAccount() {
  return html`
    <${Note} kind="warn">
      <p><strong>${t("make.no_account")}</strong></p>
      <p>${t("make.account_why")}</p>
      <ol class="make-how">
        <li><a href="https://modal.com/signup" target="_blank" rel="noreferrer">${t("make.account_open")}</a></li>
        <li>${t("make.account_command")} <code lang="en">uv run modal setup</code></li>
      </ol>
    <//>
  `;
}
