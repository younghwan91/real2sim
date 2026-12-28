import { html } from "htm/preact";
import { useId, useLayoutEffect, useRef } from "preact/hooks";
import { t, useLayer } from "../state.js";
import { Button } from "./button.js";

/** A question or a form that has to be dealt with first; draw it while it is open. X, Esc, Back and a press beside it all call `onClose`, and the
 * focus goes back to where it was. `actions` stand at its foot, the main one last. `full` fills the window, near black in both themes, for pictures.
 * @param {{title: string, full?: boolean, onClose: () => void, actions?: any, children?: any}} props */
export function Dialog({ title, full = false, onClose, actions, children }) {
  const name = useId();
  const box = useRef(/** @type {any} */ (null));
  useLayer(true, onClose);
  useLayoutEffect(() => {
    const dialog = box.current;
    const before = /** @type {HTMLElement | null} */ (document.activeElement);
    dialog.showModal();
    return () => {
      dialog.close(); // as long as it is open, nothing beside it can have the focus
      before?.focus();
    };
  }, []);
  /** @param {Event} event */
  const cancel = (event) => {
    event.preventDefault();
    onClose();
  };
  /** @param {MouseEvent} event a press on the ground around the box hits the dialog itself */
  const beside = (event) => event.target === box.current && onClose();
  return html`
    <dialog ref=${box} class=${full ? "dialog full" : "dialog"} aria-labelledby=${name} onCancel=${cancel} onClick=${beside}>
      <div class="dialog-box">
        <header>
          <h2 id=${name}>${title}</h2>
          <${Button} kind="quiet" icon="close" label=${t("common.close")} onPress=${onClose} />
        </header>
        <div class="dialog-body">${children}</div>
        ${actions && html`<footer>${actions}</footer>`}
      </div>
    </dialog>
  `;
}
