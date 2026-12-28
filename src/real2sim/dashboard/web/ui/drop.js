import { signal } from "@preact/signals";
import { html } from "htm/preact";
import { useLayoutEffect, useState } from "preact/hooks";
import { t } from "../state.js";
import { Icon } from "./icon.js";

/** The video that somebody gave to the page, until the view that makes a scene of it takes it: `handed.value = null`. */
export const handed = signal(/** @type {File | null} */ (null));

const isPhone = matchMedia("(pointer: coarse)");

/** Where a video goes in. It may be dropped anywhere on the page while this is on it; a press opens the list of files, on a phone the camera
 * roll. What is no video is refused in words. `children` stand beside the words. @param {{onVideo: (file: File) => void, children?: any}} props */
export function Drop({ onVideo, children }) {
  const [over, setOver] = useState(false);
  const [refused, setRefused] = useState("");
  /** @param {File | undefined} file */
  const take = (file) => {
    if (!file) return;
    if (file.type && !file.type.startsWith("video/")) setRefused(file.name);
    else onVideo(file); // some browsers know no type for the .MOV of a phone; the server looks into the file
  };
  useLayoutEffect(() => dropping(setOver, take), [onVideo]); // whoever sees the card can already drop something
  return html`
    <label class=${over ? "drop over" : "drop"}>
      <input type="file" accept="video/*" class="unseen" aria-label=${t("drop.choose")} onChange=${(/** @type {any} */ event) => take(event.currentTarget.files[0])} />
      <${Icon} name="film" />
      <p>
        <strong>${t(over ? "drop.let_go" : isPhone.matches ? "drop.choose" : "drop.here")}</strong>
        <span role="status">${refused ? t("drop.no_video", { name: refused }) : t("drop.what")}</span>
      </p>
      ${children}
    </label>
  `;
}

/** Listens to the whole window, since a file let go beside the card would otherwise open in place of the page.
 * @param {(over: boolean) => void} over @param {(file: File | undefined) => void} take @returns {() => void} ends it */
function dropping(over, take) {
  const files = (/** @type {DragEvent} */ event) => event.dataTransfer?.types.includes("Files");
  const listeners = {
    dragover: (/** @type {DragEvent} */ event) => {
      if (!files(event)) return;
      event.preventDefault();
      over(true);
    },
    dragleave: (/** @type {DragEvent} */ event) => event.relatedTarget === null && over(false),
    drop: (/** @type {DragEvent} */ event) => {
      if (!files(event)) return;
      event.preventDefault();
      over(false);
      take(event.dataTransfer?.files[0]);
    },
  };
  const all = /** @type {[string, any][]} */ (Object.entries(listeners));
  for (const [name, listener] of all) addEventListener(name, listener);
  return () => all.forEach(([name, listener]) => removeEventListener(name, listener));
}
