// The real film over the computed car, seen by the same camera at the same moment: a line that one drags parts them.

import { effect } from "@preact/signals";
import { html } from "htm/preact";
import { useEffect, useRef, useState } from "preact/hooks";
import { Button } from "./parts.js";
import { at, home, known, like_film, set, t } from "./state.js";

/** @param {{film: any}} props */
export function Film({ film }) {
  const video = useRef(/** @type {any} */ (null));
  const [share, setShare] = useState(0.5); // of the picture, from the left, that the film has
  useEffect(() => {
    const its = /** @type {HTMLVideoElement} */ (video.current);
    let [address, gone] = ["", false];
    // Whole and at once: not every server hands out parts of a file, and without them a browser cannot go to a moment
    fetch(`data/${film.file}`).then((answer) => answer.blob()).then((file) => {
      if (!gone) its.src = address = URL.createObjectURL(file);
    });
    const last = film.t.length - 1;
    /** One jump at a time; when it is done, the moment may be another one. */
    const follow = () => {
      if (its.seeking || its.readyState < 1) return;
      const picture = Math.round(Math.min(last, Math.max(0, ((at.peek() - film.t[0]) / (film.t[last] - film.t[0])) * last)));
      const to = (picture + 0.5) / film.shown_hz;
      if (Math.abs(its.currentTime - to) > 0.4 / film.shown_hz) its.currentTime = to;
    };
    its.addEventListener("seeked", follow);
    its.addEventListener("loadedmetadata", follow);
    const end = effect(() => {
      at.value;
      follow();
    });
    return () => {
      gone = true;
      end();
      URL.revokeObjectURL(address);
    };
  }, []);
  return html`
    <figure class="lab-film" style=${`--share: ${share}; --aspect: ${film.size[0] / film.size[1]}`}>
      <video ref=${video} muted playsinline preload="auto" aria-label=${t("real")}></video>
      <figcaption class="stage-tag">${t("real")}</figcaption>
      <span class="stage-tag lab-ours">${t(known())}</span>
      <input class="lab-wipe" type="range" min="0" max="1" step="0.005" value=${share} aria-label=${t("wipe")} onInput=${(/** @type {any} */ event) => setShare(Number(event.currentTarget.value))} />
    </figure>
    ${!like_film() && html`<p class="lab-other">${t("film_speed", { n: Math.round(home.value.speed_mps * 3.6) })} <${Button} kind="film" onPress=${() => set(home.value)}>${t("like_film")}<//></p>`}
  `;
}
