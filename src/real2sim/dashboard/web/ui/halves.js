import { useComputed, useSignal, useSignalEffect } from "@preact/signals";
import { html } from "htm/preact";
import { useEffect, useRef } from "preact/hooks";
import { Tag } from "./tag.js";

const HAS_A_PICTURE = 2;
const calm = matchMedia("(prefers-reduced-motion: reduce)");

/** Fills a stage with one film, real on the left and simulated on the right of a line that the pointer takes along. `film` and `still` are a scene's
 * preview.mp4 and preview.jpg: they have both pictures beside each other, so that both are always of the same moment.
 * @param {{film: string, still: string | null, drawn: boolean, plays?: boolean}} props */
export function Halves({ film, still, drawn, plays = !calm.matches }) {
  const canvas = useRef(/** @type {any} */ (null));
  const video = useRef(/** @type {any} */ (null));
  const image = useRef(/** @type {any} */ (null));
  const line = useSignal(0.5);
  const where = useComputed(() => `--line: ${line.value}`);

  /** @param {any} event */
  const pull = ({ pointerType, clientX, currentTarget }) => {
    const { left, width } = currentTarget.getBoundingClientRect();
    if (pointerType === "mouse") line.value = (clientX - left) / width;
  };
  const draw = () => {
    if (!video.current) return;
    const begun = video.current.readyState >= HAS_A_PICTURE;
    const from = begun ? video.current : image.current;
    const [both, height] = begun ? [from.videoWidth, from.videoHeight] : [from.naturalWidth, from.naturalHeight];
    if (!both) return;
    const width = both / 2;
    const real = Math.round(width * line.peek());
    const { current: to } = canvas;
    if (to.width !== width || to.height !== height) Object.assign(to, { width, height });
    const pen = to.getContext("2d");
    if (real > 0) pen.drawImage(from, 0, 0, real, height, 0, 0, real, height);
    if (real < width) pen.drawImage(from, width + real, 0, width - real, height, real, 0, width - real, height);
  };
  useSignalEffect(() => {
    line.value;
    draw();
  });
  useEffect(() => {
    if (!plays) return video.current.pause();
    let next = 0;
    const show = () => {
      if (!video.current) return;
      draw();
      next = video.current.requestVideoFrameCallback(show);
    };
    show();
    video.current.play().catch(() => {}); // stopped again before it had begun
    return () => video.current?.cancelVideoFrameCallback(next);
  }, [plays]);
  return html`
    <div class="halves" style=${where} onPointerMove=${pull} onPointerLeave=${() => (line.value = 0.5)}>
      <canvas ref=${canvas}></canvas>
      <img ref=${image} src=${still} alt="" hidden onLoad=${draw} />
      <video ref=${video} src=${film} preload=${still ? "none" : "auto"} class="decoded" aria-hidden="true" muted loop playsinline onLoadedData=${draw}></video>
      <div class="halves-side"><${Tag} is=${drawn ? "drawn" : "real"} /></div>
      <div class="halves-side simulated"><${Tag} is="simulated" right /></div>
    </div>
  `;
}
