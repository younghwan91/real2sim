import { effect } from "@preact/signals";
import { html } from "htm/preact";
import { useLayoutEffect, useRef } from "preact/hooks";

const SURE_PX = 6;

/** The line with a thumb of Slider and Timeline, in steps from 0 to `steps`. Keys and screen readers work on the browser's own range input, which
 * lies under it unseen. The pointer does not: there a finger that only scrolls past would change the number. Here it has to go sideways first.
 * `onMove` hears every step, `onDone` the last one, `onHold` when it is taken and let go; `was` is marked on the line.
 * @param {{id?: string, label?: string, steps: number, at: number | import("@preact/signals").ReadonlySignal<number>, was?: number,
 *   says: string | import("@preact/signals").ReadonlySignal<string>, onMove: (step: number) => void, onDone?: (step: number) => void,
 *   onHold?: (held: boolean) => void}} props */
export function Rail({ id, label, steps, at, was, says, onMove, onDone, onHold }) {
  const line = useRef(/** @type {any} */ (null));
  const input = useRef(/** @type {any} */ (null));
  const thumb = useRef(/** @type {any} */ (null));
  const grip = useRef(/** @type {{x: number, off: number, taken: boolean, before: number} | null} */ (null));
  const latest = useRef(at);
  latest.current = at;

  const read = () => Number(input.current.value);
  /** @param {number} step */
  const show = (step) => {
    input.current.value = step;
    line.current.style.setProperty("--at", step / steps);
  };
  /** @param {number} step */
  const move = (step) => {
    if (step === read()) return;
    show(step);
    onMove(step);
  };
  useLayoutEffect(() => {
    if (typeof at === "number") return void (grip.current?.taken || show(at));
    return effect(() => {
      const step = at.value;
      if (!grip.current?.taken) show(step);
    });
  }, [at, steps]);

  /** @param {PointerEvent} event */
  const under = (event) => {
    const { left, width } = line.current.getBoundingClientRect();
    const size = thumb.current.offsetWidth;
    const share = (event.clientX + (grip.current?.off ?? 0) - left - size / 2) / (width - size);
    return Math.round(steps * Math.min(1, Math.max(0, share)));
  };
  /** @param {PointerEvent} event */
  const take = (event) => {
    if (grip.current) grip.current.taken = true;
    onHold?.(true);
    move(under(event));
  };
  /** @param {any} event */
  const down = (event) => {
    if (event.button) return;
    const { left, width } = thumb.current.getBoundingClientRect();
    const off = left + width / 2 - event.clientX; // taken beside its middle, the thumb does not jump
    grip.current = { x: event.clientX, off: Math.abs(off) < width ? off : 0, taken: false, before: read() };
    if (event.pointerType === "touch") return;
    event.preventDefault(); // no text is selected on the way
    event.currentTarget.setPointerCapture(event.pointerId);
    input.current.focus();
    take(event);
  };
  /** @param {PointerEvent} event */
  const slide = (event) => {
    if (grip.current?.taken) move(under(event));
    else if (grip.current && Math.abs(event.clientX - grip.current.x) > SURE_PX) take(event);
  };
  /** @param {PointerEvent} event */
  const up = (event) => {
    if (!grip.current) return;
    if (!grip.current.taken) take(event);
    grip.current = null;
    onDone?.(read());
    onHold?.(false);
    requestAnimationFrame(() => input.current && show(typeof latest.current === "number" ? latest.current : latest.current.peek()));
  };
  /** The page scrolls. */
  const cancel = () => {
    if (grip.current?.taken) {
      move(grip.current.before);
      onHold?.(false);
    }
    grip.current = null;
  };
  const keyed = () => {
    show(read());
    onMove(read());
  };
  return html`
    <span ref=${line} class="rail" style=${was === undefined ? "" : `--was: ${was / steps}`}
      onPointerDown=${down} onPointerMove=${slide} onPointerUp=${up} onPointerCancel=${cancel}>
      ${was !== undefined && html`<i class="rail-was"></i>`}
      <input ref=${input} type="range" min="0" max=${steps} step="1" id=${id} aria-label=${label} aria-valuetext=${says}
        onInput=${keyed} onChange=${() => onDone?.(read())} />
      <i ref=${thumb} class="rail-thumb"></i>
    </span>
  `;
}
