import { effect } from "@preact/signals";
import { html } from "htm/preact";
import { useLayoutEffect, useRef } from "preact/hooks";

const SURE_PX = 6;

/** The line with a thumb of Slider and Timeline, in steps from 0 to `steps`. It is the browser's own range input, so keys and screen readers
 * work by themselves. A finger that lands on it and goes up or down scrolls the page and changes nothing.
 * @param {{id?: string, label?: string, steps: number, at: number | import("@preact/signals").ReadonlySignal<number>, was?: number,
 *   says: string | import("@preact/signals").ReadonlySignal<string>, onMove: (step: number) => void, onDone?: (step: number) => void,
 *   onHold?: (held: boolean) => void}} props */
export function Rail({ id, label, steps, at, was, says, onMove, onDone, onHold }) {
  const bar = useRef(/** @type {any} */ (null));
  const grip = useRef({ held: false, sure: true, x: 0, before: 0 });
  const latest = useRef(at);
  latest.current = at;

  const read = () => Number(bar.current.value);
  /** @param {number} step */
  const show = (step) => {
    bar.current.value = step;
    bar.current.parentElement.style.setProperty("--at", step / steps);
  };
  const settle = () => show(typeof latest.current === "number" ? latest.current : latest.current.peek());

  useLayoutEffect(() => {
    if (typeof at === "number") return void (grip.current.held || show(at));
    return effect(() => {
      const step = at.value;
      if (!grip.current.held) show(step);
    });
  }, [at, steps]);

  const take = () => {
    grip.current.sure = true;
    onHold?.(true);
  };
  /** @param {PointerEvent} event */
  const down = (event) => {
    grip.current = { held: true, sure: false, x: event.clientX, before: read() };
    if (event.pointerType !== "touch") take();
  };
  const moved = () => {
    show(read());
    if (!grip.current.held || grip.current.sure) onMove(read());
  };
  /** @param {PointerEvent} event */
  const slid = (event) => {
    if (!grip.current.held || grip.current.sure || Math.abs(event.clientX - grip.current.x) < SURE_PX) return;
    take();
    onMove(read());
  };
  const up = () => {
    if (!grip.current.held) return;
    if (!grip.current.sure) {
      take();
      onMove(read());
    }
    grip.current.held = false;
    onHold?.(false);
    requestAnimationFrame(() => bar.current && settle());
  };
  const scrolled = () => {
    if (!grip.current.held) return;
    grip.current.held = false;
    if (grip.current.sure) onMove(grip.current.before);
    if (grip.current.sure) onHold?.(false);
    show(grip.current.before);
  };

  return html`
    <span class="rail" style=${was === undefined ? "" : `--was: ${was / steps}`}>
      ${was !== undefined && html`<i class="rail-was"></i>`}
      <input ref=${bar} type="range" min="0" max=${steps} step="1" id=${id} aria-label=${label} aria-valuetext=${says}
        onInput=${moved} onChange=${() => onDone?.(read())}
        onPointerDown=${down} onPointerMove=${slid} onPointerUp=${up} onPointerCancel=${scrolled} />
    </span>
  `;
}
