// Plays a film that holds both sides of a scene in one picture, real above simulated, so that one decoder and one clock serve both.
//
// Each picture is taken from the video once, as a `VideoFrame`, and whatever is drawn is drawn from that. A video that plays hands out a later
// picture when it is drawn a second time, so its two halves would show two moments.
//
// Which picture it is, the line of time learns from the picture. Not every browser knows: Firefox gives all of them the time 0, and what it says
// beside them belongs now and then to another one. So the film carries the number of each picture between its two halves (`media.py`).

import { effect, signal } from "@preact/signals";

/** @typedef {{address: string, fps: number, frames: number}} Film */
/** @typedef {import("../ui/transport.js").Player & {end: () => void}} FilmPlayer `end` stops it and gives everything back */

const BITS = 16; // black and white cells beside each other, the lowest bit first
const ROWS = 4; // that are read, in the middle of the picture
const SURE = 12;

const cells = /** @type {OffscreenCanvasRenderingContext2D} */ (new OffscreenCanvas(BITS, 1).getContext("2d", { willReadFrequently: true }));
/** So many pictures in a row bore the very time that belongs to their number. Reading takes some milliseconds, so after `SURE` of them this
 * browser is believed. */
let agreed = 0;

/** @param {VideoFrame} picture @param {number} fps */
function numberOf(picture, fps) {
  const said = Math.round((picture.timestamp * fps) / 1e6);
  if (agreed >= SURE) return said;
  cells.drawImage(picture, 0, picture.displayHeight / 2 - ROWS / 2, picture.displayWidth, ROWS, 0, 0, BITS, 1);
  const { data } = cells.getImageData(0, 0, BITS, 1);
  let number = 0;
  for (let bit = 0; bit < BITS; bit++) if (data[4 * bit] > 127) number += 2 ** bit;
  if (number !== said) agreed = 0;
  else if (number > 0) agreed++;
  return number;
}

/** What the controls show before there is a film to play, so that they stand in their place from the start.
 * @param {{fps: number, frames: number}} film @returns {import("../ui/transport.js").Player} */
export const noPlayer = ({ fps, frames }) => ({
  at: signal(0), playing: signal(false), speed: signal(1), fps, seconds: (frames - 1) / fps, play: () => {}, pause: () => {}, seek: () => {},
});

/** @param {HTMLVideoElement} video what decodes the film; it need not be seen @param {Film} film
 * @param {(picture: VideoFrame) => void} show gets every picture as it comes; it stays whole until the next one
 * @returns {FilmPlayer} */
export function filmPlayer(video, { address, fps, frames }, show) {
  const at = signal(0);
  const playing = signal(false);
  const speed = signal(1);
  let picture = /** @type {VideoFrame | null} */ (null);
  let wanted = /** @type {number | null} */ (null); // the picture that a seek is on its way to
  let waiting = 0;

  /** The picture that the video shows now goes on the stage. */
  const take = () => {
    let next;
    try {
      next = new VideoFrame(video);
    } catch {
      return; // Firefox calls before it has one; it calls again
    }
    picture?.close();
    picture = next;
    const number = numberOf(picture, fps);
    if (wanted === null) at.value = number / fps;
    show(picture);
  };
  const each = () => {
    waiting = video.requestVideoFrameCallback(each);
    take();
  };

  /** The middle of a picture's time: no rounding leads to its neighbour. @param {number} number */
  const go = (number) => (video.currentTime = (number + 0.5) / fps);
  const arrived = () => {
    if (wanted !== null && Math.floor(video.currentTime * fps) !== wanted) return go(wanted);
    wanted = null;
    take(); // by now it is there in every browser, whether one was called or not
  };

  const heard = new AbortController();
  video.addEventListener("seeked", arrived, heard);
  video.addEventListener("play", () => (playing.value = true), heard);
  video.addEventListener("pause", () => (playing.value = false), heard);
  waiting = video.requestVideoFrameCallback(each);
  Object.assign(video, { muted: true, loop: true, playsInline: true, preload: "auto", src: address });
  const paced = effect(() => {
    video.defaultPlaybackRate = video.playbackRate = speed.value;
  });

  return {
    at, playing, speed, fps,
    seconds: (frames - 1) / fps,
    play: () => void video.play().catch(() => (playing.value = false)), // a browser may want a press first
    pause: () => video.pause(),
    // While one seek is under way only the last wish is kept, so that a thumb that is dragged never waits for a queue of them.
    seek: (t) => {
      wanted = Math.min(frames - 1, Math.max(0, Math.round(t * fps)));
      at.value = wanted / fps;
      if (!video.seeking) go(wanted);
    },
    end: () => {
      paced();
      heard.abort();
      video.cancelVideoFrameCallback(waiting);
      video.pause();
      video.removeAttribute("src");
      video.load();
      picture?.close();
    },
  };
}
