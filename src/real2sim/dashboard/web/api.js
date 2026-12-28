// Everything the page asks the server. The shapes of the answers are those of the table in the interface; SI units.

/** @typedef {{en: string, ko: string}} Say */
/** One scene in the list. `job`: the run that is making it, or that did not get through. @typedef {{id: string, title: Say, kind: "rigid" | "soft",
 * state: "ready" | "running" | "failed", made: string, preview: string | null, still: string | null, can: string[], known: boolean, drawn: boolean,
 * job: string | null, progress: {say: Say, share: number | null, seconds_left: number | null} | null}} Card */
/** @typedef {{both: string, first: string, real: string, simulated: string, fps: number, frames: number, size: [number, number], t0: number,
 * middle: number}} Film `middle`: where across the picture things move, 0 to 1 */
/** @typedef {{id: string, t: number, say: Say}} Moment */
/** `real`: the same, measured in the film. @typedef {{id: string, say: Say, value: number, real: number | null, unit: string, measured_by: Say}} Fact */
/** @typedef {{id: string, label: Say, role: string, kind: string, size_m: number[], mass_kg: number | null, surface: string}} Thing */
/** A number that somebody can vary. `low` to `high` is worth a look, `least` to `most` possible; `ends` are both ends in words; `band` is where the fitted
 * value lies. @typedef {{name: string, kind: string, say: Say, of: Say | null, ends: [Say, Say], unit: string, value: number, low: number, high: number,
 * least: number, most: number, factors: boolean, band: [number, number] | null, provenance: string | null, tells: boolean | null}} Quantity */
/** @typedef {Card & {film: Film, moments: Moment[], facts: Fact[], things: Thing[], numbers: Quantity[], terms: string[], credit: string | null}} Scene */
/** @typedef {{version: string, libraries: "ready" | "fetching" | "failed", account: boolean, language: "en" | "ko"}} Here */

const PATIENCE_MS = 30_000;
const AGAIN_MS = 3_000;

/** What went wrong, in words for the person: `say` is in both languages, `code` is for programs. */
export class Trouble extends Error {
  /** @param {number} status @param {string} code @param {Say} say */
  constructor(status, code, say) {
    super(say.en);
    this.status = status;
    this.code = code;
    this.say = say;
  }
}

const SILENCE = { en: "The dashboard does not answer. Is it still running?", ko: "대시보드가 응답하지 않습니다. 아직 실행 중인지 확인하세요." };

/** @param {string} path below /api/ @param {RequestInit} [how] */
async function ask(path, how = {}) {
  const answer = await fetch(`/api/${path}`, { signal: AbortSignal.timeout(PATIENCE_MS), ...how }).catch(() => {
    throw new Trouble(0, "no_answer", SILENCE);
  });
  if (answer.ok) return answer;
  const { code, say } = await answer.json().catch(() => ({ code: "no_answer", say: SILENCE }));
  throw new Trouble(answer.status, code, say);
}

/** @param {string} path */
export const get = async (path) => (await ask(path)).json();

/** A file as it is. @param {string} path @param {Record<string, string>} [headers] such as `range`, for a part of it */
export const file = async (path, headers = {}) => (await ask(path, { headers })).blob();

/** @param {string} path @param {object} [body] @param {"POST" | "PUT" | "DELETE"} [method] */
export const send = async (path, body = {}, method = "POST") =>
  (await ask(path, { method, body: JSON.stringify(body), headers: { "content-type": "application/json" } })).json();

/** Send a file as it is. @param {string} path @param {File} file @param {(share: number) => void} sent 0 to 1 */
export function upload(path, file, sent) {
  return new Promise((done, fail) => {
    const request = new XMLHttpRequest();
    request.open("POST", `/api/${path}`);
    request.responseType = "json";
    request.upload.onprogress = (event) => sent(event.loaded / event.total);
    request.onerror = () => fail(new Trouble(0, "no_answer", SILENCE));
    request.onload = () => {
      const { status, response } = request;
      if (status < 300) done(response);
      else fail(new Trouble(status, response?.code ?? "no_answer", response?.say ?? SILENCE));
    };
    request.send(file);
  });
}

/** Hear what the server sends as it happens, until it has said all. The browser asks again by itself when the server falls silent, but not once it was
 * refused, as by a server that was started anew: then we ask, until somebody has opened its address in another tab. `silent` says when there is nothing
 * to hear, and when there is again. @param {string} path @param {(event: any) => void} heard @param {(is: boolean) => void} [silent]
 * @returns {() => void} ends it */
export function listen(path, heard, silent = () => {}) {
  let stop = () => {};
  const open = () => {
    const source = new EventSource(`/api/${path}`);
    stop = () => source.close();
    source.onmessage = (event) => heard(JSON.parse(event.data));
    source.onopen = () => silent(false);
    source.onerror = () => {
      silent(true);
      if (source.readyState !== EventSource.CLOSED) return;
      const later = setTimeout(open, AGAIN_MS);
      stop = () => clearTimeout(later);
    };
    source.addEventListener("end", stop);
  };
  open();
  return () => stop();
}
