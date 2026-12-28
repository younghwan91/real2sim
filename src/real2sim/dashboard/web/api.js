// Everything the page asks the server. The shapes of the answers are those of the table in the interface; SI units.

/** @typedef {{en: string, ko: string}} Say */
/** @typedef {{id: string, title: Say, kind: "rigid" | "soft", state: "ready" | "running" | "failed", made: string, preview: string, still: string | null,
 *   drawn: boolean, known: boolean, can: string[], job?: string, progress?: {say: Say, share: number, seconds_left: number | null}}} Card */
/** @typedef {{both: string, first: string, real: string, simulated: string, fps: number, frames: number, size: [number, number], t0: number}} Film */
/** @typedef {{t: number, say: Say}} Moment */
/** @typedef {{id: string, say: Say, value: number, real: number | null, unit: string, measured_by: Say}} Fact `real`: the same thing in the film */
/** @typedef {{id: string, label: Say, role: string, kind: string, size_m: number[], mass_kg: number | null, surface: string}} Thing */
/** @typedef {{name: string, value: number, sigma: number, unit: string, low: number, high: number, provenance: string, say: Say}} Quantity */
/** @typedef {Card & {film: Film, moments: Moment[], facts: Fact[], things: Thing[], numbers: Quantity[], terms: string[]}} Scene */
/** @typedef {{version: string, libraries: string, account: boolean, language: "en" | "ko"}} Here */

const TOKEN = /** @type {HTMLMetaElement} */ (document.querySelector("meta[name=token]")).content;
const PATIENCE_MS = 30_000;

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

/** A whole file. @param {string} path */
export const whole = async (path) => (await ask(path)).blob();

/** @param {string} path @param {object} [body] @param {"POST" | "PUT" | "DELETE"} [method] */
export const send = async (path, body = {}, method = "POST") =>
  (await ask(path, { method, body: JSON.stringify(body), headers: { "content-type": "application/json", "x-real2sim-token": TOKEN } })).json();

/** Send a file as it is. @param {string} path @param {File} file @param {(share: number) => void} sent 0 to 1 */
export function upload(path, file, sent) {
  return new Promise((done, fail) => {
    const request = new XMLHttpRequest();
    request.open("POST", `/api/${path}`);
    request.setRequestHeader("x-real2sim-token", TOKEN);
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

/** Hear what the server sends as it happens. @param {string} path @param {(event: any) => void} heard @returns {() => void} ends it */
export function listen(path, heard) {
  const source = new EventSource(`/api/${path}`);
  source.onmessage = (event) => heard(JSON.parse(event.data));
  return () => source.close();
}
