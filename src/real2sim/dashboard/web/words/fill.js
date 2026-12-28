// Puts values into a sentence. In Korean `{thing:을}` brings the particle along that fits the last sound of the value: 블록을, 막대를.
// The server's sentences follow the same rule: tries/words.py.

const PAIRS = /** @type {Record<string, [string, string]>} */ ({ 을: ["을", "를"], 이: ["이", "가"], 은: ["은", "는"], 과: ["과", "와"], 으로: ["으로", "로"] });

/** The last sound of what is not written in Hangul, as it is read aloud: "l" for ㄹ, "x" for another consonant; none is a vowel. */
const READ = /** @type {Record<string, string>} */ ({ 0: "x", 1: "l", 3: "x", 6: "x", 7: "l", 8: "l", l: "l", m: "x", n: "x", r: "l" });
const UNITS = /** @type {[RegExp, string][]} */ ([[/\bk?g$/, "x"], [/\d\s*[cm]?m$/, ""]]);

/** @param {string} text @param {Record<string, string | number>} values */
export function fill(text, values) {
  return text.replace(/\{(\w+)(?::([가-힣]+))?\}/g, (_, name, particle) => {
    const value = String(values[name]);
    return particle ? value + fitting(particle, lastSound(value)) : value;
  });
}

/** @param {string} particle the one after a consonant @param {string} sound */
function fitting(particle, sound) {
  const [closed, open] = PAIRS[particle];
  return !sound || (particle === "으로" && sound === "l") ? open : closed;
}

/** @param {string} value */
function lastSound(value) {
  const said = value.replace(/[\s"'”’)\]]+$/, "");
  const unit = UNITS.find(([end]) => end.test(said));
  if (unit) return unit[1];
  const last = said.slice(-1);
  if (!/[가-힣]/.test(last)) return READ[last.toLowerCase()] ?? "";
  const final = (last.charCodeAt(0) - 0xac00) % 28;
  return final === 0 ? "" : final === 8 ? "l" : "x";
}
