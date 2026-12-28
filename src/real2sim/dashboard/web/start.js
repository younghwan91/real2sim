// The first file of the page. It needs no library, because at the very first start the server still fetches them; it says so meanwhile.

const WORDS = {
  en: {
    fetching: "Getting ready for the first time. This takes a few seconds.",
    failed: "For its first start the dashboard needs the internet, and there is no connection. It tries again every 10 seconds.",
    lost: "The dashboard does not answer. Is it still running?",
  },
  ko: {
    fetching: "처음 여는 준비를 하고 있습니다. 몇 초 걸립니다.",
    failed: "처음 시작할 때는 인터넷이 필요한데 연결되지 않습니다. 10초마다 다시 시도합니다.",
    lost: "대시보드가 응답하지 않습니다. 아직 실행 중인지 확인하세요.",
  },
};

const words = WORDS[(localStorage.getItem("language") ?? navigator.language).startsWith("ko") ? "ko" : "en"];
const page = /** @type {HTMLElement} */ (document.getElementById("page"));

/** @returns {Promise<"ready" | "fetching" | "failed" | "lost">} */
async function libraries() {
  try {
    return (await (await fetch("/api/here")).json()).libraries ?? "lost";
  } catch {
    return "lost";
  }
}

let state = await libraries();
while (state !== "ready") {
  page.innerHTML = `<p class="wait" role="status">${words[state]}</p>`;
  await new Promise((done) => setTimeout(done, 500));
  state = await libraries();
}
page.replaceChildren();

// When a network of this computer comes or goes, Chromium drops what it is loading, even from this computer. A module that got lost is loaded
// again with the page; the address keeps the place.
addEventListener("unhandledrejection", ({ reason }) => {
  if (reason instanceof TypeError && reason.message.includes("module")) setTimeout(() => location.reload(), 1000);
});
import("./app.js");

export {};
