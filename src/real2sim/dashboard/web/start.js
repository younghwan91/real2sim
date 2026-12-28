// The first file of the page. It needs no library, because at the very first start the server still fetches them; it says so meanwhile.

const WORDS = {
  en: {
    fetching: "Getting ready for the first time. This takes a few seconds.",
    failed: "For its first start the dashboard has to fetch something ({hosts}), and nobody answers. Is this computer connected to the internet? It tries again every 10 seconds.",
    wrong: "Something that the dashboard has fetched for its first start is not what it should be. What it was stands in the window where the dashboard was started.",
    lost: "The dashboard does not answer. Is it still running?",
  },
  ko: {
    fetching: "처음 여는 준비를 하고 있습니다. 몇 초 걸립니다.",
    failed: "처음 시작할 때는 필요한 파일을 받아야 하는데({hosts}) 응답이 없습니다. 이 컴퓨터가 인터넷에 연결되어 있는지 확인해 주세요. 10초마다 다시 시도합니다.",
    wrong: "처음 시작할 때 받은 파일이 원래 것과 다릅니다. 어떤 파일인지는 대시보드를 시작한 창에 나와 있습니다.",
    lost: "대시보드가 응답하지 않습니다. 아직 실행 중인지 확인하세요.",
  },
};

const words = WORDS[(localStorage.getItem("language") ?? navigator.language).startsWith("ko") ? "ko" : "en"];
const page = /** @type {HTMLElement} */ (document.getElementById("page"));

/** Why the page cannot begin yet; "" when it can. */
async function waits() {
  try {
    const { libraries, lost } = await (await fetch("api/here")).json();
    if (libraries === "ready") return "";
    if (libraries === "failed") return lost ? words.failed.replace("{hosts}", lost) : words.wrong;
    return libraries === "fetching" ? words.fetching : words.lost;
  } catch {
    return words.lost;
  }
}

for (let why = await waits(); why; why = await waits()) {
  if (page.textContent !== why) page.replaceChildren(Object.assign(document.createElement("p"), { className: "wait", role: "status", textContent: why }));
  await new Promise((done) => setTimeout(done, 500));
}
page.replaceChildren();

// When a network of this computer comes or goes, Chromium drops what it is loading, even from this computer. A module that got lost is loaded
// again with the page; the address keeps the place.
addEventListener("unhandledrejection", ({ reason }) => {
  if (reason instanceof TypeError && reason.message.includes("module")) setTimeout(() => location.reload(), 1000);
});
import("./app.js");

export {};
