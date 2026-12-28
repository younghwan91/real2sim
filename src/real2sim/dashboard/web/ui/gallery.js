// Everything of ui/ as it is used, for development: /ui. Its sentences are examples and stand here, not in words/.

import { signal } from "@preact/signals";
import { html, render } from "htm/preact";
import { useState } from "preact/hooks";
import { language, say, theme } from "../state.js";
import { amount, Button, Chips, Dialog, Lost, Menu, Note, Nothing, NumberField, Panel, Segmented, Slider, Spend, Tabs, TextField, Things, toast, Transport, Waiting } from "./parts.js";

/** @param {string} en @param {string} ko */
const both = (en, ko) => say({ en, ko });

const SECONDS = 4;
const at = signal(1.3);
const playing = signal(false);
const speed = signal(1);
let last = 0;

/** @type {import("./transport.js").Player} */
const player = {
  at, playing, speed, slower: 1, seconds: SECONDS, fps: 30,
  play: () => {
    playing.value = true;
    last = performance.now();
    requestAnimationFrame(tick);
  },
  pause: () => (playing.value = false),
  seek: (t) => (at.value = t),
};

/** @param {number} now */
function tick(now) {
  if (!playing.value) return;
  at.value = (at.value + ((now - last) / 1000) * speed.value) % SECONDS;
  last = now;
  requestAnimationFrame(tick);
}

const MOMENTS = [ // as close to each other as those of the dominoes
  { t: 1.47, say: { en: "The stick touches", ko: "막대가 처음 닿음" } },
  { t: 1.67, say: { en: "The first one falls", ko: "처음 쓰러짐" } },
  { t: 1.77, say: { en: "The last one falls", ko: "마지막으로 쓰러짐" } },
  { t: 2.07, say: { en: "All are at rest", ko: "모두 멈춤" } },
];

const COLOURS = [["purple", "보라색"], ["blue", "파란색"], ["green", "초록색"], ["pink", "분홍색"], ["red", "빨간색"], ["yellow", "노란색"]];
const MANY = [
  ...COLOURS.map(([en, ko]) => ({ id: `block ${en}`, kind: "block", name: { en: `${en} wooden block`, ko: `${ko} 나무 블록` } })),
  { id: "stick", kind: "stick", name: { en: "stick on the turntable", ko: "회전판 위의 막대" } },
  ...COLOURS.slice(0, 4).map(([en, ko]) => ({ id: `ball ${en}`, kind: "ball", name: { en: `${en} rubber ball`, ko: `${ko} 고무공` } })),
  { id: "can", kind: "can", name: { en: "tin can", ko: "깡통" } },
];

function Gallery() {
  const [look, setLook] = useState("wipe");
  const [what, setWhat] = useState("friction");
  const [parts, setParts] = useState(["real"]);
  const [mass, setMass] = useState(0.02);
  const [friction, setFriction] = useState(0.18);
  const [name, setName] = useState("");
  const [size, setSize] = useState(/** @type {number | null} */ (null));
  const [asked, ask] = useState(false);
  const [opened, open] = useState(false);
  return html`
    <header class="top">
      <h1>${both("Parts", "부품")}</h1>
      <div class="top-choices">
        <${Button} kind="quiet" lang=${both("ko", "en")} onPress=${() => (language.value = /** @type {any} */ (both("ko", "en")))}>${both("한국어", "English")}<//>
        <${Button} kind="quiet" icon="moon" label=${both("Dark", "어둡게")} onPress=${() => (theme.value = theme.value === "dark" ? "light" : "dark")} />
      </div>
    </header>
    <main class="gallery">
      <section>
        <h2>${both("Buttons", "버튼")}</h2>
        <div class="acts">
          <${Button} kind="main">${both("Try it", "실험하기")}<//>
          <${Button} icon="undo">${both("Undo", "되돌리기")}<//>
          <${Button} icon="plus">${both("Add a thing", "물건 추가")}<//>
          <${Button} kind="quiet" icon="download">${both("Download", "내려받기")}<//>
          <${Button} icon="wipe" label=${both("Lay over", "겹쳐 보기")} pressed=${look === "wipe"} onPress=${() => setLook("wipe")} />
          <${Button} busy>${both("Computing", "계산 중")}<//>
          <${Button} off>${both("Not yet", "아직 안 됨")}<//>
          <${Menu} kind="quiet" icon="more" label=${both("More", "더 보기")} items=${[
            { say: both("Rename", "이름 바꾸기"), icon: "pencil", onPress: () => toast(both("Renamed.", "이름을 바꿨습니다.")) },
            { say: both("Take away", "치우기"), icon: "remove", onPress: () => toast(both("Taken away.", "치웠습니다."), { say: both("Undo", "되돌리기"), onPress: () => {} }) },
          ]} />
        </div>
      </section>
      <section>
        <h2>${both("Choices", "고르기")}</h2>
        <${Tabs} label=${both("Views", "보기")} places=${[
          { to: "?a", say: both("Compare", "비교"), here: true }, { to: "?b", say: both("Move", "움직이기"), here: false }, { to: "?c", say: both("Try out", "실험"), here: false, off: true },
        ]} />
        <${Segmented} label=${both("Pictures", "화면")} value=${look} onChange=${setLook} options=${[
          { value: "wipe", say: both("Overlaid", "겹쳐서"), icon: "wipe" }, { value: "beside", say: both("Side by side", "나란히"), icon: "beside" }, { value: "difference", say: both("Difference", "차이"), icon: "difference" },
        ]} />
        <${Chips} label=${both("What to change", "무엇을 바꿀까요?")} value=${what} onChange=${setWhat} options=${[
          { value: "friction", say: both("How slippery", "미끄러움") }, { value: "mass", say: both("Weight", "무게") }, { value: "gap", say: both("Gap", "간격") }, { value: "speed", say: both("Speed of the stick", "막대 빠르기") },
        ]} />
        <${Chips} many label=${both("Show", "보여 줄 것")} value=${parts} onChange=${setParts} options=${[
          { value: "real", say: both("The video", "영상") }, { value: "before", say: both("Before", "바꾸기 전") },
        ]} />
      </section>
      <section class="gallery-narrow">
        <h2>${both("Many things", "많은 물건")}</h2>
        <${Things} things=${MANY.map(({ id, kind, name }) => ({ id, kind, name: say(name) }))} onChoose=${(/** @type {string} */ id) => toast(id)} />
      </section>
      <section class="gallery-narrow">
        <h2>${both("Numbers and words", "숫자와 말")}</h2>
        <${Slider} label=${both("Weight", "무게")} value=${mass} was=${0.02} low=${0.002} high=${0.2} log unit="kg" onInput=${setMass} />
        <${Slider} label=${both("How slippery", "미끄러움")} exact=${both("friction \u03bc", "마찰계수 \u03bc")} word=${friction < 0.2 ? both("slippery", "잘 미끄러짐") : both("medium", "보통")}
          value=${friction} was=${0.18} low=${0.02} high=${1} step=${0.01} source=${both("Fitted to the video, \u00b1 0.02", "영상에 맞춘 값, \u00b1 0.02")} onInput=${setFriction} />
        <p>${amount(0.0425, "m")}, ${amount(1.25, "s")}, ${amount(3.2, "px")}</p>
        <${TextField} label=${both("What is this?", "무엇인가요?")} value=${name} placeholder=${both("such as: rubber ball", "예: 고무공")} most=${40} onChange=${setName}
          suggest=${[both("wooden block", "나무 블록"), both("rubber ball", "고무공")]} />
        <p>${both("It is as wide as", "너비는")} <${NumberField} label=${both("Width", "너비")} value=${size} low=${0.5} high=${200} unit="cm" onChange=${setSize} /></p>
      </section>
      <section>
        <h2>${both("Time", "시간")}</h2>
        <div class="stage gallery-stage"><span class="stage-tag">${both("Real", "실제")}</span><span class="stage-tag right">${both("Simulation", "시뮬레이션")}</span></div>
        <${Transport} player=${player} moments=${MOMENTS} />
      </section>
      <section>
        <h2>${both("Money", "비용")}</h2>
        <${Spend} say=${both("Make the simulation", "시뮬레이션 만들기")} usd=${1.2} minutes=${7} most=${1.5} onStart=${() => toast(both("Started.", "시작했습니다."))} />
        <${Spend} say=${both("Try it", "실험하기")} usd=${0} minutes=${0.25} onStart=${() => toast(both("Started.", "시작했습니다."))} />
      </section>
      <section>
        <h2>${both("What opens", "열리는 것")}</h2>
        <div class="acts">
          <${Button} data-open="dialog" onPress=${() => ask(true)}>${both("Dialog", "대화 상자")}<//>
          <${Button} data-open="panel" onPress=${() => open(!opened)}>${both("Panel, a sheet on a phone", "패널, 휴대폰에서는 시트")}<//>
        </div>
        ${opened && html`
          <${Panel} title=${both("Purple block", "보라색 블록")} onClose=${() => open(false)}>
            <${Slider} label=${both("Weight", "무게")} value=${mass} was=${0.02} low=${0.002} high=${0.2} log unit="kg" onInput=${setMass} />
            <${Slider} label=${both("How slippery", "미끄러움")} value=${friction} was=${0.18} low=${0.02} high=${1} step=${0.01} onInput=${setFriction} />
          <//>
        `}
        ${asked && html`
          <${Dialog} title=${both("Name this try", "이 실험에 이름 붙이기")} onClose=${() => ask(false)}
            actions=${html`<${Button} onPress=${() => ask(false)}>${both("Cancel", "그만두기")}<//><${Button} kind="main" onPress=${() => ask(false)}>${both("Keep", "남기기")}<//>`}>
            <p>${both("It stays in the list below the chart.", "그래프 아래 목록에 남습니다.")}</p>
          <//>
        `}
      </section>
      <section>
        <h2>${both("Sentences that stand out", "눈에 띄어야 하는 말")}</h2>
        <${Note}>${both("The pictures are from Physics-IQ, CC BY 4.0.", "영상 출처는 Physics-IQ, CC BY 4.0입니다.")}<//>
        <${Note} kind="warn">${both("The camera moves a little. The first second is still.", "카메라가 조금 흔들립니다. 처음 1초는 괜찮습니다.")}<//>
        <${Note} kind="bad">${both("The video is longer than 30 s.", "영상이 30초보다 깁니다.")}<//>
      </section>
      <section>
        <h2>${both("Nothing, waiting, lost", "없음, 기다림, 끊김")}</h2>
        <div class="gallery-three">
          <${Nothing} title=${both("No tries yet.", "아직 실험이 없습니다.")}><${Button}>${both("Begin with friction", "미끄러움부터 해 보기")}<//><//>
          <${Waiting} what=${both("Reading the scene", "장면을 읽는 중")} />
          <${Lost} trouble=${{ say: { en: "The dashboard does not answer. Is it still running?", ko: "대시보드가 응답하지 않습니다. 아직 실행 중인지 확인하세요." } }} again=${() => {}} />
        </div>
      </section>
    </main>
  `;
}

render(html`<${Gallery} />`, /** @type {HTMLElement} */ (document.getElementById("page")));
