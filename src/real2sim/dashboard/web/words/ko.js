// en.js 와 같은 열쇠, 같은 순서, 한 줄에 하나. 화면에 나오는 말은 합니다체와 -세요로 짧게 쓰고, 한 가지는 한 낱말로만 부릅니다.
// {thing:을} 은 값의 끝소리에 맞는 조사를 붙입니다(블록을, 막대를): fill.js

export default {
  common: {
    home: "모든 장면",
    nowhere: "이 주소에는 아무것도 없습니다.",
    other_language: "English",
    light: "밝게",
    dark: "어둡게",
    building: "아직 만들고 있는 부분입니다.",
    close: "닫기",
    cancel: "그만두기",
    again: "다시 시도",
  },
  ui: {
    play: "재생",
    pause: "멈춤",
    step_back: "한 화면 뒤로",
    step_on: "한 화면 앞으로",
    speed: "빠르기",
    time: "시간",
    typed: "{what}, 숫자로",
    between: "{low}에서 {high} 사이",
    back_to: "{value:으로} 되돌리기",
  },
  unit: {
    s: "{n}초",
    min: "{n}분",
    px: "{n}픽셀",
    frames: "{n}프레임",
    about_s: "약 {n}초",
    about_min: "약 {n}분",
    usd: "{n}달러",
  },
  spend: {
    price: "{usd}, {time}",
    free: "무료, {time}",
    question: "약 {usd:이} 듭니다. 시작할까요?",
    most: "{usd:을} 넘기 전에 멈춥니다.",
    yes: "{usd} 쓰고 시작",
  },
  home: {
    title: "장면",
    drop: "여기에 영상을 놓으세요",
    none: "아직 장면이 없습니다.",
  },
  scene: {
    compare: "비교",
    move: "움직이기",
    lab: "실험",
  },
  compare: {},
  move: {
    preview: "실시간 미리보기",
    start: "처음으로",
  },
  lab: {},
  make: {
    title: "영상으로 새로 만들기",
  },
};
