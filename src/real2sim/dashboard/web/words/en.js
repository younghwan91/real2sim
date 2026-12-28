// Every word of the page in English: one part per view, one line per word. ko.js has the same keys in the same order.
// Each lane writes into the part of its own view; tests/dashboard/test_dashboard_words.py finds what is missing, unused or said twice.

export default {
  common: {
    home: "All scenes",
    nowhere: "There is nothing at this address.",
    other_language: "한국어",
    light: "Light",
    dark: "Dark",
    building: "This part is still being built.",
    close: "Close",
    cancel: "Cancel",
    again: "Try again",
  },
  ui: {
    play: "Play",
    pause: "Pause",
    step_back: "One picture back",
    step_on: "One picture on",
    speed: "Speed",
    time: "Time",
    typed: "{what} as a number",
    between: "From {low} to {high}",
    back_to: "Back to {value}",
  },
  unit: {
    s: "{n} s",
    min: "{n} min",
    px: "{n} px",
    frames: "{n} frames",
    about_s: "about {n} s",
    about_min: "about {n} min",
    usd: "${n}",
  },
  spend: {
    price: "{usd}, {time}",
    free: "Free, {time}",
    question: "This costs about {usd}. Start?",
    most: "It stops before {usd}.",
    yes: "Spend {usd} and start",
  },
  home: {
    title: "Scenes",
    drop: "Drop a video here",
    none: "No scenes yet.",
  },
  scene: {
    compare: "Compare",
    move: "Move",
    lab: "Try out",
  },
  compare: {},
  move: {
    preview: "Live preview",
    start: "Back to the start",
  },
  lab: {},
  make: {
    title: "New from a video",
  },
};
