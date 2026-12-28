// What gets the focus by key is brought wholly into sight. Chromium does that by itself; Firefox and Safari are content with a part of it.

addEventListener("focusin", ({ target }) => {
  const one = /** @type {Element} */ (target);
  if (one.matches(":focus-visible")) (one.closest("label") ?? one).scrollIntoView({ block: "nearest", inline: "nearest" });
});
