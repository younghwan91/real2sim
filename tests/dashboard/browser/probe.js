// Measures in the page itself what a person would stumble over; look.py calls one of the functions at a time.
(() => {
  const FINGER_PX = 43.5;
  const POINTER_PX = 23.5;
  const SMALLEST_TEXT_PX = 12;
  const EDGE_PX = 4; // of a field, which its text never touches

  const root = document.documentElement;
  const called = (element) => {
    const names = typeof element.className === "string" && element.className.trim() ? `.${element.className.trim().replace(/\s+/g, ".")}` : "";
    const text = (element.getAttribute("aria-label") ?? element.textContent ?? "").trim().replace(/\s+/g, " ").slice(0, 50);
    return `<${element.localName}${names}> ${text}`;
  };
  const visible = (element) => element.checkVisibility({ opacityProperty: true, visibilityProperty: true }) && !element.closest(".unseen");
  /** Behind an open dialog nothing can be pressed or has to be read. */
  const all = (selector) => [...(document.querySelector("dialog:modal") ?? document.body).querySelectorAll(selector)].filter(visible);

  /** What makes the page scroll sideways. */
  function beyond() {
    if (root.scrollWidth <= root.clientWidth) return [];
    const out = [...document.querySelectorAll("body *")].filter((one) => one.getBoundingClientRect().right > root.clientWidth + 0.5 && visible(one));
    const inner = out.filter((one) => !out.some((other) => other !== one && one.contains(other)));
    return inner.slice(0, 3).map((one) => `scrolls sideways by ${root.scrollWidth - root.clientWidth} px: ${called(one)}`);
  }

  /** The children that share a row or a grid; one that is only there for its own children is replaced by them. */
  const beside = (box) =>
    [...box.children].flatMap((one) => (getComputedStyle(one).display === "contents" ? beside(one) : visible(one) && /static|relative/.test(getComputedStyle(one).position) ? [one] : []));

  /** What stands on its neighbour because there is too little room for both. What lies in the same field of a grid was put there on purpose. */
  function crowded() {
    const found = [];
    for (const box of all("*").filter((one) => /^(inline-)?(flex|grid)$/.test(getComputedStyle(one).display))) {
      const its = beside(box).map((one) => ({ one, field: getComputedStyle(one).gridArea, at: one.getBoundingClientRect() }));
      its.forEach((a, k) => {
        for (const b of its.slice(k + 1)) {
          const [wide, high] = [Math.min(a.at.right, b.at.right) - Math.max(a.at.left, b.at.left), Math.min(a.at.bottom, b.at.bottom) - Math.max(a.at.top, b.at.top)];
          if (wide > 1 && high > 1 && (a.field !== b.field || /^auto/.test(a.field))) found.push(`stand on each other by ${Math.round(wide)} px: ${called(a.one)}, ${called(b.one)}`);
        }
      });
    }
    return found;
  }

  /** Words and buttons of which a part is cut off, by the edge of the window or by something around them, where nobody can scroll to it. A line
   * that ends in dots says so itself. */
  function cut() {
    const PRESSED = "a[href], button, input, select, textarea, summary";
    const found = new Map(); // each once, with the most that is missing of it
    const range = document.createRange();
    /** How far a box goes beyond what is shown of it, sideways and downwards. `inside`: the nearest that could cut it off. */
    const far = (box, inside) => {
      let { left, right, top, bottom } = box; // of which less and less is left
      const over = { x: 0, y: 0 };
      const scrolls = { x: false, y: false };
      let loose = false; // what is placed by itself is held only by something that is placed as well
      for (let one = inside; one; one = one.parentElement) {
        const { display, position, overflowX, overflowY, textOverflow } = getComputedStyle(one);
        if ((loose && position === "static") || display === "inline") continue;
        const around = one.getBoundingClientRect();
        const [x, y] = [around.left + one.clientLeft, around.top + one.clientTop];
        const [endX, endY] = [x + one.clientWidth, y + one.clientHeight];
        if (!scrolls.x && /hidden|clip/.test(overflowX)) {
          if (textOverflow !== "ellipsis") over.x = Math.max(over.x, x - left, right - endX);
          [left, right] = [Math.max(left, x), Math.min(right, endX)];
        }
        if (!scrolls.y && /hidden|clip/.test(overflowY)) {
          over.y = Math.max(over.y, y - top, bottom - endY);
          [top, bottom] = [Math.max(top, y), Math.min(bottom, endY)];
        }
        scrolls.x ||= /auto|scroll/.test(overflowX);
        scrolls.y ||= /auto|scroll/.test(overflowY);
        if (position === "fixed" || one.matches(":modal, :popover-open")) break;
        loose = position === "absolute";
      }
      if (!scrolls.x) over.x = Math.max(over.x, -left, right - root.clientWidth);
      return over;
    };
    const look = (one, box, inside) => {
      const { x, y } = far(box, inside);
      const [px, where] = box.width > 1 && x > 1 ? [x, ""] : y > box.height / 4 ? [y, " at its height"] : [0, ""]; // a letter is less high than its line
      const its = one.closest(PRESSED) ?? one;
      if (px > (found.get(its)?.px ?? 0)) found.set(its, { px, where });
    };
    for (const one of all(PRESSED)) look(one, one.getBoundingClientRect(), one.parentElement);
    for (const one of all("*"))
      for (const node of one.childNodes) {
        if (node.nodeType !== Node.TEXT_NODE || !node.data.trim()) continue;
        range.selectNodeContents(node);
        for (const box of range.getClientRects()) look(one, box, one);
      }
    return [...found].map(([one, { px, where }]) => `cut off by ${Math.round(px)} px${where}: ${called(one)}`);
  }

  /** What is wrong wherever one has scrolled to, in words. */
  function problems({ language, phone }) {
    const found = new Set([...beyond(), ...crowded(), ...cut()]);

    if (root.lang !== language) found.add(`<html lang> is ${root.lang}, not ${language}`);
    const heads = [...document.querySelectorAll("h1")].filter(visible).length;
    if (heads !== 1) found.add(`${heads} headings of the first order, not one`);

    for (const one of all("a[href], button, input, select, textarea, summary, [role=button]")) {
      const box = one.matches("[type=radio], [type=checkbox], [type=file]") ? one.closest("label") : one;
      if (!box || getComputedStyle(box).display === "inline") continue;
      const { width, height } = box.getBoundingClientRect();
      const least = phone && !box.closest(".timeline ol") ? FINGER_PX : POINTER_PX;
      if (width < least || height < least) found.add(`only ${Math.round(width)} x ${Math.round(height)} px to press: ${called(box)}`);
    }

    for (const one of all("*")) {
      const text = [...one.childNodes].filter((node) => node.nodeType === Node.TEXT_NODE).map((node) => node.data).join(" ").trim();
      if (!text) continue;
      const size = Number.parseFloat(getComputedStyle(one).fontSize);
      if (size < SMALLEST_TEXT_PX) found.add(`text of ${size} px: ${called(one)}`);
      if (language === "en" && /[가-힣]/.test(text) && !one.closest("[lang=ko]")) found.add(`Korean on the English page: ${called(one)}`);
      if (language === "ko" && !/[가-힣]/.test(text) && /([A-Za-z]{2,}\s+){2,}[A-Za-z]{2,}/.test(text) && !one.closest("[lang=en]"))
        found.add(`English on the Korean page: ${called(one)}`);
    }
    return [...found];
  }

  /** Every line of text that is in the window now and not covered, with its colour. Whether it can be read is seen on a picture, because the
   * ground may be a film. */
  function texts() {
    const touchable = new CSSStyleSheet(); // a <style> element is refused by the page's content policy
    touchable.replaceSync("* { pointer-events: auto !important }"); // so that a name on a film is found on top of it
    document.adoptedStyleSheets.push(touchable);
    const lines = [];
    const range = document.createRange();
    const add = (element, { x, y, width, height }) => {
      const free = [0.02, 0.5, 0.98].every((share) => {
        const top = document.elementFromPoint(x + width / 2, y + height * share); // what stays in the window lies over the edge of a line
        return top && (top === element || element.contains(top) || top.contains(element));
      });
      if (width < 2 || height < 2 || !free) return;
      const style = getComputedStyle(element);
      const size = Number.parseFloat(style.fontSize);
      let opacity = 1;
      for (let one = element; one; one = one.parentElement) opacity *= Number(getComputedStyle(one).opacity);
      const large = size >= 24 || (size >= 18.66 && Number(style.fontWeight) >= 600);
      lines.push({ of: called(element), x, y, width, height, color: style.color, opacity, large });
    };
    for (const one of all("*"))
      for (const node of one.childNodes) {
        if (node.nodeType !== Node.TEXT_NODE || !node.data.trim()) continue;
        range.selectNodeContents(node);
        for (const box of range.getClientRects()) add(one, box);
      }
    for (const field of all("input:not([type]), input[type=text], textarea")) {
      const { x, y, width, height } = field.getBoundingClientRect();
      if (field.value) add(field, { x: x + EDGE_PX, y: y + EDGE_PX, width: width - 2 * EDGE_PX, height: height - 2 * EDGE_PX });
    }
    document.adoptedStyleSheets.pop();
    return lines;
  }

  /** Where the focus is: what has it, whether that is wholly in the window, and whether one can see that it has it. */
  function focus() {
    const one = document.activeElement;
    if (!one || one === document.body || one.localName === "main") return null;
    const box = (one.closest("label") ?? one).getBoundingClientRect();
    const near = [one, one.firstElementChild, one.nextElementSibling, one.parentElement, one.closest("label"), one.parentElement?.querySelector(".rail-thumb")];
    const inFilm = one.matches("video[controls]") && !one.matches(":focus-visible"); // on one of its buttons: the browser's own, and so is their ring
    const ring = inFilm || near.some((its) => its && getComputedStyle(its).outlineStyle !== "none" && Number.parseFloat(getComputedStyle(its).outlineWidth) >= 2);
    const inside = box.top >= 0 && box.left >= 0 && box.bottom <= innerHeight + 1 && box.right <= innerWidth + 1;
    return { of: called(one), ring, inside: inside || box.height > innerHeight, box: { x: box.x, y: box.y, width: box.width, height: box.height } };
  }

  return { problems, texts, focus, beyond };
})()
