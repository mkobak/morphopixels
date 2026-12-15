// Hints: a small "i" button next to a caption or a label, whose text opens below it while the mouse
// rests on it or the keyboard's focus is on it, and after a click or a tap until the next one, a
// click elsewhere or Escape. In the page:
//
//   <span class="hint">
//     <button type="button" aria-label="About …" aria-describedby="x">i</button>
//     <span class="hint-text" id="x" role="tooltip">…</span>
//   </span>

const MARGIN = 12; // px kept free between an open hint and the sides of the window
const WIDTH = 380; // px, the widest a hint's text gets

export function addHints() {
  const hints = Array.from(document.querySelectorAll(".hint"), (hint) => {
    const button = hint.querySelector("button");
    const text = hint.querySelector(".hint-text");
    const reasons = new Set(); // what holds it open: "pointer", "focus" and "click"
    const update = () => {
      const open = reasons.size > 0;
      if (open && !hint.classList.contains("open")) place(hint, button, text);
      hint.classList.toggle("open", open);
      button.setAttribute("aria-expanded", String(open));
    };
    const set = (reason, on) => {
      if (on) reasons.add(reason);
      else reasons.delete(reason);
      update();
    };
    // A touch also sends pointer events, but has no resting over a button: there, a tap opens it.
    hint.addEventListener("pointerenter", (event) => event.pointerType === "mouse" && set("pointer", true));
    hint.addEventListener("pointerleave", (event) => event.pointerType === "mouse" && set("pointer", false));
    button.addEventListener("focus", () => button.matches(":focus-visible") && set("focus", true));
    button.addEventListener("blur", () => set("focus", false));
    button.addEventListener("click", () => set("click", !reasons.has("click")));
    button.setAttribute("aria-expanded", "false");
    const close = () => {
      reasons.clear();
      update();
    };
    return { hint, close };
  });
  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape") for (const { close } of hints) close();
  });
  document.addEventListener("pointerdown", (event) => {
    for (const { hint, close } of hints) if (!hint.contains(event.target)) close();
  });
}

// Below the button, starting a little to its left, but moved left as far as it takes to stay inside
// the window.
function place(hint, button, text) {
  const room = document.documentElement.clientWidth;
  const width = Math.min(WIDTH, room - 2 * MARGIN);
  const left = Math.min(Math.max(button.getBoundingClientRect().left - 12, MARGIN), room - MARGIN - width);
  text.style.width = `${width}px`;
  text.style.left = `${left - hint.getBoundingClientRect().left}px`;
}
