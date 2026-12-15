// Draws the page's title in pixels: each letter from a small bitmap font, each pixel a square cell
// with a thin gap around it, like the cells of the grid.
//
// The title keeps its text for screen readers and search engines; the picture is hidden from
// them. A letter the font lacks leaves the title as plain text.

// Each letter is rows of "#" (a cell) and "." (none): 7 rows from the top of the capitals down to
// the baseline, and for "p" 2 more below it.
const GLYPHS = {
  M: ["#...#", "##.##", "#.#.#", "#...#", "#...#", "#...#", "#...#"],
  P: ["###.", "#..#", "#..#", "###.", "#...", "#...", "#..."],
  e: ["....", "....", ".##.", "#..#", "####", "#...", ".###"],
  h: ["#...", "#...", "###.", "#..#", "#..#", "#..#", "#..#"],
  i: ["#", ".", "#", "#", "#", "#", "#"],
  l: ["#", "#", "#", "#", "#", "#", "#"],
  o: ["....", "....", ".##.", "#..#", "#..#", "#..#", ".##."],
  p: ["....", "....", "###.", "#..#", "#..#", "#..#", "###.", "#...", "#..."],
  r: ["....", "....", "#.##", "##..", "#...", "#...", "#..."],
  s: ["....", "....", ".###", "#...", ".##.", "...#", "###."],
  x: [".....", ".....", "#...#", ".#.#.", "..#..", ".#.#.", "#...#"],
};
const ROWS = 9; // 7 down to the baseline, 2 below it
const CELL = 0.8; // a cell's side, in pixels of the font: the rest is the gap

function drawTitle(title) {
  const text = title.textContent.trim();
  if (![...text].every((letter) => letter in GLYPHS)) return;
  let path = "";
  let x = 0;
  for (const letter of text) {
    const rows = GLYPHS[letter];
    rows.forEach((row, y) => {
      [...row].forEach((pixel, dx) => {
        if (pixel === "#") path += `M${x + dx} ${y}h${CELL}v${CELL}h-${CELL}z`;
      });
    });
    x += rows[0].length + 1; // one empty column between letters
  }
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("viewBox", `0 0 ${x - 1} ${ROWS}`);
  svg.setAttribute("aria-hidden", "true");
  const shape = document.createElementNS("http://www.w3.org/2000/svg", "path");
  shape.setAttribute("d", path);
  shape.setAttribute("fill", "currentColor");
  shape.setAttribute("shape-rendering", "crispEdges");
  svg.append(shape);
  const words = Object.assign(document.createElement("span"), { className: "visually-hidden", textContent: text });
  title.replaceChildren(words, svg);
}

// The title is a link to the first part of the page.
drawTitle(document.querySelector("h1 a"));
