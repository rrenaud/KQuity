"use strict";
const $ = selector => document.querySelector(selector);
const plot = $("#plot"), phone = matchMedia("(max-width: 600px)");
const RIDE = 700 / 20.9; // Seconds for a drone without speed to ride from the middle into the net.
const clamp = (value, low, high) => Math.min(high, Math.max(low, value));

// Everything is seen from the berry team's side, Blue.
// Across is the snail's track on the map, from the middle to the net. Up is the hive: each hole sits at the height of its berry.
const LEFT = 228, WIDE = 630, BOTTOM = 548, ROW = 42, SCALE = WIDE / 700, HIGH = 812, FULL = 938;
const TRACK = { top: BOTTOM + 24, wide: 780 * SCALE, high: 204 * SCALE, ground: 141 * SCALE };
const HIVE = { left: 32, top: BOTTOM - 540, wide: 192, high: 747 }, holeX = berries => HIVE.left + (berries % 2 ? 54 : 141);
const X = percent => LEFT + WIDE * percent / 100, Y = berries => BOTTOM - ROW * berries;

// Blue's win rate anywhere on the map.
function groundAt(percent, berries) {
  const row = clamp(berries * 4, 0, 44), low = Math.min(43, Math.floor(row)), column = clamp(percent, 0, 100), left = Math.min(99, Math.floor(column));
  const at = j => SURFACE.wins[j][left] + (SURFACE.wins[j][left + 1] - SURFACE.wins[j][left]) * (column - left);
  return 100 - at(low) - (at(low + 1) - at(low)) * (row - low);
}
// A contour of Blue's win rate: how far along the snail is, from no berries up to 11. Each end runs on to the edge of its row.
function contour(level) {
  const line = SURFACE.wins.map((row, j) => {
    const after = row.findIndex(value => value >= 100 - level);
    return [after < 0 ? 100 : after && after - 1 + (100 - level - row[after - 1]) / (row[after] - row[after - 1]), j / 4];
  });
  return [[line[0][0], -0.5], ...line, [line[44][0], 11.5]];
}
const LEVELS = [10, 20, 30, 40, 50, 60, 70, 80];
// The part of a contour that is inside the map. The even line ends at its last dot.
const lineOf = level => {
  const line = level === 50 ? contour(level).slice(0, -1) : contour(level), inside = line.map(([x]) => x > 0 && x < 100);
  return line.filter((_, j) => inside[j] || inside[j - 1] || inside[j + 1]);
};
const pathOf = points => "M" + points.map(([x, y]) => `${X(x).toFixed(1)} ${Y(y).toFixed(1)}`).join("L");
const shade = middle => `color-mix(in oklab, var(${middle < 50 ? "--gold" : "--blue"}) ${Math.round(100 * (0.12 + 0.88 * (Math.abs(middle - 50) - 5) / 40))}%, var(--mid))`;
// Gold on the snail, at the size it has on the map: 56 by 45 game pixels, each two map pixels wide. It stands at the given spot.
const RIDER = { wide: 112 * SCALE, high: 90 * SCALE };
const snailAt = (x, y, size = 1) => `<image class="picture" href="snail.png" x="${x - RIDER.wide * size / 2}" y="${y - RIDER.high * size}" width="${RIDER.wide * size}" height="${RIDER.high * size}"/>`;

const text = (x, y, content, extra = "") => `<text x="${x.toFixed(1)}" y="${y.toFixed(1)}" ${extra}>${content}</text>`;
// Where the win rate of each contour is written, and which spots along the track have a label.
const labelsAt = () => phone.matches ? { 80: 10.75, 60: 10.25, 40: 3.5, 20: 2 } : { 80: 10.75, 70: 10.25, 60: 10.25, 40: 1, 30: 1, 20: 1, 10: 1 };
const ticksAt = () => phone.matches ? [0, 50, 100] : [0, 25, 50, 75, 100];
const tickName = percent => percent === 0 ? "Middle" : percent === 100 ? "Net" : `${percent}%`;
function draw() {
  const big = phone.matches;
  let out = `<rect x="${LEFT}" y="${Y(11.5)}" width="${WIDE}" height="${12 * ROW}" fill="${shade(95)}"/>`;
  for (let level = 90; level > 0; level -= 10) out += `<path d="${pathOf(contour(level))}L${X(100)} ${Y(11.5)}L${X(100)} ${Y(-0.5)}z" fill="${shade(level - 5)}"/>`;
  out += `<rect x="${LEFT}" y="${Y(12.5)}" width="${WIDE}" height="${ROW - 2}" fill="#144fb1"/>` + text(X(50), Y(12) - 1, "12th berry: Blue wins", 'class="over"');
  for (const level of LEVELS) if (level !== 50) out += `<path class="contour" data-level="${level}" d="${pathOf(lineOf(level))}"/>`;
  // The labels keep clear of the even line and of each other.
  for (const [level, berries] of Object.entries(labelsAt())) {
    const [percent] = contour(Number(level))[Math.round(berries * 4) + 1];
    out += text(X(Math.max(percent, big ? 6 : 4)), Y(berries), `${level}%`, `class="level" data-level="${level}"`);
  }
  out += `<path class="contour even" data-level="50" d="${pathOf(lineOf(50))}"/><g id="dots"></g>`;
  const [a, b] = [SURFACE.even[7], SURFACE.even[9]], tilt = -Math.atan2(2 * ROW, WIDE * (b - a) / 100) * 180 / Math.PI;
  const mx = X((a + b) / 2) + 15, my = Y(8) + 19;
  out += text(mx, my, "Even game", `class="level even-name" transform="rotate(${tilt} ${mx} ${my})"`);
  out += text(X(big ? 22 : 20), Y(9.6), "Blue ahead", 'class="side"') + text(X(76.5), Y(3.6), "Blue behind", 'class="side"');

  out += text(big ? 14 : 16, Y(6), "Berries in Blue's hive", `class="title" transform="rotate(-90 ${big ? 14 : 16} ${Y(6)})"`);
  out += `<image class="picture" href="hive.png" x="${HIVE.left}" y="${HIVE.top}" width="${HIVE.wide}" height="${HIVE.high}"/><g id="hive"></g>`;
  out += `<image class="picture" href="track.png" x="${LEFT}" y="${TRACK.top}" width="${TRACK.wide}" height="${TRACK.high}" preserveAspectRatio="none"/>`;
  const under = TRACK.top + TRACK.high + (big ? 16 : 13);
  for (const percent of ticksAt()) out += text(X(percent), under, tickName(percent));
  out += text(X(50), under + (big ? 27 : 23), "How far Gold's snail is to the net", 'class="title"');
  plot.innerHTML = out + '<g id="point"></g>';
  place();
}

// The point stays on one contour, at a whole number of berries, or goes anywhere when it is on none.
let held = 50, hot = null, here = { berries: 7, percent: SURFACE.even[7] };
const stops = Object.fromEntries(LEVELS.map(level => [level, (level === 50 ? SURFACE.even : contour(level).filter((_, j) => j % 4 === 1).map(([percent]) => percent))
  .map((percent, berries) => ({ percent, berries })).filter(({ percent }) => percent > 0 && percent < 100)]));
function place() {
  raised ? overlay() : mark();
  read();
}
function mark() {
  const { berries, percent } = here, x = X(percent), y = Y(berries), ground = TRACK.top + TRACK.ground;
  for (const line of plot.querySelectorAll("[data-level]")) {
    line.classList.toggle("held", Number(line.dataset.level) === held);
    line.classList.toggle("hot", Number(line.dataset.level) === hot);
  }
  $("#dots").innerHTML = (stops[held] ?? []).map(({ percent, berries }) =>
    (held === 50 ? `<path class="error" d="M${X(percent - SURFACE.error[berries])} ${Y(berries)}H${X(percent + SURFACE.error[berries])}"/>` : "") + `<circle class="dot" cx="${X(percent)}" cy="${Y(berries)}" r="4.5"/>`).join("");
  $("#hive").innerHTML = Array.from({ length: 12 }, (_, i) => i + 1).map(n =>
    (n <= berries ? `<image class="picture" href="berry.png" x="${holeX(n) - 27}" y="${Y(n) - 27}" width="54" height="54"/>` : "") +
    text(holeX(n), Y(n), n, `class="hole${n === berries ? " last" : n < berries ? " in" : ""}"`)).join("");
  $("#point").innerHTML = `<path class="guide" d="M${berries ? holeX(berries) + 30 : LEFT} ${y}H${x}V${ground - RIDER.high * 0.8}"/><circle class="here" cx="${x}" cy="${y}" r="10"/>` +
    snailAt(x, ground);
}
const nth = n => `${n === 8 || n === 11 ? "An" : "A"} ${n}${["th", "st", "nd", "rd"][n] ?? "th"}`;
const seconds = track => { const n = Math.round(Math.abs(track) * RIDE / 100); return `${n} ${n === 1 ? "second" : "seconds"}`; };
function read() {
  const { berries, percent } = here, next = stops[held]?.find(stop => stop.berries === berries + 1), more = next?.percent - percent, even = SURFACE.even[berries], off = even - percent;
  const note = held === null ? even <= 0 ? "That is too few berries to be even with any snail lead." :
      Math.abs(off) < 0.5 ? "That is an even game." : `With ${berries} in, an even game has the snail at ${even.toFixed(0)}%, ${seconds(off)} of riding ${off > 0 ? "further on" : "further back"}.` :
    berries === 11 ? "The next berry wins the game." :
    !next ? `After ${nth(berries + 1).toLowerCase()} berry, Blue is above ${held}% wherever the snail is.` :
    more < 0.5 ? `${nth(berries + 1)} berry makes up for almost none of the track.` :
    `${nth(berries + 1)} berry makes up for ${more.toFixed(0)}% more of the track, or ${seconds(more)}.`;
  $("#reading").innerHTML = `<h2>${held === 50 ? "Even game" : `Blue wins ${held ?? Math.round(groundAt(percent, berries))}%`}</h2><div class="trade"><div>${berries}<small>${berries === 1 ? "berry" : "berries"} in</small></div><div>${percent.toFixed(0)}%<small>of the way for the snail</small></div></div>` +
    `<p>The snail has ${seconds(100 - percent)} of riding left. ${note}</p>`;
}

// Where the pointer is in the drawing.
function pointerAt(event) {
  const box = plot.getBoundingClientRect();
  return [(event.clientX - box.left) * FULL / box.width, (event.clientY - box.top) * HIGH / box.height];
}
// Where a spot on the map is in the drawing, and whether it can be seen.
const onScreen = (x, y) => raised ? onGround(x, y) : [x, y, 1, true];
// Move the point as near to the pointer as it may go. Over the hive only the berries change, over the track only the snail.
function pick(event) {
  const [a, b] = pointerAt(event), spot = raised ? groundUnder(a, b) : [a, b];
  if (!spot) return false;
  const [x, y] = spot, hive = x < LEFT - 4, track = !hive && y > TRACK.top;
  let best = here;
  if (held === null) best = {
    percent: hive ? here.percent : clamp((x - LEFT) / WIDE * 100, 0, 99), // At 100% the game is over.
    berries: track ? here.berries : clamp(Math.round((BOTTOM - y) / ROW), 0, 11),
  };
  else {
    const away = stop => {
      if (hive || track) return Math.hypot(hive ? 0 : X(stop.percent) - x, track ? 0 : Y(stop.berries) - y);
      const [c, d] = onScreen(X(stop.percent), Y(stop.berries));
      return Math.hypot(c - a, d - b);
    };
    best = stops[held].reduce((best, stop) => away(stop) < away(best) ? stop : best);
  }
  if (best.percent === here.percent && best.berries === here.berries) return false;
  here = best;
  return true;
}
// The contour under the pointer, if any.
function lineUnder(event) {
  const [x, y] = pointerAt(event), close = 9 * FULL / plot.getBoundingClientRect().width;
  let found = null, nearest = close;
  for (const level of LEVELS) {
    const line = lineOf(level).map(([percent, berries]) => [X(percent), Y(berries)]), shown = line.map(([a, b]) => raised ? project(a, b, heightAt(a, b)) : [a, b]);
    for (let i = 1; i < line.length; i++) {
      const [a, b] = shown[i - 1], [c, d] = [shown[i][0] - a, shown[i][1] - b], t = clamp(((x - a) * c + (y - b) * d) / (c * c + d * d || 1), 0, 1), away = Math.hypot(a + c * t - x, b + d * t - y);
      if (away < nearest && onScreen(line[i - 1][0] + (line[i][0] - line[i - 1][0]) * t, line[i - 1][1] + (line[i][1] - line[i - 1][1]) * t)[3]) [found, nearest] = [level, away];
    }
  }
  return found;
}
function hover(event) {
  const line = event.pointerType === "touch" ? null : lineUnder(event), changed = line !== hot;
  hot = line;
  stage.classList.toggle("line", hot !== null);
  if (pick(event) || changed) refresh();
}
// Lines are part of the ground in 3D, so that has to be drawn again too.
function refresh() { if (raised) ground.draw(); place(); }
// A click on a line holds the point to it, or lets go. Anywhere else, it only moves the point.
function press(event) {
  const line = lineUnder(event), moved = pick(event);
  // A finger has no way to point before it taps, so its first tap along the held line moves the point.
  if (line !== null && !(moved && line === held && event.pointerType === "touch")) hold(line === held ? null : line, event);
  refresh();
}
function hold(level, event) {
  held = level;
  if (held === null) return;
  const from = here;
  here = stops[held].reduce((best, stop) => Math.hypot(X(stop.percent) - X(from.percent), Y(stop.berries) - Y(from.berries)) < Math.hypot(X(best.percent) - X(from.percent), Y(best.berries) - Y(from.berries)) ? stop : best);
  if (event) pick(event);
}
const stage = $("#stage");
let down = null; // Where a press on the flat map began.
plot.addEventListener("pointermove", event => {
  if (raised) return;
  if (down && Math.hypot(event.clientX - down[0], event.clientY - down[1]) > 5) down = null;
  hover(event);
});
plot.addEventListener("pointerdown", event => { if (!raised && !event.button) down = [event.clientX, event.clientY]; });
plot.addEventListener("pointercancel", () => { down = null; });
plot.addEventListener("pointerup", event => { if (!raised && down) press(event); down = null; });
stage.addEventListener("pointerleave", () => {
  if (hot === null) return;
  hot = null;
  stage.classList.remove("line");
  refresh();
});
plot.addEventListener("keydown", event => {
  const step = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, 1], ArrowDown: [0, -1] }[event.key];
  if (event.shiftKey || !(step || event.key === "Enter" || event.key === " ")) return;
  event.preventDefault();
  if (!step) {
    const wins = groundAt(here.percent, here.berries);
    hold(held !== null ? null : LEVELS.reduce((best, level) => Math.abs(level - wins) < Math.abs(best - wins) ? level : best));
  } else if (held === null) here = { percent: clamp(here.percent + step[0], 0, 99), berries: clamp(here.berries + step[1], 0, 11) };
  else {
    const list = stops[held], at = list.findIndex(({ berries }) => berries === here.berries);
    here = list[clamp(at + step[0] + step[1], 0, list.length - 1)];
  }
  refresh();
});
phone.addEventListener("change", () => raised ? overlay() : draw());
