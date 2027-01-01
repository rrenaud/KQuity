// Win rates as surfaces: height and color are both how often you win, and the thick line is an even game.
// They are drawn back to front on a plain canvas, and they all turn together.
const camera = { yaw: 0.5, pitch: 0.62 };
const sheets = [];

// A curve through the heights that never overshoots them, so it draws no hills between points.
function curve(heights, parts) {
  const rises = heights.slice(1).map((height, i) => height - heights[i]);
  const slopes = heights.map((_, i) => i === 0 ? rises[0] : i === heights.length - 1 ? rises[i - 1] : rises[i - 1] * rises[i] <= 0 ? 0 : 2 / (1 / rises[i - 1] + 1 / rises[i]));
  return Array.from({ length: rises.length * parts + 1 }, (_, n) => {
    const i = Math.min(rises.length - 1, Math.floor(n / parts)), t = n / parts - i;
    return heights[i] * (1 + 2 * t) * (1 - t) ** 2 + slopes[i] * t * (1 - t) ** 2 + heights[i + 1] * t * t * (3 - 2 * t) + slopes[i + 1] * t * t * (t - 1);
  });
}
const flip = rows => rows[0].map((_, i) => rows.map(row => row[i]));
const mesh = (rows, parts) => flip(flip(rows.map(row => curve(row, parts))).map(column => curve(column, parts)));

// How strong each amount of speed and warriors is against any other, to lean on where few games were played.
// The difference between two strengths sets the odds between them (Bradley-Terry).
function strengths() {
  const spot = i => 5 * warriors[i] + speed[i], seen = Array.from({ length: 25 }, () => Array(25).fill(0)), won = Array(25).fill(0);
  for (const row of pairs) for (const pair of row) if (pair) { seen[spot(pair.you)][spot(pair.them)] += pair.moments; won[spot(pair.you)] += pair.wins; }
  const fit = Array(25).fill(0);
  for (let round = 0; round < 200; round++) for (let a = 0; a < 25; a++) {
    let expected = 0, weight = 1;
    for (let b = 0; b < 25; b++) { const p = 1 / (1 + Math.exp(fit[b] - fit[a])); expected += seen[a][b] * p; weight += seen[a][b] * p * (1 - p); }
    fit[a] += Math.max(-1, Math.min(1, (won[a] - expected - fit[a]) / weight));
  }
  return (you, them) => 100 / (1 + Math.exp(fit[spot(them)] - fit[spot(you)]));
}
const LEAN = 50; // Games at which a win rate is half its own and half what the strengths say.
const settled = (rate, games, guess) => games ? (rate * games + guess * LEAN) / (games + LEAN) : guess;

function leadGrid(guess) {
  return [0, 1, 2, 3, 4].map(w => [-4, -3, -2, -1, 0, 1, 2, 3, 4].map(s => {
    const square = squares[key(s, w)], all = square.matchups.length ? square.matchups : lineups.flatMap((_, you) => lineups.map((_, them) => ({ you, them, moments: 1 }))).filter(({ you, them }) => speed[you] - speed[them] === s && warriors[you] - warriors[them] === w);
    const expected = total(all.map(({ you, them, moments }) => moments * guess(you, them))) / total(all.map(({ moments }) => moments));
    return { rate: settled(100 * square.wins / square.moments, square.games, expected), raw: square.rate, games: square.games, id: key(s, w) };
  }));
}
function againstGrid(them, guess) {
  return [0, 1, 2, 3, 4].map(w => [0, 1, 2, 3, 4].map(s => {
    const own = lineups.map((_, i) => i).filter(i => speed[i] === s && warriors[i] === w), found = own.map(you => pairs[you][them]).filter(Boolean);
    const games = total(found.map(pair => pair.games)), moments = total(found.map(pair => pair.moments)), wins = total(found.map(pair => pair.wins));
    return { rate: settled(100 * wins / moments, games, guess(own[0], them)), raw: games >= MIN_GAMES ? 100 * wins / moments : null, games, found, id: `${them}:${s}:${w}` };
  }));
}

const rgbOf = name => { const hex = getComputedStyle(document.documentElement).getPropertyValue(name).trim().slice(1), full = hex.length === 3 ? [...hex].map(c => c + c).join("") : hex; return [0, 2, 4].map(i => parseInt(full.slice(i, i + 2), 16)); };
const mix = (from, to, share) => from.map((value, i) => value + (to[i] - value) * share);

class Sheet {
  // The points run from low to high speed in each row, and from few to many warriors by row.
  constructor(stage, { big, left, unit, parts, step }) {
    Object.assign(this, { stage, big, left, unit, parts, step });
    stage.innerHTML = '<canvas></canvas><svg aria-hidden="true"></svg>';
    [this.canvas, this.svg] = stage.children;
    sheets.push(this);
  }
  set(points) {
    this.points = points;
    this.across = points[0].length - 1;
    this.deep = points.length - 1;
    this.heights = mesh(points.map(row => row.map(({ rate }) => rate)), this.parts);
    // Faded where there are few games, smoothly from point to point.
    const known = points.map(row => row.map(({ games }) => Math.min(1, games / MIN_GAMES)));
    this.known = mesh(known, this.parts);
  }
  height(x, y) {
    const a = Math.min(this.across, Math.max(0, x)) * this.parts, b = Math.min(this.deep, Math.max(0, y)) * this.parts, i = Math.min(this.across * this.parts - 1, Math.floor(a)), j = Math.min(this.deep * this.parts - 1, Math.floor(b)), u = a - i, v = b - j, h = this.heights;
    return (h[j][i] * (1 - u) + h[j][i + 1] * u) * (1 - v) + (h[j + 1][i] * (1 - u) + h[j + 1][i + 1] * u) * v;
  }
  place(x, y, percent) {
    const { yaw, pitch } = camera, a = x - this.across / 2, b = y - this.deep / 2;
    return [this.middle[0] + this.scale * (a * Math.cos(yaw) - b * Math.sin(yaw)),
      this.middle[1] - this.scale * ((a * Math.sin(yaw) + b * Math.cos(yaw)) * Math.sin(pitch) + (percent - 50) * this.unit * Math.cos(pitch))];
  }
  // Whether the ground between here and the viewer is low enough to see a point.
  visible(x, y) {
    const { yaw, pitch } = camera, from = this.height(x, y) + 1.5;
    for (let t = 0.15; t < 9; t += 0.15) {
      const a = x - t * Math.sin(yaw) * Math.cos(pitch), b = y - t * Math.cos(yaw) * Math.cos(pitch);
      if (a < 0 || b < 0 || a > this.across || b > this.deep) return true;
      if (this.height(a, b) > from + t * Math.sin(pitch) / this.unit) return false;
    }
    return true;
  }
  draw() {
    const width = this.stage.clientWidth, height = this.stage.clientHeight, dense = devicePixelRatio || 1;
    if (!width) return;
    if (this.canvas.width !== Math.round(width * dense) || this.canvas.height !== Math.round(height * dense)) [this.canvas.width, this.canvas.height] = [Math.round(width * dense), Math.round(height * dense)];
    const pen = this.canvas.getContext("2d"), { parts, heights, across, deep } = this, { yaw } = camera;
    pen.setTransform(dense, 0, 0, dense, 0, 0);
    pen.clearRect(0, 0, width, height);
    // As big as fits at this angle, with room around it for the labels.
    const floor = this.big ? 22 : 12, small = width < 480, corner = (x, y, percent) => this.place(x, y, percent);
    [this.scale, this.middle] = [1, [0, 0]];
    const edges = [0, across].flatMap(x => [0, deep].flatMap(y => [corner(x, y, floor), corner(x, y, heights[y * parts][x * parts])])).concat(heights.flatMap((row, j) => j % parts ? [] : row.map((percent, i) => corner(i / parts, j / parts, percent))));
    const [left, top] = [0, 1].map(axis => Math.min(...edges.map(at => at[axis]))), [end, bottom] = [0, 1].map(axis => Math.max(...edges.map(at => at[axis])));
    const [sides, over, under] = this.big ? small ? [44, 40, 34] : [135, 40, 60] : small ? [30, 6, 26] : [50, 8, 36];
    this.scale = Math.min((width - 2 * sides) / (end - left), (height - over - under) / (bottom - top));
    this.middle = [width / 2 - this.scale * (left + end) / 2, (height + over - under) / 2 - this.scale * (top + bottom) / 2];
    const [above, below, mid, ink, surface, slab] = ["--above", "--below", "--mid", "--ink", "--surface", "--slab"].map(rgbOf);
    const right = Math.sin(yaw) > 0, far = Math.cos(yaw) > 0, order = (count, down) => Array.from({ length: count }, (_, i) => down ? count - 1 - i : i);
    const spots = heights.map((row, j) => row.map((percent, i) => this.place(i / parts, j / parts, percent)));
    pen.lineJoin = pen.lineCap = "round";
    const evens = []; // Pieces of the even line, drawn last so that the ground after them does not cut into it.
    for (const j of order(deep * parts, far)) for (const i of order(across * parts, right)) {
      const corners = [heights[j][i], heights[j][i + 1], heights[j + 1][i + 1], heights[j + 1][i]], at = [spots[j][i], spots[j][i + 1], spots[j + 1][i + 1], spots[j + 1][i]];
      const percent = (corners[0] + corners[1] + corners[2] + corners[3]) / 4, strong = Math.min(1, Math.abs(percent - 50) / FULL_COLOR);
      // Light comes from the upper left of the drawing.
      const dx = (corners[1] - corners[0]) * this.unit * parts, dy = (corners[3] - corners[0]) * this.unit * parts, light = 1 - 0.13 * Math.max(-1, Math.min(1, dx * Math.cos(yaw) - dy * Math.sin(yaw)));
      const known = (this.known[j][i] + this.known[j + 1][i + 1]) / 2;
      const paint = mix(surface, mix(mid, percent < 50 ? below : above, strong).map(value => Math.min(255, value * light)), 0.35 + 0.65 * known);
      pen.fillStyle = pen.strokeStyle = `rgb(${paint.map(Math.round)})`;
      pen.lineWidth = 0.8;
      pen.beginPath();
      at.forEach(([x, y], n) => n ? pen.lineTo(x, y) : pen.moveTo(x, y));
      pen.closePath();
      pen.fill();
      pen.stroke();
      // Lines of equal win rate, and a faint one for each step in speed and warriors.
      pen.strokeStyle = `rgba(${ink}, 0.1)`;
      for (const [a, b, whole] of [[0, 1, j % parts === 0], [0, 3, i % parts === 0]]) if (whole) { pen.beginPath(); pen.moveTo(...at[a]); pen.lineTo(...at[b]); pen.stroke(); }
      const low = Math.min(...corners), high = Math.max(...corners);
      for (let level = Math.ceil(low / this.step) * this.step; level < high; level += this.step) {
        const cuts = [0, 1, 2, 3].flatMap(n => { const a = corners[n], b = corners[(n + 1) % 4], t = (level - a) / (b - a); return a < level !== b < level ? [mix(at[n], at[(n + 1) % 4], t)] : []; });
        if (cuts.length < 2) continue;
        if (level === 50) { if (this.visible((i + 0.5) / parts, (j + 0.5) / parts)) evens.push(cuts); continue; }
        pen.lineWidth = 1;
        pen.strokeStyle = `rgba(${ink}, 0.4)`;
        pen.beginPath(); pen.moveTo(...cuts[0]); pen.lineTo(...cuts[1]); pen.stroke();
      }
    }
    pen.lineWidth = this.big ? 4 : 3;
    pen.strokeStyle = `rgb(${ink})`;
    for (const [from, to] of evens) { pen.beginPath(); pen.moveTo(...from); pen.lineTo(...to); pen.stroke(); }
    // The sides nearest the viewer, down to the floor.
    const wall = (points, shade) => {
      pen.fillStyle = `rgb(${mix(slab, [0, 0, 0], shade).map(Math.round)})`;
      pen.beginPath();
      points.forEach(([x, y, percent], n) => n ? pen.lineTo(...this.place(x, y, percent)) : pen.moveTo(...this.place(x, y, percent)));
      pen.closePath(); pen.fill();
    };
    const sideX = right ? 0 : across, sideY = far ? 0 : deep;
    wall([...heights.map((row, j) => [sideX, j / parts, row[sideX * parts]]), [sideX, deep, floor], [sideX, 0, floor]], 0.08);
    wall([...heights[sideY * parts].map((percent, i) => [i / parts, sideY, percent]), [across, sideY, floor], [0, sideY, floor]], 0);
    this.label(sideX, sideY, floor);
  }
  label(sideX, sideY, floor) {
    const small = this.stage.clientWidth < 480, gap = (this.big ? small ? 13 : 30 : small ? 9 : 13) / this.scale, offX = sideX ? gap : -gap, offY = sideY ? gap : -gap, { big } = this;
    const text = ([x, y], content, kind = "") => `<text x="${x.toFixed(1)}" y="${y.toFixed(1)}" class="${kind}">${content}</text>`;
    // Names go further out where they sit beside the numbers rather than under them.
    const farY = (least, more) => sideY + offY * (least + more * Math.abs(Math.sin(camera.yaw))), farX = (least, more) => sideX + offX * (least + more * Math.abs(Math.cos(camera.yaw)));
    let out = "";
    for (let i = 0; i <= this.across; i += big || !small ? 1 : 2) {
      const [x, y] = this.place(i, sideY + offY, floor), n = i + this.left;
      out += text([x - (small ? 0 : 7), y], big ? signed(n) : n) + (small ? "" : placed(GLYPHS[1], x + 2, y - 10, 12, 19));
    }
    for (let j = 0; j <= this.deep; j++) {
      const [x, y] = this.place(sideX + offX, j, floor);
      out += text([x - (small ? 0 : 16), y], big ? signed(j) : j) + (small ? "" : placed(GLYPHS[2], x - 8, y - 9, 28, 17));
    }
    if (big) {
      if (small) out += this.ends(farX(2.2, 1.4), farY(2.2, 1), floor);
      else out += text(this.place(this.across / 2, farY(2, 1.9), floor), "Your speed lead", "title") + text(this.place(farX(2, 1.9), this.deep / 2, floor), "Your warrior lead", "title");
      // A few leads spelled out: what you have more of in blue, and what they have more of in orange.
      for (const [s, w] of small ? [[2, 2], [-2, 2], [-3, 0], [3, 0]] : [[0, 0], [2, 0], [4, 0], [-2, 0], [-4, 0], [0, 2], [-2, 2], [2, 2], [-3, 1], [-1, 3], [1, 3], [3, 3], [-3, 3]]) out += this.sign(s, w);
    } else {
      out += this.ends(farX(2.3, 1.6), farY(2.3, 1), floor);
      // Where they are themselves is an even game.
      const { even: [s, w] } = this, [x, y] = this.place(s, w, this.height(s, w));
      if (this.visible(s, w)) out += `<circle cx="${x}" cy="${y}" r="5" class="even"/>`;
    }
    const spot = this.points.flatMap((row, j) => row.map((point, i) => ({ ...point, i, j }))).find(({ id }) => id === active);
    if (spot) {
      const [x, y] = this.place(spot.i, spot.j, spot.rate);
      out += `<circle cx="${x}" cy="${y}" r="7" class="ring"/>` + text([x, y - 19], spot.raw === null ? "–" : spot.raw.toFixed(0), "win");
    }
    this.svg.innerHTML = out;
  }
  // Which side counts speed and which counts warriors, where there is no room for words.
  ends(sideX, sideY, floor) {
    const [x1, y1] = this.place(this.across / 2, sideY, floor), [x2, y2] = this.place(sideX, this.deep / 2, floor);
    return placed(GLYPHS[1], x1 - 6, y1 - 9, 12, 19) + placed(GLYPHS[2], x2 - 15, y2 - 9, 29, 18);
  }
  sign(s, w) {
    const i = s - this.left, { rate, raw, id } = this.points[w][i];
    if (!this.visible(i, w) || id === active) return "";
    const [x, y] = this.place(i, w, rate), chips = [[s, 1, 11], [w, 2, 24]].filter(([n]) => n).map(([n, type, size]) => ({ n: Math.abs(n), type, size, side: n > 0 ? "you" : "them", wide: Math.abs(n) * size + 6 }));
    const merged = chips.length === 2 && chips[0].side === chips[1].side, full = total(chips.map(({ wide }) => wide)) + 26, top = y - 34;
    let at = x - full / 2, out = `<path class="stem" d="M${x} ${y}V${top + 9}"/><circle cx="${x}" cy="${y}" r="2.5" class="dot"/><g class="sign"><rect class="plate" x="${at - 2}" y="${top - 11}" width="${full + 4}" height="22" rx="5"/>`;
    for (const { n, type, size, side, wide } of chips) {
      out += `<rect class="${side}" x="${at}" y="${top - 9}" width="${wide + (merged && type === 1 ? 4 : 0)}" height="18" rx="3"/>`;
      for (let k = 0; k < n; k++) out += placed(glyph(type), at + 3 + k * size, top - 8, size, 16);
      at += wide;
    }
    return out + `<text x="${at + 13}" y="${top}" class="win">${raw === null ? "–" : raw.toFixed(0)}</text></g>`;
  }
  // The point nearest the mouse, if any is close.
  nearest(x, y) {
    let best = null, least = this.big ? 34 : 20;
    this.points.forEach((row, j) => row.forEach((point, i) => {
      const [u, v] = this.place(i, j, point.rate), away = Math.hypot(u - x, v - y);
      if (away < least && point.games && this.visible(i, j)) [best, least] = [point, away];
    }));
    return best;
  }
}

let turning = null, lead = null, against = [];
function buildSurfaces() {
  lead = new Sheet($("#lead"), { big: true, left: -4, unit: 0.05, parts: 7, step: 5 });
  for (const area of [$("#lead"), $("#against")]) {
    const sheetAt = event => sheets.find(({ stage }) => stage.contains(event.target));
    const read = event => {
      const sheet = sheetAt(event);
      if (!sheet) return null;
      const box = sheet.stage.getBoundingClientRect();
      return sheet.nearest(event.clientX - box.left, event.clientY - box.top)?.id ?? null;
    };
    area.addEventListener("pointerdown", event => { if (sheetAt(event)) turning = { x: event.clientX, y: event.clientY, yaw: camera.yaw, pitch: camera.pitch, moved: false }; });
    area.addEventListener("pointermove", event => { if (!turning && event.pointerType === "mouse") pick(read(event)); });
    area.addEventListener("pointerleave", event => { if (!turning && event.pointerType === "mouse") pick(null); });
    area.addEventListener("click", event => {
      if (turning?.moved || !sheetAt(event)) return;
      const id = read(event);
      held = id !== null && !(held && id === active);
      active = id;
      mark();
    });
  }
  addEventListener("pointermove", event => {
    if (!turning) return;
    const dx = event.clientX - turning.x, dy = event.clientY - turning.y;
    if (!turning.moved && Math.hypot(dx, dy) < 5) return;
    turning.moved = true;
    camera.yaw = turning.yaw - dx * 0.008;
    if (event.pointerType === "mouse") camera.pitch = Math.min(1.35, Math.max(0.3, turning.pitch + dy * 0.006));
    requestDraw();
  });
  // The click that ends a turn comes first.
  for (const name of ["pointerup", "pointercancel"]) addEventListener(name, () => setTimeout(() => { turning = null; }));
  addEventListener("resize", requestDraw);
  matchMedia("(prefers-color-scheme: dark)").addEventListener("change", requestDraw);
}
let waiting = false;
function requestDraw() {
  if (waiting) return;
  waiting = true;
  requestAnimationFrame(() => { waiting = false; if (state.show === "surface") for (const sheet of sheets) sheet.draw(); });
}
function drawSurfaces() {
  const on = state.show === "surface";
  $("#lead").hidden = $("#against").hidden = !on;
  $("#board").hidden = on;
  if (!on) return;
  if (!lead) buildSurfaces();
  const guess = strengths();
  lead.set(leadGrid(guess));
  sheets.length = 1;
  $("#against").innerHTML = `<h2>Against each typical lineup</h2><p>What you have, from nothing at the front to four speed warriors at the back. Past the thick line, you win more often than not. The dot is the same lineup as theirs.</p><div class="grid">${typical.map(them => `<figure><figcaption>Against ${lineupHtml(them, null, "them")}</figcaption><div class="stage" data-them="${them}"></div></figure>`).join("")}</div>`;
  for (const stage of document.querySelectorAll("#against .stage")) {
    const them = Number(stage.dataset.them), sheet = new Sheet(stage, { left: 0, unit: 0.038, parts: 6, step: 10 });
    sheet.even = [speed[them], warriors[them]];
    sheet.set(againstGrid(them, guess));
  }
  requestDraw();
}
function againstDetail() {
  const [them, s, w] = active.split(":").map(Number), { found, raw } = againstGrid(them, () => 50)[w][s];
  const error = views[`${state.cohort} ${state.map}`].againstError[them][5 * w + s], ordered = [...found].sort((a, b) => b.moments - a.moments);
  const wins = winCells(ordered.map(pair => ({ rate: rateOf(pair), error: pair.error })), raw);
  const rows = ordered.map((pair, n) => `<tr><td>${lineupHtml(pair.you, them, "you")}</td><td>${pair.games.toLocaleString()}</td>${wins[n]}</tr>`).join("");
  return `${bigHtml(raw, error)}<p>You have ${s} speed and ${plural(w, "warrior")}, against ${nameOf(them)}.</p>` +
    `<table><thead><tr><th>You</th><th>Games</th><th class="ranged">Wins</th></tr></thead><tbody>${rows}</tbody></table>${raw === null ? "" : rangeNote(raw)}`;
}
