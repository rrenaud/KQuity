const { cohorts, formations, lineups, sprites, upgrades, deaths } = FORMATION_DATA;
const COHORT_NAMES = { qf: "Quality-filtered", tournament: "Tournament", late_tournament: "Late tournament" };
const TYPES = ["drone", "speed drone", "warrior", "speed warrior"];
// Each change is "from-to" in TYPES order. A death turns the worker back into a plain drone.
const CHANGES = ["1-3", "0-2", "0-1", "1-0", "2-0", "3-0"];
const TYPE_COLORS = ["", "var(--c1)", "var(--c3)", "var(--c2)"];
const MIN_SAMPLES = 100; // Fewer formation stretches, upgrades or deaths than this is too noisy to show.
// The red burst the game flashes where a piece dies, traced pixel for pixel from gameplay video.
const BURST_ROWS = [
  "......#......", "..#..###..#..", ".###.###.###.", "..#########..", "...#######...", ".###########.",
  "#############",
  ".###########.", "...#######...", "..#########..", ".###.###.###.", "..#..###..#..", "......#......",
];
// The left wing from the game's unclaimed warrior gate, traced pixel for pixel. Its thin tip
// is trimmed, and the holes (-) and lines (=) in the feathers are lightened to show when small.
const WING_ROWS = [
  "", "........oooooooooo", "........+#########oooo",
  "........===#-#-#######ooo", "........++++#############o", "........o======#-#-#-#####o",
  "........o+++++#############o", ".........oooo====#-#-#-####o", "............o+++###########o",
  ".............ooo===#-#-#-###o", "...............o+++#########oo", "................o=====#-#-##o",
  "................o++++#######o", ".................o====#-#-##o", ".................o+++#######o",
  "..................o==#-#-###oo", "..................o++######o", "...................ooo=###o",
  "....................oo##oo", "....................oooo",
];
const pixels = (rows, ink = "#") => `<path d="${rows.flatMap((row, y) =>
  [...row.matchAll(new RegExp(`[${ink}]+`, "g"))].map(run => `M${run.index} ${y}h${run[0].length}v1h-${run[0].length}z`)).join("")}"/>`;
const BURST = `<svg class="burst" viewBox="0 0 13 13" role="img" aria-label="Death">${pixels(BURST_ROWS)}</svg>`;
// What each worker has, in TYPES order: nothing, speed, wings, or both. The middle is a bolt,
// or a ring like the gate's orb.
const WING = ["o", "=", "+", "-", "#"].map(ink => pixels(WING_ROWS, ink).replace("<path", `<path class="ink${"o=+-#".indexOf(ink)}"`)).join("");
const WINGS_SHAPE = `<g class="wings">${WING}<g transform="matrix(-1 0 0 1 72 0)">${WING}</g></g>`;
const BOLT_SHAPE = '<polygon class="bolt" transform="translate(36 10) scale(1.45) translate(-13 -12)" points="14,2 9,13 12,13 8,22 18,9 13,9 16,2"/>';
const RING_SHAPE = '<circle class="none" cx="36" cy="10" r="5.5"/>';
const SHAPES = [RING_SHAPE, BOLT_SHAPE, WINGS_SHAPE + RING_SHAPE, WINGS_SHAPE + BOLT_SHAPE];
function glyph(type, narrow = type < 2) {
  const [x, width] = narrow ? [25, 22] : [7, 58];
  return `<svg class="glyph" viewBox="${x} -8 ${width} 36"><rect class="back" x="${x}" y="-8" width="${width}" height="36" rx="5"/>${SHAPES[type]}</svg>`;
}
const GLYPHS = SHAPES.map((_, type) => glyph(type));
const placed = (svg, x, y, width, height = width) => svg.replace("<svg", `<svg x="${x}" y="${y}" width="${width}" height="${height}"`);

const selected = { cohort: "qf", map: "overall" };
let preview = null; // Filters under the mouse while a formation is held.
let active = null; // Formation under the mouse or focus.
let leaving = 0; // Timer that clears it after the mouse leaves.
let unit = null; // Type of worker picked out in that formation.
let held = null; // { index, cohort, map }: the formation and filters to compare against.
let target = null; // Formation clicked while another is held.
let point = null; // { type, warriors }: the point under the mouse in the chart.
const view = () => preview ?? selected;
const blocks = document.querySelector("#blocks");
const detail = document.querySelector("#detail");
const chart = document.querySelector("#changes");
const cells = [];
let chartScale = null; // { X, Y } of the current chart, for marking it without redrawing.

const warriorCount = ([, , w, sw]) => w + sw;
const signed = value => {
  const text = Math.abs(value).toFixed(1);
  return (text === "0.0" ? "" : value > 0 ? "+" : "−") + text;
};
const plural = (count, noun) => `${count} ${noun}${count === 1 ? "" : "s"}`;
const describe = formation => formation.map((n, i) => n && plural(n, TYPES[i])).filter(Boolean).join(", ");

// [win rate, observations, enough samples]. Consecutive events in one formation are not
// independent, so the sample check counts continuous stretches of the formation instead.
function rates({ cohort, map }) {
  const { naive, unique } = cohorts[cohort].samples;
  return naive[map].map(([rate, count], i) => [rate, count, unique[map][i][1] >= MIN_SAMPLES]);
}

function allLinks({ cohort, map }) {
  return [["upgrade", upgrades, MODEL_CHANGES], ["death", deaths, MODEL_DEATHS]].flatMap(([kind, pairs, model]) =>
    pairs.flatMap(([from, to], i) => {
      const estimate = model[cohort].naive[map][i];
      if (!estimate) return [];
      const [before, after, events] = estimate;
      return [{ kind, from, to, events, change: 100 * (after - before) }];
    }));
}

const transitions = filters => allLinks(filters).filter(({ events }) => events >= MIN_SAMPLES);

// Fewest upgrades and deaths from one formation to every other. Among equally short
// routes, take the one whose steps are most common.
function routesFrom(start, filters) {
  const links = transitions(filters);
  const routes = new Map([[start, { steps: [], rarity: 0, change: 0 }]]);
  for (let frontier = [start]; frontier.length;) {
    const next = new Map();
    for (const link of links) {
      if (!frontier.includes(link.from) || routes.has(link.to)) continue;
      const route = routes.get(link.from);
      const rarity = route.rarity + 1 / link.events;
      if (next.has(link.to) && next.get(link.to).rarity <= rarity) continue;
      next.set(link.to, { steps: [...route.steps, link], rarity, change: route.change + link.change });
    }
    for (const [index, route] of next) routes.set(index, route);
    frontier = [...next.keys()];
  }
  return routes;
}

function changedTypes(from, to) {
  const lost = formations[from].findIndex((n, i) => n > formations[to][i]);
  const gained = formations[to].findIndex((n, i) => n > formations[from][i]);
  return [lost, gained];
}

const changeType = ({ from, to }) => changedTypes(from, to).join("-");
// The worker made by an upgrade, or lost in a death, sets the color.
const changeColor = type => TYPE_COLORS[Math.max(...type.split("-"))];
const linkColor = link => changeColor(changeType(link));
// Warriors on the team besides the worker that changes. This puts each upgrade level with
// the death that undoes it.
const otherWarriors = link => warriorCount(formations[link.from]) - (changedTypes(link.from, link.to)[0] >= 2);
const changeName = type => {
  const [from, to] = type.split("-");
  return to === "0" ? `${TYPES[from]} dies` : `${TYPES[from]} to ${TYPES[to]}`;
};

function changeHtml(type) {
  const [from, to] = type.split("-");
  return `<span class="change" role="img" aria-label="${changeName(type)}" title="${changeName(type)}">` +
    (to === "0" ? BURST + GLYPHS[from] : `${GLYPHS[from]}→${GLYPHS[to]}`) + "</span>";
}

// The characters themselves. Workers other than the picked type are dimmed.
function teamHtml(lineup, picked = null) {
  return '<div class="team" aria-hidden="true">' + lineup.map(worker =>
    `<span class="worker${picked !== null && picked !== workerType(worker) ? " dim" : ""}"><img alt="" src="${sprites[worker[0]][worker[1] ? "warrior" : "drone"]}">${worker[2] ? GLYPHS[1] : ""}</span>`
  ).join("") + "</div>";
}

// One slot per worker, in the same order as the characters.
const workerType = ([, isWarrior, hasSpeed]) => 2 * isWarrior + hasSpeed;
const slotsHtml = lineup => '<div class="slots" aria-hidden="true">' + lineup.map(worker =>
  `<span class="slot" data-type="${workerType(worker)}">${glyph(workerType(worker), false)}</span>`).join("") + "</div>";

// Laid out like a periodic table: a group of columns per warrior count and a row per number
// of workers with speed. Within a row, speed shifts from drones to warriors going right.
function buildBlocks() {
  const rows = document.createElement("div");
  rows.className = "rows";
  rows.innerHTML = "<h3></h3>" + [4, 3, 2, 1, 0].map(count => `<span role="img" aria-label="${count} with speed" title="${count} with speed">${count}${GLYPHS[1]}</span>`).join("");
  blocks.append(rows);
  for (let warriors = 0; warriors <= 4; warriors++) {
    const block = document.createElement("div");
    block.className = "block";
    block.innerHTML = `<h3 aria-label="${plural(warriors, "warrior")}" title="${plural(warriors, "warrior")}">${warriors}${GLYPHS[2]}</h3>`;
    const grid = document.createElement("div");
    grid.className = "cells";
    grid.style.setProperty("--columns", Math.min(warriors, 4 - warriors) + 1);
    for (let speed = 4; speed >= 0; speed--) {
      const fewest = Math.max(0, speed - (4 - warriors));
      for (let sw = fewest; sw <= Math.min(warriors, speed); sw++) {
        const index = formations.findIndex(f => f[1] === speed - sw && f[2] === warriors - sw && f[3] === sw);
        const cell = document.createElement("div");
        cell.className = "cell";
        cell.tabIndex = 0;
        cell.setAttribute("role", "button");
        // Keep each speed warrior count in its own column while the group is wide enough.
        cell.style.gridArea = `${5 - speed} / ${(warriors <= 2 ? sw : sw - fewest + (speed === 4 ? 4 - warriors : 0)) + 1}`;
        // The cell keeps its size for the mouse while the tile inside it shrinks and grows.
        cell.innerHTML = `<div class="tile">${slotsHtml(lineups[index])}<div class="value"></div></div>`;
        const point = event => activate(index, typeAt(index, event));
        cell.addEventListener("pointerenter", point);
        cell.addEventListener("pointermove", point);
        cell.addEventListener("pointerleave", () => {
          // Wait a moment, so crossing between tiles does not flash the whole table back.
          clearTimeout(leaving);
          leaving = setTimeout(activate, 80, null);
        });
        cell.addEventListener("focus", () => activate(index));
        cell.addEventListener("blur", () => activate(null));
        cell.addEventListener("click", () => choose(index));
        cell.addEventListener("keydown", event => {
          if (event.key !== "Enter" && event.key !== " ") return;
          event.preventDefault();
          choose(index);
        });
        cells[index] = cell;
        grid.append(cell);
      }
    }
    block.append(grid);
    blocks.append(block);
  }
}

// The type of worker in the slot under the mouse, or null when it is over the win rate.
function typeAt(index, { clientX, clientY }) {
  // Measured from the cell, which unlike the tile never changes size.
  const box = cells[index].getBoundingClientRect();
  const height = cells[index].querySelector(".slots").offsetHeight;
  if (clientY > box.top + height) return null;
  return workerType(lineups[index][2 * (clientY > box.top + height / 2) + (clientX > (box.left + box.right) / 2)]);
}

// While one type of worker is picked, changes to the others fade back.
const faded = link => unit !== null && changedTypes(link.from, link.to)[0] !== unit;

// Red below zero, blue above, full strength at `limit`.
function tint(value, limit) {
  const strength = Math.min(1, Math.abs(value) / limit) * 70;
  return `color-mix(in oklab, var(${value >= 0 ? "--above" : "--below"}) ${strength}%, var(--mid))`;
}

const percent = ([rate, , enough]) => enough ? (100 * rate).toFixed(1) + "%" : "–";
const scale = (low, high) => `<div class="scale">${low} <i></i> ${high}</div>`;

// How usual a formation is, on a dial like a fire danger sign. Each band ends at its share of
// observations, and the needle moves on a log scale within it.
const RARITY = [[0.05, "Typical"], [0.02, "Common"], [0.005, "Uncommon"], [0.001, "Rare"], [0.0001, "Very rare"]];
const DIAL_START = 0.15;
const onDial = (turn, radius) => `${60 - radius * Math.cos(Math.PI * turn)} ${58 - radius * Math.sin(Math.PI * turn)}`;
// Each formation's share of observations and its band.
function rarities(filters) {
  const data = rates(filters);
  const total = data.reduce((sum, [, count]) => sum + count, 0);
  return data.map(([, count]) => {
    const share = count / total;
    const band = RARITY.findIndex(([end]) => share >= end);
    return { share, band: band < 0 ? RARITY.length - 1 : band };
  });
}

function dialHtml(index, filters) {
  const { share, band } = rarities(filters)[index];
  const high = band ? RARITY[band - 1][0] : DIAL_START, low = RARITY[band][0];
  const within = share ? Math.min(1, Math.max(0, Math.log(high / share) / Math.log(high / low))) : 1;
  const turn = (band + 0.06 + 0.88 * within) / RARITY.length;
  const odds = share ? `1 in ${Math.round(1 / share).toLocaleString()}` : "Never seen";
  const wedges = RARITY.map((_, i) => {
    const from = (i + 0.03) / RARITY.length, to = (i + 0.97) / RARITY.length;
    return `<path class="band${i}${i === band ? " on" : ""}" d="M${onDial(from, 54)}A54 54 0 0 1 ${onDial(to, 54)}L${onDial(to, 32)}A32 32 0 0 0 ${onDial(from, 32)}z"/>`;
  }).join("");
  return `<svg class="dial" viewBox="0 0 120 94" role="img" aria-label="${RARITY[band][1]}: ${odds}">${wedges}` +
    `<path class="needle" d="M${onDial(turn, 48)}L${onDial(turn + 0.5, 4)}L${onDial(turn - 0.5, 4)}z"/><circle class="needle" cx="60" cy="58" r="5"/>` +
    `<text x="60" y="77" class="name">${RARITY[band][1]}</text><text x="60" y="92">${odds}</text></svg>`;
}

function filterName({ cohort, map }, other) {
  const names = [];
  if (cohort !== other.cohort) names.push(COHORT_NAMES[cohort]);
  if (map !== other.map || !names.length) names.push(mapName(map));
  return names.join(", ");
}

function setCell(i, { className = "", link, background, text, label }) {
  const cell = cells[i];
  cell.style.setProperty("--link", link ? linkColor(link) : "none");
  cell.className = `cell ${className}${link && faded(link) ? " faded" : ""}`;
  cell.setAttribute("aria-pressed", held?.index === i || target === i);
  cell.setAttribute("aria-label", `${describe(formations[i])}: ${label}`);
  const value = cell.querySelector(".value");
  value.style.background = background;
  value.innerHTML = text;
}

// The formation being compared with the held one, if any.
const compared = () => active !== null && active !== held.index ? active : target;

function shownLinks() {
  const links = transitions(view());
  if (point) {
    return links.filter(link => changeType(link) === point.type && otherWarriors(link) === point.warriors);
  }
  if (held && compared() !== null) return routesFrom(held.index, view()).get(compared())?.steps ?? [];
  return links.filter(({ from }) => from === (held ? held.index : active));
}

function drawFormations() {
  const links = shownLinks();
  blocks.classList.toggle("active", point !== null || unit !== null || (held ? compared() : active) !== null);
  detail.classList.toggle("held", held !== null);
  if (held && !point) drawComparison();
  else drawWinRates(links);
  const bands = rarities(view());
  cells.forEach((cell, i) => {
    cell.classList.toggle("rare", bands[i].band === 3);
    cell.classList.toggle("very-rare", bands[i].band === 4);
    const picked = unit !== null && i === active;
    cell.classList.toggle("picked", picked);
    cell.querySelectorAll(".slot").forEach(slot => slot.classList.toggle("unit", picked && Number(slot.dataset.type) === unit));
  });
  markChart(links);
}

function drawWinRates(links) {
  const data = rates(view());
  data.forEach((row, i) => {
    const link = links.find(({ to }) => to === i);
    setCell(i, {
      className: point ? (link ? link.kind : links.some(({ from }) => from === i) ? "from" : "") : i === active ? "source" : link?.kind,
      link,
      background: row[2] ? tint(row[0] - 0.5, 0.25) : "none",
      text: link ? (link.kind === "death" ? BURST : "") + signed(link.change) : row[2] ? (100 * row[0]).toFixed(0) : "–",
      label: row[2] ? percent(row) + " wins" : "too few samples",
    });
  });
  if (point) {
    detail.innerHTML = "<div>Gray outlines are before, colored outlines are after.</div>";
    return;
  }
  if (active === null) {
    detail.innerHTML = "<div>Hover a formation for its upgrades and deaths. Point at one of its icons to pick out that worker. Click to hold it and compare.</div>" +
      scale("Loses more", "Wins more") +
      (data.every(([, , enough]) => enough) ? "" : `<div class="scale">– Seen fewer than ${MIN_SAMPLES} times</div>`);
    return;
  }
  detail.innerHTML = `<div class="who">${teamHtml(lineups[active], unit)}${dialHtml(active, view())}</div>` +
    `<div><strong>${data[active][2] ? percent(data[active]) + " wins" : "Too few samples"}</strong></div>`;
}

// Every cell shows its combined change from the held formation. The formation under the
// mouse, or the clicked one, also shows the route there.
function drawComparison() {
  const start = held.index;
  const now = view();
  const routes = routesFrom(start, now);
  const other = compared();
  const route = other === null ? null : routes.get(other);
  const data = rates(now);
  cells.forEach((_, i) => {
    const found = routes.get(i);
    const step = route ? route.steps.find(({ to }) => to === i) : found?.steps.length === 1 && found.steps[0];
    setCell(i, {
      className: [i === start ? "source" : step ? step.kind : "", i === other && "target"].filter(Boolean).join(" "),
      link: step || undefined,
      background: i === start || !found ? "none" : tint(found.change, 15),
      text: i === start ? percent(data[i]) : found ? (step && step.kind === "death" ? BURST : "") + signed(found.change) : "–",
      label: i === start ? "held, " + percent(data[i]) + " wins" : found ? signed(found.change) + " points from the held formation" : "too few samples",
    });
  });

  // One column for the filters in force when the formation was held, plus one for any new filters.
  const changed = now.cohort !== held.cohort || now.map !== held.map;
  const columns = (changed ? [held, now] : [now]).map(filters => {
    const wins = rates(filters);
    const from = wins[start], to = other === null ? null : wins[other];
    return {
      name: filterName(filters, filters === held ? now : held),
      from, to,
      observed: to && from[2] && to[2] ? 100 * (to[0] - from[0]) : null,
      combined: other === null ? null : routesFrom(start, filters).get(other)?.change ?? null,
    };
  });
  const difference = values => changed
    ? `<td>${values.every(value => value !== null) ? signed(values[1] - values[0]) : "–"}</td>` : "";
  const winRow = (index, key) => `<tr><th>${teamHtml(lineups[index])}</th>` +
    columns.map(column => `<td>${percent(column[key])}</td>`).join("") +
    difference(columns.map(column => column[key][2] ? 100 * column[key][0] : null)) + "</tr>";
  const changeRow = (label, key) => `<tr><th>${label}</th>` +
    columns.map(column => `<td>${column[key] === null ? "–" : signed(column[key])}</td>`).join("") +
    difference(columns.map(column => column[key])) + "</tr>";
  const table = `<table><thead><tr><th>Win %</th>${columns.map(({ name }) => `<th>${name}</th>`).join("")}${changed ? "<th>Difference</th>" : ""}</tr></thead><tbody>` +
    winRow(start, "from") +
    (other === null ? "" : winRow(other, "to") + changeRow("Observed gap", "observed") + changeRow("Combined estimate", "combined")) +
    "</tbody></table>";

  // Merge repeats of the same kind of step, such as three warrior deaths.
  const groups = new Map();
  for (const step of route?.steps ?? []) {
    const text = changeHtml(changeType(step));
    const group = groups.get(text) ?? { count: 0, change: 0 };
    groups.set(text, { count: group.count + 1, change: group.change + step.change });
  }
  const steps = other === null
    ? "Each number is the estimated change from here. Hover a formation for the steps, or a map or game set above to compare. Click to keep either."
    : route ? [...groups].map(([text, { count, change }]) => `<div class="step">${text}${count > 1 ? " ×" + count : ""} <strong>${signed(change)}</strong></div>`).join("")
      : "Too few recorded events to estimate this change.";
  detail.innerHTML = `<div>${table}</div><div class="who"><div>${steps}<button type="button" id="release">Release</button></div>${dialHtml(other ?? start, now)}</div>`;
}

function activate(index, type = null) {
  clearTimeout(leaving);
  if (held && (index !== held.index || target !== null)) type = null; // The route is shown instead.
  if (index !== null && index === active && type === unit) return;
  active = index;
  unit = type;
  drawFormations();
}

function choose(index) {
  point = unit = null;
  if (!held) held = { index, ...selected };
  else if (index === held.index) return release();
  else target = target === index ? null : index;
  drawFormations();
}

function release() {
  held = target = active = point = unit = null;
  if (preview) {
    preview = null;
    return update();
  }
  drawFormations();
}

// Average each change over the formations with the same number of other warriors, weighted by how often it happened.
function changeSeries() {
  const links = allLinks(view());
  return CHANGES.map(type => {
    const sums = Array.from({ length: 4 }, () => ({ change: 0, events: 0 }));
    for (const link of links) {
      if (changeType(link) !== type) continue;
      const sum = sums[otherWarriors(link)];
      sum.change += link.change * link.events;
      sum.events += link.events;
    }
    const points = sums.map(({ change, events }, x) => ({ x, events, y: change / events }))
      .filter(({ events }) => events >= MIN_SAMPLES);
    return { type, death: type.endsWith("-0"), color: changeColor(type), points };
  }).filter(({ points }) => points.length);
}

function drawChart() {
  const series = changeSeries();
  const width = Math.max(300, chart.clientWidth);
  const height = 395, left = 70, right = 6, top = 24, bottom = 44, size = 23;
  const values = [0, ...series.flatMap(({ points }) => points.map(({ y }) => y))];
  const max = Math.max(...values), min = Math.min(...values);
  const step = (width - left - right) / 4;
  const X = x => left + step * (x + 0.4);
  const Y = y => top + (height - top - bottom) * (max - y) / (max - min || 1);
  const out = [`<line class="axis" x1="${left}" x2="${width - right}" y1="${Y(0)}" y2="${Y(0)}"/>`,
    `<text x="${left - 6}" y="${Y(0) + 4}" text-anchor="end">0</text>`];
  for (let x = 0; x < 4; x++) {
    out.push(`<g role="img" aria-label="${plural(x, "other warrior")}"><title>${plural(x, "other warrior")}</title>` +
      `<text x="${X(x) - 3}" y="${height - 7}" text-anchor="end">${x}</text>${placed(GLYPHS[2], X(x), height - 22, 32, 19)}</g>`);
  }
  for (const { color, death, points } of series) {
    out.push(`<polyline fill="none" stroke-width="2.5"${death ? ' stroke-dasharray="6 5"' : ""} style="stroke:${color}" points="${points.map(({ x, y }) => X(x) + "," + Y(y)).join(" ")}"/>`);
  }
  // Values go above their dot, or wherever nearby dots and values leave room.
  const taken = series.flatMap(({ points }) => points.map(({ x, y }) => [X(x) - 6, Y(y) - 6, X(x) + 6, Y(y) + 6]));
  const overlap = (a, b) => Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0])) * Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1]));
  const dots = [], names = [];
  for (const { type, color, points } of series) {
    for (const { x, y, events } of points) {
      const spots = [[0, -10], [0, 20], [-24, 5], [24, 5], [-24, -5], [24, -5], [-24, 15], [24, 15], [0, 34], [0, -24]].map(([dx, dy]) => {
        const box = [X(x) + dx - 15, Y(y) + dy - 14, X(x) + dx + 15, Y(y) + dy + 4];
        return { dx, dy, box, cost: taken.reduce((sum, other) => sum + overlap(box, other), 0) };
      });
      const spot = spots.reduce((best, next) => next.cost < best.cost ? next : best);
      taken.push(spot.box);
      dots.push(`<g class="point" data-type="${type}" data-warriors="${x}" tabindex="0" role="button" aria-label="${changeName(type)}, ${plural(x, "other warrior")}: ${signed(y)} points, seen ${events.toLocaleString()} times">` +
        `<circle class="hit" r="17" cx="${X(x)}" cy="${Y(y)}"/><circle class="dot" r="6" cx="${X(x)}" cy="${Y(y)}" style="fill:${color}"/>` +
        `<text class="val" text-anchor="middle" x="${X(x) + spot.dx}" y="${Y(y) + spot.dy}">${signed(y)}</text></g>`);
    }
    names.push({ type, y: Y(points[0].y) - size / 2 });
  }
  // Icons in the left margin name each line, level with where it starts.
  names.sort((a, b) => a.y - b.y).forEach((label, i) => {
    if (i) label.y = Math.max(label.y, names[i - 1].y + size + 2);
    const [from, to] = label.type.split("-"), { y } = label;
    out.push(`<g role="img" aria-label="${changeName(label.type)}"><title>${changeName(label.type)}</title>` + (to === "0"
      ? placed(BURST, 5, Math.round(y) + 5, 13) + placed(GLYPHS[from], 30, y, 36, size)
      : `${placed(GLYPHS[from], 0, y, 16, size)}<text x="22" y="${y + 16}" text-anchor="middle">→</text>${placed(GLYPHS[to], 30, y, 36, size)}`) + "</g>");
  });
  chart.setAttribute("viewBox", `0 0 ${width} ${height}`);
  chart.style.height = height + "px";
  chart.innerHTML = `<g class="lines">${out.join("")}</g>${dots.join("")}<g id="marks"></g>`;
  chartScale = { X, Y };
}

// Mark the shown changes on the lines, with a ring beside the dot for each formation's own value.
function markChart(links) {
  chart.classList.toggle("active", links.length > 0);
  const keys = new Set(links.map(link => `${changeType(link)}|${otherWarriors(link)}`));
  for (const node of chart.querySelectorAll(".point")) {
    const shown = keys.has(`${node.dataset.type}|${node.dataset.warriors}`);
    node.classList.toggle("shown", shown);
    node.classList.toggle("faded", shown && unit !== null && Number(node.dataset.type[0]) !== unit);
  }
  document.querySelector("#marks").innerHTML = links.map(link =>
    `<circle class="ring${faded(link) ? " faded" : ""}" r="5" cx="${chartScale.X(otherWarriors(link)) + 14}" cy="${chartScale.Y(link.change)}" style="stroke:${linkColor(link)}"/>`).join("");
  // Never empty, so the chart below does not move.
  document.querySelector("#chart-note").textContent = !links.length ? "Hover a point to see the formations behind it."
    : point ? "Rings are the individual formations."
    : `Rings are this ${held && compared() !== null ? "route" : "formation"}. Dots are the average.`;
}

const pointAt = event => event.target.closest?.(".point");
function showPoint(node) {
  clearTimeout(leaving);
  active = null;
  unit = null;
  point = node ? { type: node.dataset.type, warriors: Number(node.dataset.warriors) } : null;
  drawFormations();
}
for (const type of ["pointerover", "focusin", "click"]) {
  chart.addEventListener(type, event => { if (pointAt(event)) showPoint(pointAt(event)); });
}
chart.addEventListener("pointerout", event => {
  if (pointAt(event) && !pointAt(event).contains(event.relatedTarget)) showPoint(null);
});
chart.addEventListener("focusout", () => showPoint(null));

function update() {
  const { cohort } = view();
  document.querySelector("#source").textContent =
    `${COHORT_NAMES[cohort]} games: ${cohorts[cohort].games.toLocaleString()} across all maps.`;
  drawChart();
  drawFormations();
}

function mapName(map) {
  return map === "overall" ? "All maps" : map[0].toUpperCase() + map.slice(1);
}

function buildTabs(key, values, name) {
  const tabs = document.getElementById(key);
  for (const value of values) {
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = name(value);
    button.setAttribute("aria-pressed", value === selected[key]);
    button.addEventListener("click", () => {
      selected[key] = value;
      preview = null;
      for (const other of tabs.children) other.setAttribute("aria-pressed", other === button);
      update();
    });
    button.addEventListener("pointerenter", event => {
      if (!held || event.pointerType !== "mouse") return;
      preview = { ...selected, [key]: value };
      update();
    });
    button.addEventListener("pointerleave", () => {
      if (!preview) return;
      preview = null;
      update();
    });
    tabs.append(button);
  }
}

buildTabs("cohort", Object.keys(cohorts), cohort => COHORT_NAMES[cohort]);
buildTabs("map", Object.keys(cohorts.qf.samples.naive), mapName);
detail.addEventListener("click", event => {
  if (event.target.id === "release") release();
});
document.addEventListener("keydown", event => {
  if (event.key === "Escape" && held) release();
});
buildBlocks();
update();
new ResizeObserver(() => {
  drawChart();
  drawFormations();
}).observe(chart);
