const { cohorts, formations, lineups, sprites, upgrades, deaths } = FORMATION_DATA;
const COHORT_NAMES = { qf: "Quality-filtered", tournament: "Tournament", late_tournament: "Late tournament" };
const TYPES = ["drone", "speed drone", "warrior", "speed warrior"];
// Each change is "from-to" in TYPES order. A death turns the worker back into a plain drone.
const CHANGES = ["1-3", "0-2", "0-1", "1-0", "2-0", "3-0"];
const TYPE_COLORS = ["", "var(--c1)", "var(--c3)", "var(--c2)"];
const MIN_SAMPLES = 100; // Fewer formation stretches, upgrades or deaths than this is too noisy to show.
const SWITCH_TIME = 4500; // How long the changes stay up after switching maps or games, in ms.
const BIG_SWITCH = 8; // A change of this many points gets the full color and height.
const MAX_STEPS = 4; // Longer routes add up too many small errors to be worth showing.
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

// The same icons for a worker who died: the burst sits in the middle and its red runs out through
// the wings and down the bolt. Each setting goes from 0 to 1.
const DEATH_LOOK = { splatter: 0.74, stain: 0.54, glow: 0.31, drips: 0.71 };
const BLOOD = [235, 2, 38];
const INKS = { o: [15, 15, 15], "=": [138, 138, 138], "+": [200, 200, 200], "-": [228, 228, 228], "#": [255, 255, 255] };
const blend = (from, to, share) => from.map((value, i) => Math.round(value + (to[i] - value) * share));
const smooth = share => { const x = Math.min(1, Math.max(0, share)); return x * x * (3 - 2 * x); };
const rgb = color => `rgb(${color})`;
// How much further than average the red gets along each row of feathers.
const RAGGED = [0, 2, -3, 1, 4, -2, 3, -4, 2, 5, -3, 1, -2, 4, -1, 3, -3, 2, 0, 1];

function stainedWings(stain) {
  const runs = {};
  WING_ROWS.forEach((row, y) => [...row].forEach((ink, x) => {
    if (!INKS[ink]) return;
    const reach = stain * 45 + RAGGED[y] * Math.min(1, stain * 4);
    const share = Math.round(6 * smooth((reach - (35.5 - x)) / 18)) / 6;
    // Shaded feathers turn a darker red, so the wing keeps its shape.
    const shaded = BLOOD.map(value => value * (0.35 + 0.65 * INKS[ink][0] / 255));
    (runs[blend(INKS[ink], shaded, ink === "o" ? share * 0.5 : share)] ??= []).push(`M${x} ${y}h1v1h-1z`);
  }));
  const wing = Object.entries(runs).map(([color, squares]) => `<path fill="rgb(${color})" d="${squares.join("")}"/>`).join("");
  return `<g class="wings">${wing}<g transform="matrix(-1 0 0 1 72 0)">${wing}</g></g>`;
}

// Red rises from the bottom of the bolt, as ever lower parts of it drawn over each other.
function stainedBolt(stain) {
  const corners = BOLT_SHAPE.match(/points="([^"]+)"/)[1].split(" ").map(pair => pair.split(",").map(Number));
  const below = top => corners.flatMap(([x, y], i) => {
    const [nextX, nextY] = corners[(i + 1) % corners.length];
    const crossing = (y < top) !== (nextY < top) ? [[x + (nextX - x) * (top - y) / (nextY - y), top]] : [];
    return [...(y >= top ? [[x, y]] : []), ...crossing];
  });
  const layers = [];
  for (let top = 2; stain && top < 22; top++) {
    const share = smooth((top - 24 + stain * 24) / 11);
    if (share) layers.push(`<polygon fill="${rgb(blend([255, 217, 46], BLOOD, share))}" points="${below(top).join(" ")}"/>`);
  }
  return BOLT_SHAPE + `<g transform="translate(36 10) scale(1.45) translate(-13 -12)">${layers.join("")}</g>`;
}

function deathGlyph(type, { splatter, stain, glow, drips }) {
  const winged = type > 1, [x, width] = winged ? [7, 58] : [21, 30];
  const red = rgb(BLOOD), out = [];
  for (let i = 1; glow && i <= 7; i++) {
    out.push(`<ellipse cx="36" cy="10" rx="${(winged ? 28 : 15) * i / 7}" ry="${17 * i / 7}" fill="${red}" opacity="${glow * 0.17}"/>`);
  }
  if (drips) {
    out.push(`<path fill="${red}" d="${(winged ? [[21, 13, 8], [25, 16, 10], [45, 16, 7], [49, 13, 11]] : [[29, 14, 9], [35, 16, 10], [41, 14, 8]])
      .map(([left, top, length]) => `M${left} ${top}h2v${(length * drips).toFixed(1)}h-2z`).join("")}"/>`);
  }
  if (winged) out.push(stainedWings(stain));
  // The ring fills with red. Behind a bolt it is wider, to show on both sides.
  const filled = smooth(stain * 1.6);
  if (type === 2) out.push(`<circle cx="36" cy="10" r="5.5" stroke-width="3" stroke="${rgb(blend([165, 163, 155], BLOOD, filled))}" fill="${red}" fill-opacity="${filled}"/>`);
  else out.push(`<circle cx="36" cy="10" r="10" fill="${red}" opacity="${filled}"/>`);
  if (splatter) out.push(`<g fill="${red}" transform="translate(36 10) scale(${2 * splatter}) translate(-6.5 -6.5)">${pixels(BURST_ROWS)}</g>`);
  if (type % 2) out.push(stainedBolt(stain));
  return `<svg class="glyph" viewBox="${x} -8 ${width} 36"><rect class="back" x="${x}" y="-8" width="${width}" height="36" rx="5"/>${out.join("")}</svg>`;
}
const DEATHS = SHAPES.map((_, type) => deathGlyph(type, DEATH_LOOK));
const placed = (svg, x, y, width, height = width) => svg.replace("<svg", `<svg x="${x}" y="${y}" width="${width}" height="${height}"`);

const selected = { cohort: "qf", map: "overall" };
let preview = null; // Filters under the mouse while a formation is held.
let switched = null; // { from, timer } just after switching maps or games: the filters before.
let active = null; // Formation under the mouse or focus.
let leaving = 0; // Timer that clears it after the mouse leaves.
let unit = null; // Type of worker picked out in that formation.
let held = null; // { index, cohort, map }: the formation and filters to compare against.
let target = null; // Formation clicked while another is held.
let pressed = null; // Formation the mouse button went down on, to drag to another.
let compares = 0; // Comparisons made so far. The hint shows until the first.
let point = null; // { type, warriors }: the point under the mouse in the chart.
const view = () => preview ?? selected;
const blocks = document.querySelector("#blocks");
const detail = document.querySelector("#detail");
const chart = document.querySelector("#changes");
const cells = [];
let traced = null; // The line in the chart that the mouse was last on.
let chartScale = null; // { X, Y, width } of the current plot, for marking it without redrawing.

const warriorCount = ([, , w, sw]) => w + sw;
const signed = value => {
  const text = Math.abs(value).toFixed(1);
  return (text === "0.0" ? "" : value > 0 ? "+" : "−") + text;
};
const plural = (count, noun) => `${count} ${noun}${count === 1 ? "" : "s"}`;
const describe = formation => formation.map((n, i) => n && plural(n, TYPES[i])).filter(Boolean).join(", ");

// [win rate against a typical opponent, observations, enough samples]. Consecutive events in one
// formation are not independent, so the sample check counts continuous stretches of it instead.
function rates({ cohort, map }) {
  const { naive, unique } = cohorts[cohort].samples;
  return WIN_RATES.rates[`${cohort} ${map}`].map((rate, i) => [rate, naive[map][i][1], unique[map][i][1] >= MIN_SAMPLES]);
}

// How far the model is off just after each kind of change, judged by who went on to win. Measured
// over all quality-filtered games, because one game's result is much noisier than a chance.
let misses = null;
function findMisses() {
  const sums = {};
  for (const [pairs, model] of [[upgrades, MODEL_CHANGES], [deaths, MODEL_DEATHS]]) {
    pairs.forEach(([from, to], i) => {
      const [, after, events, , won] = model.qf.naive.overall[i] ?? [0, 0, 0, 0, 0];
      const sum = sums[changeType({ from, to })] ??= { off: 0, events: 0 };
      sum.off += (won - after) * events;
      sum.events += events;
    });
  }
  return Object.fromEntries(Object.entries(sums).map(([type, { off, events }]) => [type, off / events]));
}

function allLinks({ cohort, map }) {
  misses ??= findMisses();
  const wins = cohorts[cohort].samples.naive[map]; // Against the opponents these teams really had.
  return [["upgrade", upgrades, MODEL_CHANGES], ["death", deaths, MODEL_DEATHS]].flatMap(([kind, pairs, model]) =>
    pairs.flatMap(([from, to], i) => {
      const estimate = model[cohort].naive[map][i];
      if (!estimate) return [];
      const [before, modeled, events] = estimate;
      const after = modeled + misses[changeType({ from, to })];
      // The gap in win rate between the two formations is head + change + later: how far these teams
      // were ahead of others in the old formation just before, and how far others in the new
      // formation are ahead of these just after.
      return [{ kind, from, to, events, change: 100 * (after - before), head: 100 * (before - wins[from][0]), later: 100 * (wins[to][0] - after) }];
    }));
}

const transitions = filters => allLinks(filters).filter(({ events }) => events >= MIN_SAMPLES);

// Every way to reach each other formation in the fewest upgrades and deaths, within the limit.
// A path is as likely as its steps are, each step being one of the changes seen from where it
// starts. The change is the average over the paths, and steps are those of the likeliest.
function routesFrom(start, filters, limit = MAX_STEPS) {
  const links = transitions(filters);
  const leaving = {};
  for (const { from, events } of links) leaving[from] = (leaving[from] ?? 0) + events;
  const routes = new Map([[start, { steps: [], best: 1, weight: 1, change: 0, types: {}, into: [] }]]);
  for (let frontier = [start], length = 0; frontier.length && length < limit; length++) {
    const next = new Map();
    for (const link of links) {
      if (!frontier.includes(link.from) || routes.has(link.to)) continue;
      const route = routes.get(link.from);
      const odds = link.events / leaving[link.from];
      if (!next.has(link.to)) next.set(link.to, { best: 0, weight: 0, into: [] });
      const reached = next.get(link.to);
      reached.weight += route.weight * odds;
      reached.into.push({ link, weight: route.weight * odds });
      if (route.best * odds > reached.best) {
        reached.best = route.best * odds;
        reached.steps = [...route.steps, link];
      }
    }
    for (const [index, route] of next) {
      route.change = 0;
      route.types = {};
      for (const { link, weight } of route.into) {
        const before = routes.get(link.from), share = weight / route.weight;
        route.change += share * (before.change + link.change);
        for (const [type, change] of [...Object.entries(before.types), [changeType(link), link.change]]) {
          route.types[type] = (route.types[type] ?? 0) + share * change;
        }
      }
      routes.set(index, route);
    }
    frontier = [...next.keys()];
  }
  return routes;
}

function changedTypes(from, to) {
  const lost = formations[from].findIndex((n, i) => n > formations[to][i]);
  const gained = formations[to].findIndex((n, i) => n > formations[from][i]);
  return [lost, gained];
}

const deathIcon = link => link?.kind === "death" ? DEATHS[changedTypes(link.from, link.to)[0]] : "";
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
    (to === "0" ? DEATHS[from] : `${GLYPHS[from]}→${GLYPHS[to]}`) + "</span>";
}

// The characters themselves. Workers other than the picked type are dimmed.
function teamHtml(lineup, picked = null) {
  return '<div class="team" aria-hidden="true">' + lineup.map(worker =>
    `<span class="worker${picked !== null && picked !== workerType(worker) ? " dim" : ""}"><img alt="" src="${sprites[worker[0]][worker[1] ? "warrior" : "drone"]}">${worker[2] ? GLYPHS[1] : ""}</span>`
  ).join("") + "</div>";
}

// Follow the first team's workers along a route. Returns the same characters as they end up, and
// what happened to each: the wings or speed it gained, or how it died, and the points that brought.
// Workers that change the same way share those points evenly, whichever went first.
function followWorkers(start, { steps, types }) {
  const workers = teams[start].map(worker => ({ character: worker[0], type: workerType(worker), marks: [], points: 0 }));
  const kinds = steps.map(changeType);
  for (const kind of kinds) {
    const [from, to] = kind.split("-").map(Number);
    // Where several could change, stay with one that already has.
    const worker = workers.filter(({ type }) => type === from).sort((a, b) => b.marks.length - a.marks.length)[0];
    worker.marks.push(to === 0 ? DEATHS[from] : GLYPHS[to - from]);
    worker.points += types[kind] / kinds.filter(other => other === kind).length;
    worker.type = to;
  }
  // A lone worker's points are the total, which is already beside it.
  const several = workers.filter(({ marks }) => marks.length).length > 1;
  return {
    lineup: workers.map(({ character, type }) => [character, type >> 1, type & 1]),
    marks: `<div class="team marks" aria-hidden="true">${workers.map(({ marks, points }) => `<div><span>${marks.join("")}</span>${several && marks.length ? signed(points) : ""}</div>`).join("")}</div>`,
  };
}

const workerType = ([, isWarrior, hasSpeed]) => 2 * isWarrior + hasSpeed;
const byType = (a, b) => workerType(a) - workerType(b);
// The characters go from plain drone to speed warrior.
const teams = lineups.map(lineup => [...lineup].sort(byType));
// One slot per worker, laid out like the table: the fastest two on top, then wings to the right.
const slots = lineups.map(lineup => {
  const fastest = [...lineup].sort((a, b) => b[2] - a[2] || b[1] - a[1]);
  return [...fastest.slice(0, 2).sort(byType), ...fastest.slice(2).sort(byType)];
});
const slotsHtml = lineup => '<div class="slots" aria-hidden="true">' + lineup.map(worker =>
  `<span class="slot" data-type="${workerType(worker)}">${glyph(workerType(worker), false)}</span>`).join("") + "</div>";

// Laid out like a periodic table, starting from four drones at the top left: a group of columns
// per warrior count and a row per number of workers with speed. Within a row, speed shifts from drones to warriors going right.
function buildBlocks() {
  const rows = document.createElement("div");
  rows.className = "rows";
  rows.innerHTML = "<h3></h3>" + [0, 1, 2, 3, 4].map(count => `<span role="img" aria-label="${count} with speed" title="${count} with speed">${count}${GLYPHS[1]}</span>`).join("");
  blocks.append(rows);
  for (let warriors = 0; warriors <= 4; warriors++) {
    const block = document.createElement("div");
    block.className = "block";
    block.innerHTML = `<h3 aria-label="${plural(warriors, "warrior")}" title="${plural(warriors, "warrior")}">${warriors}${GLYPHS[2]}</h3>`;
    const grid = document.createElement("div");
    grid.className = "cells";
    grid.style.setProperty("--columns", Math.min(warriors, 4 - warriors) + 1);
    for (let speed = 0; speed <= 4; speed++) {
      const fewest = Math.max(0, speed - (4 - warriors));
      for (let sw = fewest; sw <= Math.min(warriors, speed); sw++) {
        const index = formations.findIndex(f => f[1] === speed - sw && f[2] === warriors - sw && f[3] === sw);
        const cell = document.createElement("div");
        cell.className = "cell";
        cell.tabIndex = 0;
        cell.setAttribute("role", "button");
        // Keep each speed warrior count in its own column while the group is wide enough.
        cell.style.gridArea = `${speed + 1} / ${(warriors <= 2 ? sw : sw - fewest + (speed === 4 ? 4 - warriors : 0)) + 1}`;
        // The cell keeps its size for the mouse while the tile inside it shrinks and grows.
        cell.innerHTML = `<div class="tile">${slotsHtml(slots[index])}<div class="value"></div></div>`;
        const point = event => {
          dragTo(index, event);
          const spot = spotAt(index, event);
          activate(index, spot === null ? null : workerType(slots[index][spot]));
          cell.style.setProperty("--spot", spot === null ? "" : `${spot % 2 ? 75 : 25}% ${spot < 2 ? 25 : 75}%`);
        };
        cell.addEventListener("pointerenter", point);
        cell.addEventListener("pointermove", point);
        cell.addEventListener("pointerleave", () => {
          // Wait a moment, so crossing between tiles does not flash the whole table back.
          clearTimeout(leaving);
          leaving = setTimeout(activate, 80, null);
        });
        cell.addEventListener("focus", () => activate(index));
        cell.addEventListener("blur", () => activate(null));
        cell.addEventListener("pointerdown", event => {
          if (event.pointerType === "mouse" && event.button === 0) pressed = index;
        });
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
  blocks.append(hint);
}

// The slot whose worker is under the mouse, or null anywhere else on the tile. The stylesheet
// draws the same ovals.
function spotAt(index, { clientX, clientY }) {
  // Measured from the cell, which unlike the tile never changes size. In slots from the corner.
  const box = cells[index].getBoundingClientRect();
  const x = (clientX - box.left) / box.width * 2;
  const y = (clientY - box.top) / cells[index].querySelector(".slots").offsetHeight * 2;
  const column = x < 1 ? 0 : 1, row = y < 1 ? 0 : 1;
  if (Math.hypot(x - column - 0.5, y - row - 0.5) > 0.3) return null;
  return 2 * row + column;
}

// While one type of worker is picked, changes to the others fade back.
const faded = link => unit !== null && changedTypes(link.from, link.to)[0] !== unit;

// Like the two hives in the game, seen from blue: the gold side's orange below zero, blue above, full strength at `limit`.
function tint(value, limit) {
  const strength = Math.min(1, Math.abs(value) / limit) * 100;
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

// How long a team keeps a formation: its total time over the number of separate stays.
function lasts(index, { cohort, map }) {
  const stays = FORMATION_TIMES.stays[cohort][map][index];
  if (stays < MIN_SAMPLES) return "Lasts: too few samples";
  return `Lasts ${(FORMATION_TIMES[cohort][map][index].reduce((sum, time) => sum + time, 0) / stays).toFixed(1)} s on average`;
}

// How far through a game teams have a formation, on average. All formations together average 50%.
const STAGES = [[42, "Early game"], [47, "Early to mid"], [53, "Mid game"], [58, "Mid to late"], [Infinity, "Late game"]];
function stageHtml(index, { cohort, map }) {
  if (FORMATION_TIMES.stays[cohort][map][index] < MIN_SAMPLES) return "Stage: too few samples";
  const progress = FORMATION_TIMES.progress[cohort][map][index];
  return `<b>${STAGES.find(([end]) => progress < end)[1]}</b> ${Math.round(progress)}% through`;
}

// The share of teams still playing that have a formation in each slice of game time, on the same
// color scale as the dial.
const clock = slice => `${Math.floor(slice * FORMATION_TIMES.slice / 60)}:${String(slice * FORMATION_TIMES.slice % 60).padStart(2, "0")}`;
function whenHtml(index, { cohort, map }) {
  const seconds = FORMATION_TIMES[cohort][map];
  const shares = seconds[index].map((time, slice) => time / seconds.reduce((sum, times) => sum + times[slice], 0));
  const most = Math.max(...shares), last = shares.length - 1;
  if (!most) return "";
  const span = slice => slice === last ? `after ${clock(last)}` : `${clock(slice)}–${clock(slice + 1)}`;
  const bars = shares.map((share, slice) => {
    const band = RARITY.findIndex(([low]) => share >= low);
    return `<i class="band${band < 0 ? RARITY.length - 1 : band}" style="height:${(100 * share / most).toFixed(1)}%" title="${span(slice)}: ${(100 * share).toPrecision(2)}% of teams"></i>`;
  }).join("");
  const ticks = shares.flatMap((_, slice) => slice * FORMATION_TIMES.slice % 60 ? [] : `<span style="left:${100 * slice / shares.length}%">${clock(slice)}${slice === last ? "+" : ""}</span>`).join("");
  const stage = stageHtml(index, { cohort, map });
  return `<div class="when" role="img" aria-label="${stage.replace(/<.*?>/g, "")}. Share of teams by game time. Most common ${span(shares.indexOf(most))}"><div>${stage}</div><div class="bars">${bars}</div><div class="ticks">${ticks}</div></div>`;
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

const routeShown = () => held !== null && compared() !== null;

function shownLinks() {
  const links = transitions(view());
  if (point) {
    return links.filter(link => changeType(link) === point.type && otherWarriors(link) === point.warriors);
  }
  if (routeShown()) return routesFrom(held.index, view()).get(compared())?.steps ?? [];
  return links.filter(({ from }) => from === (held ? held.index : active));
}

function drawFormations() {
  const links = shownLinks();
  blocks.classList.toggle("active", point !== null || unit !== null || (held ? compared() : active) !== null);
  detail.classList.toggle("held", held !== null);
  if (switched && (held || point || active !== null)) endSwitch();
  if (switched) drawSwitch();
  else if (held && !point) drawComparison();
  else drawWinRates(links);
  const bands = rarities(view());
  cells.forEach((cell, i) => {
    cell.classList.toggle("rare", bands[i].band === 3);
    cell.classList.toggle("very-rare", bands[i].band === 4);
    const picked = unit !== null && i === active;
    cell.classList.toggle("picked", picked);
    cell.classList.toggle("pickable", i === active && (!held || (i === held.index && target === null)));
    cell.querySelectorAll(".slot").forEach(slot => slot.classList.toggle("unit", picked && Number(slot.dataset.type) === unit));
  });
  drawHint(links);
  markChart(links);
}

// Just after a switch, each formation shows how much its win rate changed. Only changes that are
// clearly not chance get a number.
function drawSwitch() {
  const { from } = switched, to = view();
  const [before, after] = [from, to].map(rates);
  const key = ({ cohort, map }) => `${cohort} ${map}`;
  const clear = WIN_RATES.clear[`${key(from)}|${key(to)}`] ?? WIN_RATES.clear[`${key(to)}|${key(from)}`];
  let shown = 0, marked = 0;
  after.forEach((row, i) => {
    const enough = row[2] && before[i][2], change = 100 * (row[0] - before[i][0]);
    const isClear = enough && clear[i] === "1";
    shown += enough;
    marked += isClear;
    cells[i].style.setProperty("--size", Math.min(1, Math.abs(change) / BIG_SWITCH));
    setCell(i, {
      className: isClear ? (change > 0 ? "rise" : "fall") : "unclear",
      background: isClear ? tint(change, BIG_SWITCH) : "none",
      text: isClear ? signed(change) : enough ? "≈" : "–",
      label: isClear ? `${signed(change)} points` : enough ? "no clear change" : "too few samples",
    });
  });
  detail.innerHTML = `<div><strong>${filterName(from, to)} → ${filterName(to, from)}</strong></div>` +
    `<div>${marked ? `Win % clearly changes for ${marked} of ${plural(shown, "lineup")}.` : "No lineup's win % clearly changes."} ≈ could be chance.</div>` +
    scale(`−${BIG_SWITCH}`, `+${BIG_SWITCH} points or more`);
}

function endSwitch() {
  clearTimeout(switched?.timer);
  switched = null;
  blocks.classList.remove("switching");
}

// A held formation already shows its own changes between filters.
function startSwitch(from) {
  endSwitch();
  if (held || (from.cohort === selected.cohort && from.map === selected.map)) return;
  switched = { from, timer: setTimeout(() => { endSwitch(); drawFormations(); }, SWITCH_TIME) };
  void blocks.offsetWidth; // Restarts the animation when one switch follows another.
  blocks.classList.add("switching");
}

function drawWinRates(links) {
  const data = rates(view());
  data.forEach((row, i) => {
    const link = links.find(({ to }) => to === i);
    setCell(i, {
      className: point ? (link ? link.kind : links.some(({ from }) => from === i) ? "from" : "") : i === active ? "source" : link?.kind,
      link,
      background: row[2] ? tint(row[0] - 0.5, 0.2) : "none",
      text: link ? deathIcon(link) + signed(link.change) : row[2] ? (100 * row[0]).toFixed(0) : "–",
      label: row[2] ? percent(row) + " wins" : "too few samples",
    });
  });
  if (point) {
    detail.innerHTML = "<div>Gray outlines are before, colored outlines are after.</div>";
    return;
  }
  if (active === null) {
    detail.innerHTML = "<div>Hover a lineup for its upgrades and deaths. Point at one of its icons to pick out that worker. Click to hold it and compare.</div>" +
      scale("Loses more", "Wins more") +
      (data.every(([, , enough]) => enough) ? "" : `<div class="scale">– Seen fewer than ${MIN_SAMPLES} times</div>`);
    return;
  }
  detail.innerHTML = `<div class="who">${teamHtml(teams[active], unit)}${dialHtml(active, view())}</div>` +
    `<div><strong>${data[active][2] ? percent(data[active]) + " wins" : "Too few samples"}</strong><div class="lasts">${lasts(active, view())}</div></div>` + whenHtml(active, view());
}

// Upgrades, then the death that undoes each.
const LEDGER = ["1-3", "0-2", "0-1", "3-0", "2-0", "1-0"];

// Every cell shows its combined change from the held lineup. The formation under the
// mouse, or the clicked one, also shows the route there.
function drawComparison() {
  const start = held.index;
  const now = view();
  const routes = routesFrom(start, now);
  const other = compared();
  const everywhere = routesFrom(start, now, Infinity);
  const route = other === null ? null : routes.get(other);
  const data = rates(now);
  cells.forEach((_, i) => {
    const found = routes.get(i);
    const step = route ? route.steps.find(({ to }) => to === i) : found?.steps.length === 1 && found.steps[0];
    setCell(i, {
      className: [i === start ? "source" : step ? step.kind : "", i === other && "target"].filter(Boolean).join(" "),
      link: step || undefined,
      background: i === start || !found ? "none" : tint(found.change, 15),
      text: i === start ? percent(data[i]) : deathIcon(step) + (found ? signed(found.change) : "–"),
      label: i === start ? "held, " + percent(data[i]) + " wins" : found ? signed(found.change) + " points from the held lineup" : everywhere.has(i) ? `more than ${MAX_STEPS} steps from the held lineup` : "too few samples",
    });
  });

  // One column for the filters in force when the formation was held, plus one for any new filters.
  // Each reads down from one team's win rate to the other's: the upgrades and deaths between them,
  // then everything else. Rounding first makes the shown numbers add up.
  const changed = now.cohort !== held.cohort || now.map !== held.map;
  const rounded = value => Math.round(10 * value) / 10;
  const columns = (changed ? [held, now] : [now]).map(filters => {
    const wins = rates(filters);
    const winRate = ([rate, , enough]) => enough ? rounded(100 * rate) : null;
    const from = winRate(wins[start]), to = other === null ? null : winRate(wins[other]);
    const path = other === null ? null : routesFrom(start, filters).get(other);
    const change = path && from !== null && to !== null ? rounded(path.change) : null;
    return { name: filterName(filters, filters === held ? now : held), from, change, rest: change === null ? null : to - from - change, to };
  });
  const row = (key, label, name) => {
    const values = columns.map(column => column[key]);
    const show = value => value === null ? "–" : key === "from" || key === "to" ? value.toFixed(1) + "%" : signed(value);
    return `<tr class="row-${key}"><th${name ? ` aria-label="${name}" title="${name}"` : ""}>${label}</th>${values.map(value => `<td>${show(value)}</td>`).join("")}` +
      (changed ? `<td>${values.includes(null) ? "–" : signed(values[1] - values[0])}</td>` : "") + "</tr>";
  };
  const followed = route && followWorkers(start, route);
  const between = route ? followed.marks : everywhere.has(other) ? `Over ${MAX_STEPS} steps apart` : "Too few events";
  const rows = other === null ? `<tr class="row-empty"><th colspan="${columns.length + 1 + changed}">Drag to another to compare</th></tr>`
    : row("change", between, route?.steps.map(step => changeName(changeType(step))).join(", ")) + row("rest", "Everything else") + row("to", teamHtml(route ? followed.lineup : teams[other]), describe(formations[other]));
  detail.innerHTML = `<button type="button" id="release" aria-label="Release" title="Release">×</button>` +
    `<table><thead><tr><th></th>${columns.map(({ name }) => `<th>${changed ? name : "Win %"}</th>`).join("")}${changed ? "<th>Diff</th>" : ""}</tr></thead>` +
    `<tbody>${row("from", teamHtml(teams[start], start === active ? unit : null), describe(formations[start]))}${rows}</tbody></table>` +
    `<div class="seen"><div><div class="lasts">${lasts(other ?? start, now)}</div>${whenHtml(other ?? start, now)}</div>${dialHtml(other ?? start, now)}</div>`;
}

function activate(index, type = null) {
  clearTimeout(leaving);
  if (held && (index !== held.index || target !== null)) type = null; // A comparison is about whole formations.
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

// Dragging from one formation to another holds the first and compares the second.
function dragTo(index, { buttons }) {
  if (pressed === null || pressed === index || !(buttons & 1)) return;
  if (held?.index !== pressed) held = { index: pressed, ...selected };
  target = point = null;
  blocks.classList.add("dragging");
}
for (const type of ["pointerup", "pointercancel"]) document.addEventListener(type, event => {
  if (blocks.classList.contains("dragging") && event.target.closest?.(".cell") && active !== null && active !== held?.index) {
    target = active;
    drawFormations();
  }
  pressed = null;
  blocks.classList.remove("dragging");
});

// After the first click, a ghost cursor shows the way from the held lineup to a nearby one.
const hint = document.createElement("div");
hint.className = "hint";
hint.hidden = true;
hint.innerHTML = '<svg viewBox="0 0 16 22" aria-hidden="true"><path d="M1 1v16l4-4 3 7 3-1.3-3-6.7h6z"/></svg>' +
  `<span role="status">${matchMedia("(hover: none)").matches ? "Tap" : "Drag to"} another to compare</span>`;
function drawHint(links) {
  if (routeShown()) compares++;
  hint.hidden = !held || compares > 0 || point !== null;
  if (hint.hidden) return;
  const center = index => [cells[index].offsetLeft + cells[index].offsetWidth / 2, cells[index].offsetTop + cells[index].offsetHeight / 2];
  const [x, y] = center(held.index);
  const nearest = links.map(({ to }) => center(to).map((value, axis) => value - [x, y][axis]))
    .sort((a, b) => Math.hypot(...a) - Math.hypot(...b))[0] ?? [0, 0];
  const label = hint.querySelector("span");
  const half = label.offsetWidth / 2;
  // The label goes on the far side of the held formation, clear of the cursor's path.
  const below = nearest[1] < 0 || y < cells[held.index].offsetHeight;
  hint.style.translate = `${x}px ${y}px`;
  hint.style.setProperty("--x", nearest[0] + "px");
  hint.style.setProperty("--y", nearest[1] + "px");
  label.style.left = Math.min(Math.max(x, half), blocks.clientWidth - half) - x - half + "px";
  label.style.top = (below ? 1 : -1) * (cells[held.index].offsetHeight / 2 + 18) - 13 + "px";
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

const overlap = (a, b) => Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0])) * Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1]));

function drawChart() {
  const series = changeSeries();
  const width = Math.max(300, chart.clientWidth);
  const height = 310, left = 46, right = 30, top = 28, bottom = 44, size = 23;
  const values = [0, ...series.flatMap(({ points }) => points.map(({ y }) => y))];
  const max = Math.max(...values), min = Math.min(...values);
  const step = (width - left - right) / 4;
  const X = x => left + step * (x + 0.52);
  const Y = y => top + (height - top - bottom) * (max - y) / (max - min || 1);
  const gap = max - min > 12 ? 5 : 2;
  const out = [];
  for (let tick = Math.ceil(min / gap) * gap; tick <= max; tick += gap) {
    out.push(`<line class="axis${tick ? "" : " zero"}" x1="${left}" x2="${width - right}" y1="${Y(tick)}" y2="${Y(tick)}"/>` +
      `<text x="${width}" y="${Y(tick) + 4}" text-anchor="end">${tick ? signed(tick).replace(".0", "") : 0}</text>`);
  }
  for (let x = 0; x < 4; x++) {
    out.push(`<g role="img" aria-label="${plural(x, "other warrior")}"><title>${plural(x, "other warrior")}</title>` +
      `<text x="${X(x) - 3}" y="${height - 7}" text-anchor="end">${x}</text>${placed(GLYPHS[2], X(x), height - 22, 32, 19)}</g>`);
  }
  for (const { type, color, death, points } of series) {
    out.push(`<polyline data-type="${type}" fill="none" stroke-width="2.5"${death ? ' stroke-dasharray="6 5"' : ""} style="stroke:${color}" points="${points.map(({ x, y }) => X(x) + "," + Y(y)).join(" ")}"/>`);
  }
  // A line's values show while the mouse is on it. They go left of the dot, on the side the line does
  // not come from, because the rings go on the right.
  const dots = [], numbers = [], names = [];
  for (const { type, color, points } of series) {
    points.forEach(({ x, y, events }, i) => {
      dots.push(`<g class="point" data-type="${type}" data-warriors="${x}" tabindex="0" role="button" aria-label="${changeName(type)}, ${plural(x, "other warrior")}: ${signed(y)} points, seen ${events.toLocaleString()} times">` +
        `<circle class="hit" r="17" cx="${X(x)}" cy="${Y(y)}"/><circle class="dot" r="6" cx="${X(x)}" cy="${Y(y)}" style="fill:${color}"/></g>`);
      numbers.push(`<text class="val" data-type="${type}" data-warriors="${x}" text-anchor="end" x="${X(x) + 4}" y="${Y(y) + (i && points[i - 1].y > y ? 20 : -10)}">${signed(y)}</text>`);
    });
    names.push({ type, y: Y(points[0].y) - size / 2 });
  }
  // Icons in the left margin name each line, level with where it starts: the worker made, or lost.
  names.sort((a, b) => a.y - b.y).forEach((label, i) => {
    if (i) label.y = Math.max(label.y, names[i - 1].y + size + 2);
    const [from, to] = label.type.split("-"), { y } = label;
    out.push(`<g role="img" aria-label="${changeName(label.type)}"><title>${changeName(label.type)}</title>` +
      placed(to === "0" ? DEATHS[from] : GLYPHS[to], 0, y, 36, size) + "</g>");
  });
  chart.setAttribute("viewBox", `0 0 ${width} ${height}`);
  chart.style.height = height + "px";
  chart.innerHTML = `<g class="lines">${out.join("")}</g>${dots.join("")}<g id="marks"></g>${numbers.join("")}`;
  chartScale = { X, Y, width: width - right };
  raiseTraced();
}

// The line that the mouse was last on goes in front, so its dots win where others are close by.
// The others move back instead, because moving what is under the mouse would lose it.
function raiseTraced() {
  if (!traced) return;
  const lines = chart.querySelector(".lines");
  lines.after(...chart.querySelectorAll(`.point:not([data-type="${traced}"])`));
  lines.append(...lines.querySelectorAll(`polyline[data-type="${traced}"]`));
}

const ring = link => `<circle class="ring${faded(link) ? " faded" : ""}" r="5" cx="${chartScale.X(otherWarriors(link)) + 14}" cy="${chartScale.Y(link.change)}" style="stroke:${linkColor(link)}"/>`;

// Where each step's numbered badge goes. Steps worth about the same sit side by side, level
// with their value, or failing that just above or below.
function badgeSpots(steps) {
  const placed = [];
  const clash = (x, y) => placed.some(other => Math.abs(other.x - x) < 18 && Math.abs(other.y - y) < 18);
  for (const link of steps) {
    const left = chartScale.X(otherWarriors(link)), level = chartScale.Y(link.change);
    placed.push([0, -18, 18, -36, 36].flatMap(dy => [20, 38, -20, -38].map(dx => ({ x: left + dx, y: level + dy })))
      .find(({ x, y }) => x > 82 && x < chartScale.width - 9 && !clash(x, y)) ?? { x: left + 20, y: level });
  }
  return placed;
}

// Rings for single changes, or numbered badges for a route with white around its two ends.
// Each has its value beside it, wherever there is room.
function valueMarks(links) {
  const route = routeShown() ? links : [];
  const spots = badgeSpots(route);
  const marks = links.map((link, i) => i < route.length ? { link, ...spots[i], r: 10 }
    : { link, x: chartScale.X(otherWarriors(link)) + 14, y: chartScale.Y(link.change), r: 6 });
  const boxOf = node => {
    const { x, y, width, height } = node.getBBox();
    return [x, y, x + width, y + height];
  };
  const busy = [...marks.map(({ x, y, r }) => [x - r, y - r, x + r, y + r]), ...[...chart.querySelectorAll(".shown .dot, .lines > text, .lines > g")].map(boxOf)];
  const values = marks.map(({ link, x, y, r }) => {
    const text = signed(link.change), half = text.length * 4 + 1, side = r + half + 2, dot = chartScale.X(otherWarriors(link)) - x - 8 - half;
    const spots = [[side, 0], [0, -r - 8], [0, r + 8], [side - 4, -11], [side - 4, 11], [dot, 0], [-side, 0], [dot, -11], [dot, 11], [side, -20], [side, 20], [dot, -20], [dot, 20], [0, -r - 24], [0, r + 24]]
      .map(([dx, dy]) => [x + dx - half, y + dy - 7, x + dx + half, y + dy + 7]);
    const cost = (box, i) => i + busy.reduce((sum, other) => sum + overlap(box, other), 0) * 5 + (box[1] < 0 ? 1000 : 0);
    const costs = spots.map(cost);
    const box = spots[costs.indexOf(Math.min(...costs))];
    busy.push(box);
    return `<text class="value${faded(link) ? " faded" : ""}" text-anchor="middle" x="${(box[0] + box[2]) / 2}" y="${box[1] + 12}" style="--line-color:${linkColor(link)}">${text}</text>`;
  });
  return marks.map(({ link, x, y }, i) => i >= route.length ? ring(link)
    : `<g class="stop${i === 0 || i === route.length - 1 ? " terminal" : ""}"><circle r="9" cx="${x}" cy="${y}" style="fill:${linkColor(link)}"/><text x="${x}" y="${y + 4}" text-anchor="middle">${i + 1}</text></g>`).join("") + values.join("");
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
  for (const node of chart.querySelectorAll("polyline, .point, .val")) {
    node.classList.toggle("line", point?.type === node.dataset.type);
    node.classList.toggle("exact", point?.type === node.dataset.type && point.warriors === Number(node.dataset.warriors));
  }
  document.querySelector("#marks").innerHTML = point ? links.map(ring).join("") : valueMarks(links);
  // Never empty, so the chart below does not move.
  document.querySelector("#chart-note").textContent = !links.length ? "Hover a dot for numbers and lineups."
    : point ? "Rings are the individual lineups."
    : routeShown() ? "Numbers are the likeliest path. Dots are averages."
    : "Rings are this lineup. Dots are the average.";
}

// The same split for each kind of change, averaged over every time it happened.
function drawGaps() {
  const links = transitions(view());
  document.querySelector("#gaps").innerHTML = "<thead><tr><th></th><th>Head start</th><th>The change</th><th>Afterwards</th><th>Observed gap</th></tr></thead><tbody>" +
    LEDGER.map(type => {
      const alike = links.filter(link => changeType(link) === type);
      const events = alike.reduce((sum, link) => sum + link.events, 0);
      const parts = ["head", "change", "later"].map(part => alike.reduce((sum, link) => sum + link[part] * link.events, 0) / events);
      const cell = (value, part) => `<td class="part-${part}">${events ? signed(value) : "–"}</td>`;
      return `<tr><th>${changeHtml(type)}</th>${parts.map((value, i) => cell(value, ["head", "change", "later"][i])).join("")}${cell(parts.reduce((a, b) => a + b), "observed")}</tr>`;
    }).join("") + "</tbody>";
}

const pointAt = event => event.target.closest?.(".point");
function showPoint(node) {
  clearTimeout(leaving);
  active = null;
  unit = null;
  point = node ? { type: node.dataset.type, warriors: Number(node.dataset.warriors) } : null;
  drawFormations();
}
chart.addEventListener("pointerover", event => {
  const type = pointAt(event)?.dataset.type;
  if (!type || type === traced) return;
  traced = type;
  raiseTraced();
});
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
  drawGaps();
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
      const from = { ...selected };
      selected[key] = value;
      preview = null;
      startSwitch(from);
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
blocks.style.setProperty("--switch-time", SWITCH_TIME + "ms");
buildBlocks();
update();
new ResizeObserver(() => {
  drawChart();
  drawFormations();
}).observe(chart);
