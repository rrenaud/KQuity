const COHORT_NAMES = { qf: "Quality-filtered", tournament: "Tournament", late_tournament: "Late tournament" };
const MAP_NAMES = { overall: "All maps", day: "Day", night: "Night", dusk: "Dusk", twilight: "Twilight" };
const SURFACES = { observed: "Win rate", value: "Swing value", both: "Compare" };
const KNOWN = { observed: "enough", value: "valued" };
const LEVELS = [30, 35, 40, 45, 50, 55, 60, 65, 70, 75]; // Win chances with a contour.
const FINE = 24; // Steps between neighboring points when drawing the surface.
const SIDE = 4 * FINE + 1;
const SIZE = 720, STEP = 130; // The drawing's size, and the distance between points.
const RIM = 10; // Fine steps of color beyond the outer points.
const SHEET = SIDE + 2 * RIM;
const DIAMOND = 0.76; // How much smaller the map gets when it stands on its corner.
const FULL_COLOR = 20; // Win rates this many points from even get the full color, as in the periodic table.

const RISE = 1.35; // How tall the terrain is for each unit of log-odds.
const BASE = -1.35; // Where its floor is.
const VIEWS = { solid: "3D", straight: "Speed × warriors", turned: "Total × balance" };
// Where the camera looks from. Flat views look straight down. Lift raises the terrain and adds perspective.
const CAMERAS = {
  straight: { yaw: 0, pitch: Math.PI / 2, lift: 0, scale: STEP, distance: 8, x: 0, y: 0, z: 0, right: 44, down: -30 },
  turned: { yaw: -Math.PI / 4, pitch: Math.PI / 2, lift: 0, scale: STEP * DIAMOND, distance: 8, x: 0, y: 0, z: 0, right: 0, down: 0 },
  solid: { yaw: 0.6, pitch: 0.62, lift: 1, scale: 103, distance: 8, x: 0, y: 0, z: -0.1, right: 0, down: -95 },
};

const state = { cohort: "qf", map: "overall", surface: "observed", axes: "solid", flow: false };
let camera = { ...CAMERAS.solid };
let ground = null; // Heights on screen, which glide from one surface to the next.
let shares = null; // The shares on screen, which glide from one view to the next.
// The family being read, as its place in the formations, and the spot it is at. A click holds it.
let active = null, picked = null, held = false;
let peeked = null; // A variant under the mouse in the panel, which the map points out.
let dragging = false;
let pointing = false; // The mouse is over the drawing.
let drawn = null; // Surfaces for the current games and map.

const $ = selector => document.querySelector(selector);
const canvas = $("#flat"), svg = $("svg"), detail = $("#detail");
const still = matchMedia("(prefers-reduced-motion: reduce)").matches;
const view = () => LANDSCAPE.views[`${state.cohort} ${state.map}`];
const chance = odds => 100 / (1 + Math.exp(-odds));
const oddsOf = percent => Math.log(percent / (100 - percent));
const plural = (count, noun) => `${count} ${noun}${count === 1 ? "" : "s"}`;
const signed = value => (value.toFixed(1) === "0.0" || value.toFixed(1) === "-0.0" ? "" : value > 0 ? "+" : "−") + Math.abs(value).toFixed(1);
const { formations, lineups, sprites, cohorts } = FORMATION_DATA;
const workerType = ([, isWarrior, hasSpeed]) => 2 * isWarrior + hasSpeed;
// The characters go from plain drone to speed warrior.
const teams = lineups.map(lineup => [...lineup].sort((a, b) => workerType(a) - workerType(b)));
const teamHtml = lineup => lineup.map(worker =>
  `<span class="worker"><img alt="" src="${sprites[worker[0]][worker[1] ? "warrior" : "drone"]}">${worker[2] ? GLYPHS[1] : ""}</span>`).join("");
const lerp = (a, b, t) => a + (b - a) * t;

// A curve through five heights that never overshoots them, so it draws no hills between points.
function monotone(heights) {
  const slopes = [0, 1, 2, 3].map(i => heights[i + 1] - heights[i]);
  const inner = i => slopes[i - 1] * slopes[i] <= 0 ? 0 : 2 / (1 / slopes[i - 1] + 1 / slopes[i]);
  const end = (near, far) => {
    const slope = (3 * near - far) / 2;
    return slope * near <= 0 ? 0 : near * far <= 0 && Math.abs(slope) > 3 * Math.abs(near) ? 3 * near : slope;
  };
  const tangents = [end(slopes[0], slopes[1]), inner(1), inner(2), inner(3), end(slopes[3], slopes[2])];
  return x => {
    const i = Math.min(3, Math.floor(x)), t = x - i;
    return heights[i] * (1 + 2 * t) * (1 - t) ** 2 + tangents[i] * t * (1 - t) ** 2 + heights[i + 1] * t * t * (3 - 2 * t) + tangents[i + 1] * t * t * (t - 1);
  };
}
function surfaceThrough(points) {
  const rows = [0, 1, 2, 3, 4].map(m => {
    const curve = monotone(points.slice(5 * m, 5 * m + 5));
    return Array.from({ length: SIDE }, (_, i) => curve(i / FINE));
  });
  const columns = rows[0].map((_, i) => monotone(rows.map(row => row[i])));
  return Array.from({ length: SIDE }, (_, j) => columns.map(column => column(j / FINE)));
}

let halfWidth = SIZE / 2; // Half the drawing's width. In 3D it fills the panel.
let seen = []; // Which spots can be seen from here.

// Lines of equal height through a fine grid, joined end to end.
function contour(grid, level) {
  const ends = new Map(), segments = [];
  const key = ([x, y]) => `${x.toFixed(4)},${y.toFixed(4)}`;
  for (let y = 0; y < SIDE - 1; y++) for (let x = 0; x < SIDE - 1; x++) {
    const corners = [[x, y], [x + 1, y], [x + 1, y + 1], [x, y + 1]];
    const heights = corners.map(([i, j]) => grid[j][i] - level);
    const cuts = corners.flatMap((corner, i) => {
      const next = (i + 1) % 4;
      if (heights[i] >= 0 === heights[next] >= 0) return [];
      const t = heights[i] / (heights[i] - heights[next]);
      return [[lerp(corner[0], corners[next][0], t) / FINE, lerp(corner[1], corners[next][1], t) / FINE]];
    });
    for (let i = 0; i + 1 < cuts.length; i += 2) segments.push([cuts[i], cuts[i + 1]]);
  }
  segments.forEach((segment, i) => segment.forEach(end => ends.set(key(end), [...ends.get(key(end)) ?? [], i])));
  const used = new Set(), lines = [];
  segments.forEach((segment, start) => {
    if (used.has(start)) return;
    used.add(start);
    const line = [...segment];
    // Follow it one way to its end, then the other way from the start.
    for (let pass = 0; pass < 2; pass++, line.reverse()) {
      for (let next; (next = ends.get(key(line.at(-1))).find(i => !used.has(i))) !== undefined;) {
        used.add(next);
        line.push(segments[next][key(segments[next][0]) === key(line.at(-1)) ? 1 : 0]);
      }
    }
    lines.push(line);
  });
  return lines.filter(line => line.length > FINE / 3);
}

function prepare() {
  const surfaces = {};
  for (const name of ["observed", "value"]) {
    const grid = surfaceThrough(view()[name]);
    surfaces[name] = { grid, lines: LEVELS.flatMap(level => contour(grid, oddsOf(level)).map(line => ({ level, line }))) };
  }
  drawn = surfaces;
  members = Array.from({ length: 25 }, (_, i) => mixes(i).map(({ index, share }) => ({ share, index })));
}

// A surface as one height per mesh point. Across the rim it levels off smoothly.
function sheetOf(name) {
  const { grid } = drawn[name], out = new Float32Array(SHEET * SHEET);
  const extend = line => Array.from({ length: SHEET }, (_, k) => {
    const at = k - RIM, edge = at < 0 ? 0 : SIDE - 1, away = Math.abs(at - edge);
    if (at >= 0 && at < SIDE) return line[at];
    return line[edge] + (line[edge] - line[at < 0 ? 1 : SIDE - 2]) * 6 * (1 - Math.exp(-away / 6));
  });
  const rows = grid.map(extend);
  for (let i = 0; i < SHEET; i++) extend(rows.map(row => row[i])).forEach((height, j) => { out[j * SHEET + i] = height; });
  return out;
}
const mainSurface = () => state.surface === "value" ? "value" : "observed";

// How high the ground on screen is at a spot, held level beyond the edge.
function groundAt(speed, warriors) {
  const [i, j] = [speed, warriors].map(at => Math.min(SHEET - 1.001, Math.max(0, at * FINE + RIM)));
  const a = Math.floor(i), b = Math.floor(j), at = (x, y) => ground[(b + y) * SHEET + a + x];
  return lerp(lerp(at(0, 0), at(1, 0), i - a), lerp(at(0, 1), at(1, 1), i - a), j - b);
}

// Where a place in space goes on the drawing: x, y, how near it is, and how much smaller it looks.
function project(speed, warriors, z) {
  const { yaw, pitch, lift, scale, distance } = camera, x = speed - 2 - camera.x, y = warriors - 2 - camera.y, h = z - camera.z;
  const across = x * Math.cos(yaw) - y * Math.sin(yaw), along = x * Math.sin(yaw) + y * Math.cos(yaw);
  const near = -along * Math.cos(pitch) + h * Math.sin(pitch), w = 1 - lift * near / distance;
  const shrink = scale / Math.max(w, 0.05);
  return [SIZE / 2 + camera.right + across * shrink, SIZE / 2 + camera.down - (along * Math.sin(pitch) + h * Math.cos(pitch)) * shrink, near, w];
}
const heightAt = (speed, warriors) => groundAt(speed, warriors) * RISE * camera.lift;
const place = (speed, warriors) => project(speed, warriors, heightAt(speed, warriors)).slice(0, 2);
const zoom = () => camera.scale / STEP; // How big things on the ground are drawn.

// Whether a spot can be seen, or is off the drawing or behind a hill.
function visible(speed, warriors) {
  if (camera.lift < 0.5) return true;
  const start = heightAt(speed, warriors) + 0.05, [x, y, , w] = project(speed, warriors, start);
  if (w < 0.12 || Math.abs(x - SIZE / 2) > halfWidth || y < 0 || y > SIZE) return false;
  const eye = eyeAt(camera), to = [eye[0] - speed, eye[1] - warriors, eye[2] - start];
  for (let t = 0.02; t < 1; t += 0.02) {
    const s = speed + to[0] * t, m = warriors + to[1] * t;
    if (Math.min(s, m) < -RIM / FINE || Math.max(s, m) > 4 + RIM / FINE) break;
    if (heightAt(s, m) > start + to[2] * t) return false;
  }
  return true;
}
// The camera's own position, as speed, warriors and height.
function eyeAt({ yaw, pitch, distance, x, y, z }) {
  const back = distance * Math.cos(pitch);
  return [2 + x - back * Math.sin(yaw), 2 + y - back * Math.cos(yaw), z + distance * Math.sin(pitch)];
}

// How solid the color is: full where teams spend over 5% of their time, less than half below 0.05%.
const solid = share => 0.45 + 0.55 * Math.min(1, Math.max(0, (Math.log10(share + 1e-7) + 3.3) / 2));
function color(name) {
  const probe = document.createElement("canvas").getContext("2d", { willReadFrequently: true });
  probe.fillStyle = getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  probe.fillRect(0, 0, 1, 1);
  return [...probe.getImageData(0, 0, 1, 1).data].slice(0, 3);
}
let colors = null;
const sheet = document.createElement("canvas");
sheet.width = sheet.height = SHEET;
const terrain = makeTerrain($("#solid"), SHEET, RIM, FINE);
if (!terrain) {
  state.axes = "straight";
  camera = { ...CAMERAS.straight };
}
let dense = new Float32Array(SHEET * SHEET);
function spreadDensity() {
  const alpha = shares.map(solid);
  for (let row = 0; row < SHEET; row++) for (let column = 0; column < SHEET; column++) {
    const [i, j] = [column, row].map(at => Math.min(SIDE - 1, Math.max(0, at - RIM)));
    const s = Math.min(3, Math.floor(i / FINE)), m = Math.min(3, Math.floor(j / FINE)), u = i / FINE - s, v = j / FINE - m;
    const at = (a, b) => alpha[5 * (m + b) + s + a];
    dense[row * SHEET + column] = lerp(lerp(at(0, 0), at(1, 0), u), lerp(at(0, 1), at(1, 1), u), v);
  }
}

// A family is one mix of four workers. Each spot shows its families, which differ in who holds the
// speed. Families that teams spend more time as are bigger, but the rarest can still be read.
// Only upgraded workers are drawn. A team without upgrades has no picture.
const GAP = 0.05, STRETCH = 0.2;
const TILE = [124, 74], ROW = 35, ICON = [64, 40], DETAIL = 4; // The room for a family and for one icon, in icon units, and pixels in each.
const unitOf = share => 0.0024 + 0.0116 * Math.sqrt(share); // How wide an icon unit is on the ground.
const iconWidth = type => type === 1 ? 27 : 60;
const familyIcons = teams.map(team => team.map(workerType).filter(Boolean).sort());
// Every way to set out a family's icons in one or two rows: where the middle of each one is.
const orders = list => list.length < 2 ? [list] : [...new Set(list)].flatMap(first => {
  const rest = [...list];
  rest.splice(rest.indexOf(first), 1);
  return orders(rest).map(order => [first, ...order]);
});
const familyLayouts = familyIcons.map(icons => orders(icons).flatMap(order => {
  const splits = [[], [1], [1, 2], [1, 2], [2]][order.length], out = [];
  if (order.length === 1 || order.length === 2) splits.push(order.length);
  for (const split of new Set(splits)) {
    const rows = [order.slice(0, split), order.slice(split)].filter(row => row.length);
    const widths = rows.map(row => row.reduce((sum, type) => sum + iconWidth(type), 0)), width = Math.max(...widths), height = ROW * rows.length;
    for (const lean of widths[0] === widths.at(-1) ? [0] : [0, -1, 1]) {
      const spots = rows.flatMap((row, r) => {
        let left = -widths[r] / 2 + lean * (width - widths[r]) / 2;
        return row.map(type => [type, (left += iconWidth(type)) - iconWidth(type) / 2, height / 2 - ROW * (r + 0.5)]);
      });
      // Icons in the order of familyIcons, so that each can slide from one layout to the next.
      out.push({ spots: spots.sort((a, b) => a[0] - b[0]), size: width + height });
    }
  }
  return out;
}));
const familyWidths = teams.map(() => 0), familyHeights = teams.map(() => 0);
let poses = null, posing = false; // How each family is set out now, and whether an icon is still on its way.
// The icons are set out like the axes: warriors toward theirs, speed toward its own, and speed
// warriors, which are both, furthest out. So the layout depends on where the map is turned.
function poseFamilies(fresh) {
  const speed = [Math.cos(camera.yaw), Math.sin(camera.yaw)], warrior = [-speed[1], speed[0]];
  const toward = [null, speed, warrior, [speed[0] + warrior[0], speed[1] + warrior[1]]];
  const fits = ({ spots, size }) => {
    let sum = 0, pairs = 0;
    spots.forEach(([type, x, y], i) => spots.slice(i + 1).forEach(([other, u, v]) => {
      if (type === other) return;
      const want = [toward[other][0] - toward[type][0], toward[other][1] - toward[type][1]];
      sum += (want[0] * (u - x) + want[1] * (v - y)) / Math.hypot(...want) / Math.hypot(u - x, v - y);
      pairs++;
    }));
    return sum / (pairs || 1) - 0.012 * size; // Small layouts let the icons be bigger.
  };
  if (fresh) poses = null;
  posing = false;
  poses = familyLayouts.map((layouts, family) => {
    const old = poses?.[family], scores = layouts.map(fits);
    let best = scores.indexOf(Math.max(...scores));
    // Not back and forth between two that are about as good.
    if (old && scores[best] < scores[old.best] + 0.08) best = old.best;
    const goal = layouts[best]?.spots ?? [];
    const spots = goal.map(([type, x, y], i) => {
      const from = old?.spots[i] ?? [type, x, y], near = Math.hypot(x - from[1], y - from[2]) < 0.5;
      if (!near) posing = true;
      return near ? [type, x, y] : [type, lerp(from[1], x, 0.25), lerp(from[2], y, 0.25)];
    });
    // Around the middle of the picture, whatever its icons are doing.
    const range = (axis, half) => spots.length ? [Math.min(...spots.map(spot => spot[axis] - half(spot[0]))), Math.max(...spots.map(spot => spot[axis] + half(spot[0])))] : [0, 0];
    const [left, right] = range(1, type => iconWidth(type) / 2), [bottom, top] = range(2, () => ROW / 2);
    familyWidths[family] = right - left;
    familyHeights[family] = spots.length ? top - bottom + 4 : 0;
    return { best, spots, icons: spots.map(([type, x, y]) => [type, x - (left + right) / 2, y - (bottom + top) / 2]) };
  });
}

// One picture with the three icons side by side. Each has a dark outline, so that it shows on any ground.
let inkReady = false;
async function drawIcons() {
  const picture = document.createElement("canvas"), context = picture.getContext("2d"), [width, height] = ICON.map(size => size * DETAIL);
  [picture.width, picture.height] = [3 * width, height];
  const style = "<style>.bolt{fill:#ffd92e}.none{fill:none;stroke:#f1efe6;stroke-width:4.5}.ink0{fill:#0f0f0f}.ink1{fill:#8a8a8a}.ink2{fill:#c8c8c8}.ink3{fill:#e4e4e4}.ink4{fill:#fff}</style>";
  let symbols = "";
  for (const type of [1, 2, 3]) {
    const image = new Image();
    image.src = "data:image/svg+xml," + encodeURIComponent(`<svg xmlns="http://www.w3.org/2000/svg" width="${width}" height="${height}" viewBox="4 -10 ${ICON.join(" ")}">${style}${SHAPES[type]}</svg>`);
    await image.decode();
    const cell = Object.assign(document.createElement("canvas"), { width, height }), draw = cell.getContext("2d");
    for (let turn = 0; turn < 24; turn++) draw.drawImage(image, 1.3 * DETAIL * Math.cos(turn * Math.PI / 12), 1.3 * DETAIL * Math.sin(turn * Math.PI / 12));
    draw.globalCompositeOperation = "source-in";
    draw.fillStyle = "#141414";
    draw.fillRect(0, 0, width, height);
    draw.globalCompositeOperation = "source-over";
    draw.drawImage(image, 0, 0);
    context.drawImage(cell, (type - 1) * width, 0);
    symbols += `<symbol id="icon${type}" viewBox="0 0 ${width} ${height}"><image width="${width}" height="${height}" href="${cell.toDataURL()}"/></symbol>`;
  }
  document.body.insertAdjacentHTML("beforeend", `<svg width="0" height="0" class="icons" aria-hidden="true">${symbols}</svg>`);
  terrain?.dress(picture);
  inkReady = true;
  redraw();
}

let members = []; // For each spot, its families, most common first.
// How high each family belongs on the ground: at its own win chance. With too few examples, at its spot.
const aimsOf = () => formations.map((_, index) => {
  const own = familyChance(index);
  return own === null ? view()[mainSurface()][pointOf(index)] : oddsOf(own);
});
let aims = null; // Those heights on screen, which glide along with the ground.
const REACH = 0.5; // How far from its spot a family may go.
let stands = null, moving = 0; // Where each family is, and how far the last drawing moved one.
// Each family sits where the ground is as high as its own win chance, as near its spot as it can
// without covering another. So of two families at a spot, the better one is further uphill.
// What covers what depends on where the camera is, so they slide a little as the map turns.
function layFamilies() {
  poseFamilies(!stands);
  // In 3D they are drawn longer, like markings on a road, because the ground is seen from low down.
  const stretch = 1 + STRETCH * camera.lift, cos = Math.cos(camera.yaw), sin = Math.sin(camera.yaw);
  // The room a number takes on the ground, across and down.
  const digits = (phone.matches ? 28 : 19) / camera.scale, below = (phone.matches ? 26 : 16) / camera.scale / lerp(1, Math.sin(camera.pitch), camera.lift);
  const spots = members.map((families, i) => {
    const shown = families.map(({ index, share }) => ({ index, share: share * shares[i], unit: unitOf(share * shares[i]) }));
    const heights = shown.map(({ unit, index }) => familyWidths[index] && unit * familyHeights[index]);
    // Families too big for their spot shrink together.
    const total = shown.reduce((sum, { unit, index }) => sum + unit * familyWidths[index], 0) + GAP * (shown.length - 1), fit = Math.min(1, 0.98 / total, 0.56 / Math.max(...heights));
    return shown.map(({ index, share, unit }, n) => ({
      index, home: [i % 5, Math.floor(i / 5)], at: [...stands?.[index] ?? [i % 5, Math.floor(i / 5)]], stretch,
      half: familyWidths[index] && unit * TILE[0] / 2 * fit, tall: heights[n] * fit * stretch,
      wide: Math.max(digits, unit * familyWidths[index] * fit) + GAP / 2, high: heights[n] * fit * stretch + below + GAP / 2,
      // Faint where nobody has it.
      strength: 0.35 + 0.65 * Math.min(1, share / 1e-4),
    }));
  });
  const all = spots.flat(), move = (family, across, up) => { family.at[0] += across * cos + up * sin; family.at[1] += up * cos - across * sin; };
  const slopeAt = ([s, m], d = 0.06) => [(groundAt(s + d, m) - groundAt(s - d, m)) / (2 * d), (groundAt(s, m + d) - groundAt(s, m - d)) / (2 * d)];
  for (let round = 0; round < (stands ? 10 : 120); round++) {
    for (const family of all) {
      const { at, home, index } = family, slope = family.slope = slopeAt(at), steep = slope[0] ** 2 + slope[1] ** 2 + 0.01;
      if (round % 10 > 5) continue; // Every so often, only keep them apart.
      const climb = Math.max(-0.1, Math.min(0.1, 0.5 * (aims[index] - groundAt(...at)) / Math.sqrt(steep))) / Math.sqrt(steep);
      // Up or down to its height, and along the contour back toward its spot.
      const away = [home[0] - at[0], home[1] - at[1]], uphill = (away[0] * slope[0] + away[1] * slope[1]) / steep;
      for (const axis of [0, 1]) at[axis] += climb * slope[axis] + 0.08 * (away[axis] - uphill * slope[axis]);
      const gone = Math.hypot(at[0] - home[0], at[1] - home[1]);
      if (gone > REACH) for (const axis of [0, 1]) at[axis] = home[axis] + (at[axis] - home[axis]) * REACH / gone;
    }
    all.forEach((a, n) => {
      for (const b of all.slice(n + 1)) {
        const ds = b.at[0] - a.at[0], dm = b.at[1] - a.at[1];
        if (Math.abs(ds) + Math.abs(dm) > 1.6) continue;
        const across = ds * cos - dm * sin, up = ds * sin + dm * cos + (a.high - b.high - a.tall + b.tall) / 2;
        const x = (a.wide + b.wide) / 2 - Math.abs(across), y = (a.high + b.high) / 2 - Math.abs(up);
        if (x <= 0 || y <= 0) continue;
        // Part them sideways or lengthways, whichever is shorter and changes their height less.
        const g = [a.slope[0] + b.slope[0], a.slope[1] + b.slope[1]], steep = Math.hypot(...g) + 0.05;
        const sideways = x * (0.4 + Math.abs(g[0] * cos - g[1] * sin) / steep) < y * (0.4 + Math.abs(g[0] * sin + g[1] * cos) / steep);
        const by = sideways ? [x * (across < 0 ? -1 : 1), 0] : [0, y * (up < 0 ? -1 : 1)];
        // The rarer one gives way more.
        const give = a.half / (a.half + b.half || 1);
        move(b, by[0] * give, by[1] * give);
        move(a, by[0] * (give - 1), by[1] * (give - 1));
      }
    });
  }
  moving = 0;
  for (const { index, at } of all) if (stands) {
    const [s, m] = stands[index], gone = Math.hypot(at[0] - s, at[1] - m), slow = Math.min(1, 0.05 / gone);
    if (slow < 1) [at[0], at[1]] = [lerp(s, at[0], slow), lerp(m, at[1], slow)];
    moving = Math.max(moving, Math.min(gone, 0.05));
  }
  if (posing) moving = Math.max(moving, 0.01);
  stands = Object.fromEntries(all.map(({ index, at }) => [index, at]));
  return spots.map(families => ({
    families: families.map(({ at, home, ...family }) => {
      const ds = at[0] - home[0], dm = at[1] - home[1];
      return { ...family, x: ds * cos - dm * sin, y: ds * sin + dm * cos };
    }),
  }));
}
let laid = [], teamNumbers = []; // The families on screen, and the numbers under them.
// A place near a spot, across and up as the viewer sees it, as speed and warriors.
const beside = (s, m, across, up) => [s + across * Math.cos(camera.yaw) + up * Math.sin(camera.yaw), m - across * Math.sin(camera.yaw) + up * Math.cos(camera.yaw)];
// While a family is read, the others step back, except where it can go next.
function fade(index) {
  if (picked === null) return state.flow ? 0.35 : 1;
  return index === picked || index === peeked || changes().some(({ to, value }) => to === index && value !== null) ? 1 : 0.25;
}
function ink() {
  const families = new Float32Array(75), frames = new Float32Array(300);
  if (inkReady) laid.forEach(({ families: shown }, i) => shown.forEach(({ index, x, y, half, strength }, n) => {
    families[3 * i + n] = index;
    if (half) frames.set([x, y, half, fade(index) * strength * Math.max(0, 1.5 * camera.lift - 0.5)], 4 * (3 * i + n));
  }));
  const icons = new Float32Array(4 * 4 * teams.length); // For each family, up to four of: across, up, which icon, 1.
  poses.forEach((pose, family) => pose.icons.forEach(([type, x, y], n) => icons.set([x, y, type - 1, 1], 4 * (4 * family + n))));
  return { families, frames, icons, tile: [...TILE, ...ICON], facing: camera.yaw, shape: TILE[1] / TILE[0] * (1 + STRETCH * camera.lift) };
}
// Where a family's picture is on the drawing: its middle, width and height.
const pointOf = index => 5 * (formations[index][2] + formations[index][3]) + formations[index][1] + formations[index][3];
function boxOf(index) {
  const i = pointOf(index), { x, y, half, stretch } = laid[i].families.find(family => family.index === index);
  const wide = half / TILE[0] * familyWidths[index], high = half / TILE[0] * familyHeights[index] * stretch;
  // It lies on the ground, so a slope toward the viewer makes it look taller.
  const spots = [[-1, -1], [-1, 1], [1, -1], [1, 1], [0, 0]].map(([across, up]) => place(...beside(i % 5, Math.floor(i / 5), x + across * wide, y + up * high)));
  const [left, top] = [0, 1].map(axis => Math.min(...spots.map(spot => spot[axis]))), [right, bottom] = [0, 1].map(axis => Math.max(...spots.map(spot => spot[axis])));
  return [(left + right) / 2, (top + bottom) / 2, right - left, bottom - top];
}
// The circle around a family and its number, clear of both: its middle and radius.
const phone = matchMedia("(max-width: 600px)");
function ringOf(index) {
  const [u, v, wide, high] = boxOf(index), [p, q] = teamNumbers[pointOf(index)].find(number => number.index === index).at, [w, h] = phone.matches ? [16, 11] : [10, 7];
  const left = Math.min(u - wide / 2, p - w), right = Math.max(u + wide / 2, p + w), top = Math.min(v - high / 2, q - h), bottom = Math.max(v + high / 2, q + h);
  return [(left + right) / 2, (top + bottom) / 2, Math.max(15, Math.hypot(right - left, bottom - top) / 2 + (phone.matches ? 5 : 4))];
}
// The same families for the flat views.
function familiesFlat(i) {
  const strong = Math.max(0, 1 - 3 * camera.lift);
  return laid[i].families.filter(({ half }) => half).map(({ index, x, y, half, stretch, strength }) => {
    const [u, v] = place(...beside(i % 5, Math.floor(i / 5), x, y)), unit = 2 * half * camera.scale / TILE[0], [w, h] = [unit * ICON[0], unit * ICON[1] * stretch];
    return `<g class="team" data-family="${index}" opacity="${fade(index)}"><g opacity="${(strength * strong).toFixed(2)}">` + poses[index].icons.map(([type, across, up]) =>
      `<use href="#icon${type}" x="${(u + across * unit - w / 2).toFixed(1)}" y="${(v - up * unit * stretch - h / 2).toFixed(1)}" width="${w.toFixed(1)}" height="${h.toFixed(1)}"/>`).join("") + "</g></g>";
  }).join("");
}

// How often a family wins, or what its workers alone are worth, as a win chance.
function familyChance(index) {
  if (mainSurface() === "observed") return cohorts[state.cohort].samples.unique[state.map][index][1] >= 100 ? 100 * WIN_RATES.rates[`${state.cohort} ${state.map}`][index] : null;
  const height = view().families[index];
  return height === null ? null : chance(height);
}
// Every family has its number under it. Small families get small numbers.
function numbersAt(i) {
  const s = i % 5, m = Math.floor(i / 5), { families } = laid[i];
  const largest = Math.max(...families.map(({ half }) => half));
  return families.map(({ index, x, y, half, tall, strength }) => {
    const [u, v] = place(...beside(s, m, x, y - tall / 2));
    return { index, at: [u, half ? v + 8 : v], value: familyChance(index), small: half < 0.6 * largest, strength };
  });
}

let stale = true; // The ground or the shares changed since the terrain was last sent to the graphics card.
function drawColor() {
  colors ??= { mid: color("--mid"), above: color("--above"), below: color("--below"), ink: color("--ink"), wire: color("--value") };
  const lifted = camera.lift > 0 && terrain;
  canvas.hidden = Boolean(lifted);
  $("#solid").hidden = !lifted;
  if (stale) spreadDensity();
  if (lifted) {
    if (stale) {
      terrain.set(0, ground, dense);
      terrain.set(1, sheetOf("value"), dense);
    }
    stale = false;
    terrain.draw({ full: FULL_COLOR, camera, rise: RISE, base: BASE, colors: { ...colors, stroke: state.surface === "value" ? colors.wire : colors.ink }, ghost: state.surface === "both", ...ink() });
    return;
  }
  const paint = sheet.getContext("2d"), image = paint.createImageData(SHEET, SHEET);
  for (let row = 0; row < SHEET; row++) for (let column = 0; column < SHEET; column++) {
    const from = (SHEET - 1 - row) * SHEET + column, height = ground[from], strength = Math.min(1, Math.abs(chance(height) - 50) / FULL_COLOR);
    const to = height > 0 ? colors.above : colors.below, spot = 4 * (row * SHEET + column);
    for (let c = 0; c < 3; c++) image.data[spot + c] = lerp(colors.mid[c], to[c], strength);
    image.data[spot + 3] = 255 * dense[from];
  }
  paint.putImageData(image, 0, 0);
  const density = devicePixelRatio || 1, width = Math.round($("#stage").clientWidth * density);
  if (canvas.width !== width) canvas.width = canvas.height = width;
  const context = canvas.getContext("2d"), unit = width / SIZE;
  context.setTransform(1, 0, 0, 1, 0, 0);
  context.clearRect(0, 0, width, width);
  const rim = (RIM + 0.5) / FINE;
  const [left, top] = place(-rim, 4 + rim), right = place(4 + rim, 4 + rim), bottom = place(-rim, -rim);
  context.setTransform(unit * (right[0] - left) / SHEET, unit * (right[1] - top) / SHEET, unit * (bottom[0] - left) / SHEET, unit * (bottom[1] - top) / SHEET, unit * left, unit * top);
  context.imageSmoothingEnabled = true;
  context.imageSmoothingQuality = "high";
  context.drawImage(sheet, 0, 0);
}

const text = (x, y, content, extra = "") => `<text x="${x.toFixed(1)}" y="${y.toFixed(1)}" ${extra}>${content}</text>`;

function axes() {
  const turn = Math.min(1, Math.abs(camera.yaw) / (Math.PI / 4)), flat = Math.max(0, 1 - 3 * camera.lift);
  const straight = Math.max(0, 1 - 2 * turn) * flat, diamond = Math.max(0, 2 * turn - 1) * flat;
  let out = "";
  if (straight) {
    out += `<g opacity="${straight}">`;
    for (let i = 0; i <= 4; i++) {
      const [x, y] = place(i, 0), [u, v] = place(0, i);
      out += text(x - 9, y + 74, i) + placed(GLYPHS[1], x + 1, y + 63, 13, 21) + text(u - 85, v, i, 'class="end"') + placed(GLYPHS[2], u - 80, v - 10, 32, 20);
    }
    const [x, y] = place(2, 0), [u, v] = place(0, 2);
    out += text(x, y + 98, "Workers with speed →", 'class="title"') + text(u - 114, v, "Warriors →", `class="title" transform="rotate(-90 ${u - 114} ${v})"`) + "</g>";
  }
  if (diamond) {
    out += `<g opacity="${diamond}">`;
    const [left] = place(0, 0), [right] = place(4, 4), bottom = SIZE - 42;
    for (let i = 0; i <= 8; i++) out += text(lerp(left, right, i / 8), bottom, i);
    out += text(SIZE / 2, bottom + 25, "Total upgrades →", 'class="title"');
    out += text(8, 40, "↑ More warriors", 'class="title side"') + text(8, SIZE - 86, "↓ More speed", 'class="title side"') + "</g>";
  }
  if (camera.lift > 0.7) {
    // Along the two edges nearest the camera, at the floor. They keep their distance on screen, however far in
    // the view is zoomed. Where that is off the drawing, a label slides in, up to the edge of the ground.
    const nearer = (a, b) => project(...a, BASE)[2] > project(...b, BASE)[2];
    const front = nearer([2, 0], [2, 4]), side = nearer([0, 2], [4, 2]);
    const step = CAMERAS.solid.scale / camera.scale, taken = [], big = phone.matches; // Text is bigger on a phone.
    const pictures = formations.map((_, index) => index).filter(index => seen[pointOf(index)]).map(boxOf).filter(box => box[3]);
    const stand = (spot, by, wide, high) => {
      const at = t => {
        const [s, m] = spot(-0.5 - by * step * Math.max(0, 1 - t));
        return project(s, m, t < 1 ? BASE : lerp(BASE, heightAt(Math.min(4, Math.max(0, s)), Math.min(4, Math.max(0, m))), t - 1));
      };
      const shows = ([x, y]) => Math.abs(x - SIZE / 2) < halfWidth - wide / 2 - 3 && y > high / 2 + 3 && y < SIZE - high / 2 - 3;
      const clear = ([x, y]) => ![...taken, ...pictures].some(([u, v, w, h]) => Math.abs(x - u) < (wide + w) / 2 && Math.abs(y - v) < (high + h) / 2);
      for (let t = 0; t <= 2; t += 0.1) {
        if (!shows(at(t)) || (t > 0 && !clear(at(t)))) continue;
        let out = Math.max(0, t - 0.1), good = t;
        for (let n = 0; t && n < 6; n++) { const middle = (out + good) / 2; if (shows(at(middle)) && clear(at(middle))) good = middle; else out = middle; }
        const [x, y] = at(good);
        taken.push([x, y, wide, high]);
        return [x, y];
      }
      return null;
    };
    const across = i => t => [i, front ? t : 4 - t], along = i => t => [side ? t : 4 - t, i];
    for (let i = 0; i <= 4; i++) {
      const speed = stand(across(i), 0.2, big ? 40 : 32, big ? 32 : 24), warriors = stand(along(i), 0.25, big ? 66 : 58, big ? 32 : 24);
      if (speed) out += text(speed[0] - 8, speed[1], i, 'class="tick"') + placed(GLYPHS[1], speed[0] + 2, speed[1] - 11, 13, 21);
      if (warriors) out += text(warriors[0] - 16, warriors[1], i, 'class="end tick"') + placed(GLYPHS[2], warriors[0] - 12, warriors[1] - 10, 32, 20);
    }
    for (const [name, line, wide] of [["Speed", across, big ? 80 : 50], ["Warriors", along, big ? 116 : 70]]) {
      const spot = stand(line(2), 0.85, wide, big ? 34 : 22);
      if (spot) out += text(...spot, name, 'class="title tick"');
    }
  }
  return out;
}

// Whether the points around a spot have enough games behind them.
function backed(known, [speed, warriors]) {
  const s = Math.min(3, Math.floor(speed)), m = Math.min(3, Math.floor(warriors)), u = speed - s, v = warriors - m;
  const at = (a, b) => known[5 * (m + b) + s + a];
  return lerp(lerp(at(0, 0), at(1, 0), u), lerp(at(0, 1), at(1, 1), u), v) > 0.5;
}

function draw() {
  if (still) stands = null;
  laid = layFamilies();
  drawColor();
  const data = view(), solidity = camera.lift;
  const names = state.surface === "both" ? ["observed", "value"] : [state.surface];
  let lines = "", levels = "";
  seen = Array.from({ length: 25 }, (_, i) => visible(i % 5, Math.floor(i / 5)));
  const taken = [], known = data[KNOWN[mainSurface()]];
  teamNumbers = laid.map((_, i) => numbersAt(i));
  const pictures = formations.map((_, index) => index).filter(index => seen[pointOf(index)]).map(boxOf);
  const room = phone.matches ? [38, 22] : [28, 14]; // Between a number's middle and a label's.
  for (const name of names) for (const { level, line } of drawn[name].lines) {
    const enough = data[KNOWN[name]];
    const kind = `${name === "value" ? " value" : ""}${name === "value" && state.surface === "both" ? " dashed" : ""}${level === 50 ? " even" : ""}`;
    const spots = line.map(([s, m]) => place(s, m));
    const sure = line.map(spot => backed(enough, spot));
    // On the terrain, contours are part of the ground.
    for (let from = solidity > 0 ? Infinity : 0, to; from < line.length - 1; from = to) {
      for (to = from + 1; to < line.length - 1 && sure[to] === sure[from]; to++);
      lines += `<path class="contour${kind}${sure[from] ? "" : " guess"}" d="M${spots.slice(from, to + 1).map(([x, y]) => `${x.toFixed(1)} ${y.toFixed(1)}`).join("L")}"/>`;
    }
    if (!sure.includes(true) || (solidity > 0 && name === "value" && state.surface === "both")) continue;
    // The label goes where it is clear of the points and of other labels.
    let best = null;
    line.forEach(([s, m], i) => {
      if (!sure[i] || (solidity > 0 && (i % 6 || !visible(s, m)))) return;
      const [x, y] = spots[i];
      if (teamNumbers.some((labels, at) => seen[at] && labels.some(label => Math.abs(label.at[0] - x) < room[0] && Math.abs(label.at[1] - y) < room[1]))) return;
      const crowd = Math.min(Math.hypot(s - Math.round(s), m - Math.round(m)) * 100, 52) + Math.min(...taken.map(spot => Math.hypot(spot[0] - x, spot[1] - y)), 90);
      const edge = Math.min(s, m, 4 - s, 4 - m) < 0.12 ? 40 : 0;
      if (pictures.some(([u, v, wide, high]) => wide && Math.abs(u - x) < wide / 2 + room[0] / 2 && Math.abs(v - y) < high / 2 + room[1] / 2)) return;
      if (!best || crowd - edge > best.score) best = { score: crowd - edge, x, y };
    });
    if (!best) continue;
    taken.push([best.x, best.y]);
    levels += text(best.x, best.y, level + "%", `class="level${kind.replace(" even", "")}"`);
  }

  let bubbles = "", numbers = "", spots = "", arrows = "";
  // Far spots first, so near ones are on top.
  const order = [...seen.keys()].sort((a, b) => project(a % 5, Math.floor(a / 5), 0)[2] - project(b % 5, Math.floor(b / 5), 0)[2]);
  for (const i of solidity > 0 ? order : seen.keys()) {
    const s = i % 5, m = Math.floor(i / 5), [x, y] = place(s, m);
    if (!seen[i]) continue;
    if (solidity < 0.34) bubbles += familiesFlat(i);
    for (const { index, at, value, small, strength } of teamNumbers[i]) {
      numbers += `<g opacity="${strength.toFixed(2)}">` + text(...at, value === null ? "–" : value.toFixed(0), `data-family="${index}" class="win${small ? " small" : ""}${value === null ? " thin" : ""}"`) + "</g>";
      const [u, v, around] = ringOf(index);
      spots += `<circle class="spot${index === picked ? " on" : ""}" data-family="${index}" tabindex="0" role="button" aria-pressed="${held && index === picked}" aria-label="${describeFamily(index)}: ${value === null ? "too few examples" : value.toFixed(1) + "%"}" cx="${u.toFixed(1)}" cy="${v.toFixed(1)}" r="${around.toFixed(1)}"/>`;
    }
    if (state.flow && known[i]) {
      const [ds, dm] = data.flow[i], length = Math.hypot(ds, dm);
      if (length < 0.04) continue;
      const from = 17, reach = from + 16 + 46 * length, [u, v] = place(s + ds / length, m + dm / length), unit = Math.hypot(u - x, v - y);
      const a = (u - x) / unit, b = (v - y) / unit, tip = [x + a * reach, y + b * reach], fade = Math.max(0.3, solid(shares[i]));
      arrows += `<g opacity="${fade.toFixed(2)}"><path class="arrow" d="M${x + a * from} ${y + b * from}L${tip[0] - a * 8} ${tip[1] - b * 8}"/><path class="arrowhead" d="M${tip[0]} ${tip[1]}L${tip[0] - a * 12 - b * 6} ${tip[1] - b * 12 + a * 6}L${tip[0] - a * 12 + b * 6} ${tip[1] - b * 12 - a * 6}z"/></g>`;
    }
  }
  svg.innerHTML = lines + bubbles + axes() + levels + arrows + numbers + '<g id="changes"></g>' + spots;
  drawChanges();
}

// The formations at a spot, commonest first. They differ in how many warriors hold the speed.
function mixes(point) {
  const counts = cohorts[state.cohort].samples.naive[state.map].map(row => row[1]);
  const here = formations.map((_, i) => i).filter(i => formations[i][1] + formations[i][3] === point % 5 && formations[i][2] + formations[i][3] === Math.floor(point / 5));
  const total = here.reduce((sum, i) => sum + counts[i], 0);
  return here.map(i => ({ index: i, share: total ? counts[i] / total : 0, wins: 100 * WIN_RATES.rates[`${state.cohort} ${state.map}`][i], enough: cohorts[state.cohort].samples.unique[state.map][i][1] >= 100 }))
    .sort((a, b) => b.share - a.share);
}

// Every upgrade and death of the family being read: the family it leads to, its icon, and what it
// does to win chance. An upgrade also spends a berry.
// Each kind of upgrade has its color from the periodic table, and so do deaths, with dashed lines.
const STEPS = [
  { name: "Drone to speed drone", icon: GLYPHS[1], color: "--c1", from: 0, into: 1, upgrade: true },
  { name: "Drone to warrior", icon: GLYPHS[2], color: "--c3", from: 0, into: 2, upgrade: true },
  { name: "Speed drone to speed warrior", icon: GLYPHS[3], color: "--c2", from: 1, into: 3, upgrade: true },
  { name: "Speed drone dies", icon: DEATHS[1], color: "--c1", from: 1, into: 0 },
  { name: "Warrior dies", icon: DEATHS[2], color: "--c3", from: 2, into: 0 },
  { name: "Speed warrior dies", icon: DEATHS[3], color: "--c2", from: 3, into: 0 },
];
function changes(index = picked) {
  const rates = WIN_RATES.rates[`${state.cohort} ${state.map}`], samples = cohorts[state.cohort].samples.unique[state.map], heights = view().families;
  return STEPS.filter(({ from }) => formations[index][from]).map(step => {
    const after = formations[index].map((n, type) => n - (type === step.from) + (type === step.into));
    const to = formations.findIndex(formation => formation.every((n, type) => n === after[type]));
    return {
      ...step, to,
      wins: samples[to][1] >= 100 ? 100 * rates[to] : null, // How often teams win with the lineup it leads to.
      value: heights[index] === null || heights[to] === null ? null : chance(heights[to] - (step.upgrade ? LANDSCAPE.berry : 0)) - chance(heights[index]),
    };
  });
}

// Around the family being read, each upgrade and death takes over the number of the family it leads to.
// Labels sit under their families, unless those are too close together on screen. Then they move apart,
// and off the family being read.
function spread(labels, wide, tall, gap, [x, y], around, pictures) {
  const push = (a, b, width, height, share) => {
    const dx = b[0] - a[0], dy = b[1] - a[1], across = width - Math.abs(dx), down = height - Math.abs(dy);
    if (across <= 0 || down <= 0) return;
    const [axis, by] = across < down ? [0, across * (dx < 0 ? -1 : 1)] : [1, down * (dy < 0 ? -1 : 1)];
    b[axis] += by * share;
    a[axis] -= by * (1 - share);
  };
  for (let round = 0; round < 150; round++) {
    labels.forEach((label, i) => {
      for (const other of labels.slice(i + 1)) push(label, other, wide + 3, tall + 3, 0.5);
      for (const [u, v, width, height] of pictures) if (height) push([u, v], label, (wide + width) / 2, (tall + height) / 2 + gap, 1);
      push([x, y], label, wide / 2 + around, tall / 2 + around, 1);
      label[0] = Math.min(SIZE / 2 + halfWidth - wide / 2 - 4, Math.max(SIZE / 2 - halfWidth + wide / 2 + 4, label[0]));
      label[1] = Math.max(tall / 2 + 2, label[1]);
    });
  }
  return labels;
}
function drawChanges() {
  const layer = svg.querySelector("#changes");
  svg.classList.toggle("active", active !== null);
  if (active === null) {
    for (const node of svg.querySelectorAll("text.win")) node.classList.remove("near", "covered");
    layer.innerHTML = "";
    return;
  }
  const below = phone.matches ? 26 : 16; // Room for a number under a picture.
  const small = svg.clientWidth < 480, tall = small ? 34 : 24, wide = small ? 106 : 74, gap = small ? 9 : 5; // The gap is between a picture and its label.
  const [x, y, start] = ringOf(picked);
  const shown = seen[active] ? changes().filter(({ value, to }) => value !== null && seen[pointOf(to)]) : [];
  // A label goes on the far side of its family: above it, or below it in place of its number.
  const boxes = shown.map(({ to }) => boxOf(to)), above = boxes.map(([, v]) => v < y - 45);
  const labels = spread(shown.map(({ to }, i) => above[i] && boxes[i][3] ? [boxes[i][0], boxes[i][1] - boxes[i][3] / 2 - tall / 2 - gap] : [...teamNumbers[pointOf(to)].find(({ index }) => index === to).at]), wide, tall, gap, [x, y], start - 2, boxes);
  layer.innerHTML = shown.map(({ icon, color, upgrade, value }, i) => {
    const [u, v] = labels[i];
    const box = icon.match(/viewBox="\S+ \S+ (\S+) (\S+)"/).slice(1).map(Number), high = tall - 6, across = high * box[0] / box[1];
    const left = u - wide / 2;
    // The arrow points at the family and stops short of it, its number and the label.
    const [p, q, broad, deep] = boxes[i], under = above[i] && deep ? below : 0;
    const aim = deep ? [p, q + under / 2] : [u, v], length = Math.hypot(aim[0] - x, aim[1] - y), a = (aim[0] - x) / length, b = (aim[1] - y) / length;
    const enters = (cx, cy, w, h) => {
      const sides = [[cx - x, w, a || 1e-9], [cy - y, h, b || 1e-9]].map(([away, size, by]) => [(away - size / 2) / by, (away + size / 2) / by].sort((from, to) => from - to));
      const near = Math.max(sides[0][0], sides[1][0]), far = Math.min(sides[0][1], sides[1][1]);
      return near < far && far > 0 ? near : Infinity;
    };
    const reach = Math.min(length, enters(u, v, wide, tall), enters(p, q + under / 2, broad, deep + under)) - 5, end = [x + a * reach, y + b * reach];
    const arrow = reach < start + 20 ? "" : `<path d="M${x + a * start} ${y + b * start}L${end[0] - a * 8} ${end[1] - b * 8}"/>` +
      `<path class="tip" d="M${end[0]} ${end[1]}l${-a * 11 - b * 6} ${-b * 11 + a * 6}l${b * 12} ${-a * 12}z"/>`;
    return `<g class="${upgrade ? "gain" : "loss"}" style="--link:var(${color})">${arrow}` +
      `<rect x="${left}" y="${v - tall / 2}" width="${wide}" height="${tall}" rx="${tall / 2}"/>` +
      placed(icon, left + wide * (small ? 0.24 : 0.27) - across / 2, v - high / 2, across, high) + `<text x="${left + wide * (small ? 0.72 : 0.7)}" y="${v + 1}">${signed(value)}</text></g>`;
  }).join("");
  const covered = shown.filter((_, i) => !above[i] || !boxes[i][3]).map(({ to }) => to);
  for (const node of svg.querySelectorAll("text.win")) {
    const index = Number(node.dataset.family);
    node.classList.toggle("near", index === picked);
    node.classList.toggle("covered", covered.includes(index));
  }
}

// How usual a spot is, on the periodic table's dial. Here it is a share of time.
const RARITY = [[0.05, "Typical"], [0.02, "Common"], [0.005, "Uncommon"], [0.001, "Rare"], [0.0001, "Very rare"]];
const DIAL_START = 0.2;
const onDial = (at, radius) => `${60 - radius * Math.cos(Math.PI * at)} ${58 - radius * Math.sin(Math.PI * at)}`;
function dialHtml(share) {
  const found = RARITY.findIndex(([end]) => share >= end), band = found < 0 ? RARITY.length - 1 : found;
  const high = band ? RARITY[band - 1][0] : DIAL_START, low = RARITY[band][0];
  const within = share ? Math.min(1, Math.max(0, Math.log(high / share) / Math.log(high / low))) : 1;
  const needle = (band + 0.06 + 0.88 * within) / RARITY.length;
  const odds = share > 1e-5 ? `1 in ${Math.round(1 / share).toLocaleString()}` : "Never seen";
  const wedges = RARITY.map((_, i) => {
    const from = (i + 0.03) / RARITY.length, to = (i + 0.97) / RARITY.length;
    return `<path class="band${i}${i === band ? " on" : ""}" d="M${onDial(from, 54)}A54 54 0 0 1 ${onDial(to, 54)}L${onDial(to, 32)}A32 32 0 0 0 ${onDial(from, 32)}z"/>`;
  }).join("");
  return `<svg class="dial" viewBox="0 0 120 97" role="img" aria-label="${RARITY[band][1]}: ${odds}">${wedges}` +
    `<path class="needle" d="M${onDial(needle, 48)}L${onDial(needle + 0.5, 4)}L${onDial(needle - 0.5, 4)}z"/><circle class="needle" cx="60" cy="58" r="5"/>` +
    `<text x="60" y="77" class="name">${RARITY[band][1]}</text><text x="60" y="94">${odds}</text></svg>`;
}

// Plain drones go without saying, unless there is nothing else.
const describeFamily = index => formations[index].map((n, type) => n && (type || n === 4) ? plural(n, ["drone", "speed drone", "warrior", "speed warrior"][type]) : "").filter(Boolean).join(", ");
function drawDetail() {
  const data = view();
  if (active === null) {
    detail.innerHTML = `<h2>Pick a lineup</h2><p>See what each upgrade and death would do to it. <b>Click or tap</b> to hold it while you turn the map or switch maps.</p><p>Bolts are speed, wings are warriors. Bigger lineups are more common.</p>`;
    return;
  }
  const here = mixes(active), found = changes(), family = here.find(({ index }) => index === picked), column = mainSurface() === "value" ? "Swing value" : "Wins";
  const best = key => Math.max(...found.filter(({ upgrade }) => upgrade).map(change => change[key] ?? -Infinity));
  // Every upgrade and death keeps its column. Those that this family cannot have are left empty.
  const steps = STEPS.map(step => ({ ...step, change: found.find(({ name }) => name === step.name) }));
  const row = (name, key, format) => `<tr><th>${name}</th>${steps.map(({ change }) =>
    `<td${change?.upgrade && change[key] === best(key) ? ' class="best"' : ""}>${!change ? "" : change[key] === null ? "–" : format(change[key])}</td>`).join("")}</tr>`;
  const wins = family.enough ? `${family.wins.toFixed(1)}%<small>wins</small>` : "–<small>too few examples</small>";
  // The variants keep room for three rows, so the steps below them stay put from lineup to lineup.
  detail.innerHTML = `<div class="who"><div class="big">${wins}</div><div class="team" role="img" aria-label="${describeFamily(picked)}">${teamHtml(teams[picked])}</div>${dialHtml(shares[active] * family.share)}</div>` +
    `<div class="variants">${here.length < 2 ? "<p>No variants</p>" : `<table class="mixes"><thead><tr><th>Lineup variants</th><th>Seen</th><th>${column}</th></tr></thead><tbody>${here.map(({ index, share }) => ({ index, share, value: familyChance(index) })).map(({ index, share, value }) =>
      `<tr data-family="${index}"${index === picked ? ' class="on"' : ""}><th><button type="button" aria-label="${describeFamily(index)}" aria-pressed="${index === picked}">${teams[index].map(worker => glyph(workerType(worker), false)).join("")}</button></th><td>${(100 * share).toFixed(0)}%</td><td>${value === null ? "–" : value.toFixed(1) + "%"}</td></tr>`).join("")}</tbody></table>`}</div>` +
    `<table class="steps"><thead><tr><td></td>${steps.map(({ name, icon, change }) => `<th${change ? "" : ' class="never"'} aria-label="${name}" title="${name}">${icon}</th>`).join("")}</tr></thead><tbody>${row("Swing", "value", signed)}${row("Lineup", "wins", wins => wins.toFixed(0))}</tbody></table>`;
}

const READING = {
  observed: () => `<h2>How to read it</h2><p><b>Follow a line</b> to trade speed for warriors at the same win rate. <b>Cross lines</b> to win more or less. Lines close together mean a steep change.</p><p>The thick line is an even game.</p>`,
  value: () => `<h2>How to read it</h2><p><span class="key value"></span>Swing value</p><p>What the <b>swings add up to</b> from lineup to lineup, leaving out berries. It is what the workers themselves are worth, without the head start of teams that already had them.</p><p>It is flatter than the win rate map, and four warriors no longer drops off a cliff.</p>`,
  both: () => `<h2>How to read it</h2><p><span class="key"></span>Win rate<br><span class="key value dashed"></span>Swing value</p><p>Where the win rate lines are <b>packed tighter</b> than the green ones, much of the win rate gap is teams already being ahead or behind, not the upgrade.</p>`,
  bothSolid: () => `<h2>How to read it</h2><p><span class="key"></span>Win rate: the ground<br><span class="key value"></span>Swing value: the mesh</p><p>Where the ground is <b>above the mesh</b>, teams there win more than their workers explain, so they were already ahead. Below it, they were already behind.</p>`,
};
function drawReading() {
  $("#reading").innerHTML = READING[state.surface === "both" && state.axes === "solid" ? "bothSolid" : state.surface]() +
    "<p><b>Swing</b> is how much an upgrade or death moves your win chance as it happens, counting the berry an upgrade costs.</p><p><b>Lineup</b> is the win rate of the lineup you would end up with. Many of those teams were already ahead or behind, so the gap to your own win rate is usually bigger than the swing.</p>" + (state.flow ? "<p><b>Arrows</b> show where teams go next from each spot, averaging their upgrades and deaths. Longer is more one-sided.</p>" : "") +
    (state.axes === "solid" ? "<p><b>3D:</b> higher ground wins more. Drag to turn it, scroll to zoom. With two fingers, twist to turn it, pinch to zoom, or slide up and down to tilt.</p>" : "") +
    (state.axes === "turned" ? "<p><b>Total × balance:</b> right is more upgrades of any kind, up is more warriors than speed. Where a line leans, one of the two is worth more for the same number of upgrades.</p>" : "");
}

// Draws until every family has slid to its place.
let settling = 0;
function settle() {
  cancelAnimationFrame(settling);
  if (!still && moving > 0.004) settling = requestAnimationFrame(() => { draw(); settle(); });
}
function redraw() {
  draw();
  settle();
  drawDetail();
  drawReading();
}

// Move the shares, the ground and the camera to where they belong.
const between = (from, to, t) => {
  const out = Object.fromEntries(Object.keys(to).map(key => [key, lerp(from[key], to[key], t)]));
  const spin = Math.atan2(Math.sin(to.yaw - from.yaw), Math.cos(to.yaw - from.yaw));
  return { ...out, yaw: from.yaw + spin * t };
};
let frame = 0, home = CAMERAS.solid; // Home is where the camera is or is heading.
function glide(time = 350, cameraTime = time) {
  cancelAnimationFrame(frame);
  cancelAnimationFrame(settling);
  const goal = view().share, land = sheetOf(mainSurface());
  const goalAims = aimsOf(), fromAims = aims ?? goalAims, fromShares = shares ?? goal, fromLand = ground ?? land, fromCamera = { ...camera }, start = performance.now();
  if (still) time = cameraTime = 0;
  let settled = false;
  const step = now => {
    const past = length => {
      const t = length ? Math.min(1, Math.max(0, now - start) / length) : 1;
      return t * t * (3 - 2 * t);
    };
    const t = past(time), c = past(cameraTime);
    if (!settled) {
      aims = goalAims.map((value, i) => lerp(fromAims[i], value, t));
      shares = goal.map((value, i) => lerp(fromShares[i], value, t));
      ground = t === 1 ? land : land.map((value, i) => lerp(fromLand[i], value, t));
      stale = true;
      settled = t === 1;
    }
    camera = c === 1 ? { ...home } : between(fromCamera, home, c);
    if (t < 1 || c < 1) {
      draw();
      frame = requestAnimationFrame(step);
    } else redraw();
  };
  step(start);
}

function buildTabs(id, names, key, value = name => name, after = () => glide()) {
  for (const [name, label] of Object.entries(names)) {
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = label;
    button.setAttribute("aria-pressed", String(state[key]) === String(value(name)));
    button.addEventListener("click", () => {
      state[key] = value(name);
      for (const other of button.parentNode.children) other.setAttribute("aria-pressed", other === button);
      after();
    });
    $(id).append(button);
  }
}
const redrawText = () => { drawDetail(); drawReading(); };
const reload = () => { prepare(); glide(600, 0); redrawText(); };
// Changing what is shown keeps the camera where it is.
function setAxes(axes) {
  state.axes = axes;
  $("#stage").classList.toggle("solid", axes === "solid");
  home = CAMERAS[axes];
  glide(0, 800);
  drawReading();
}
buildTabs("#cohort", COHORT_NAMES, "cohort", undefined, reload);
buildTabs("#map", MAP_NAMES, "map", undefined, reload);
buildTabs("#surface", SURFACES, "surface", undefined, () => { glide(600, 0); redrawText(); });
buildTabs("#turn", terrain ? VIEWS : { straight: VIEWS.straight, turned: VIEWS.turned }, "axes", undefined, () => setAxes(state.axes));
$("#flow").addEventListener("change", event => { state.flow = event.target.checked; redraw(); });

function activate(family) {
  if (family === picked) return;
  picked = family;
  active = family === null ? null : pointOf(family);
  mark();
}
// Holding keeps a family up while the mouse moves on. Another click lets go.
function hold(family) {
  held = family !== null && !(held && family === picked);
  picked = family;
  active = family === null ? null : pointOf(family);
  mark();
}
function mark() {
  for (const node of svg.querySelectorAll(".spot")) {
    node.classList.toggle("on", Number(node.dataset.family) === picked);
    node.setAttribute("aria-pressed", held && Number(node.dataset.family) === picked);
  }
  svg.classList.toggle("held", held);
  for (const node of svg.querySelectorAll(".team")) node.setAttribute("opacity", fade(Number(node.dataset.family)));
  if (camera.lift > 0) drawColor();
  drawChanges();
  drawDetail();
}
// The variants in the panel: pointing at one shows where it is on the map, and a click holds it instead.
const variantOf = event => { const row = event.target.closest?.(".mixes tr[data-family]"); return row ? Number(row.dataset.family) : null; };
function peek(family) {
  if (family === peeked) return;
  peeked = family;
  for (const node of svg.querySelectorAll(".spot, text.win")) node.classList.toggle("peek", Number(node.dataset.family) === peeked);
  for (const node of svg.querySelectorAll(".team")) node.setAttribute("opacity", fade(Number(node.dataset.family)));
  if (camera.lift > 0) drawColor();
}
detail.addEventListener("pointerover", event => { if (event.pointerType === "mouse") peek(variantOf(event)); });
detail.addEventListener("pointerleave", () => peek(null));
detail.addEventListener("click", event => {
  const family = variantOf(event), typed = document.activeElement?.closest(".mixes");
  if (family === null) return;
  peek(null);
  held = true;
  picked = family;
  active = pointOf(family);
  mark();
  // The panel was drawn again, so give the keyboard its place back.
  if (typed) detail.querySelector(".mixes .on button").focus({ preventScroll: true });
});
// The nearest family in sight under the mouse, measured from the sides of its picture.
function familyUnder(event) {
  const box = svg.getBoundingClientRect(), x = (event.clientX - box.left) * SIZE / box.width, y = (event.clientY - box.top) * SIZE / box.height;
  let best = null, least = Infinity;
  const reach = 24 * Math.max(0.8, Math.min(1.2, zoom()));
  formations.forEach((_, index) => {
    if (!seen[pointOf(index)]) return;
    const [u, v, wide, high] = boxOf(index), under = v + high / 2 + 14; // Its number counts too.
    const away = Math.hypot(Math.max(0, Math.abs(x - u) - wide / 2), Math.max(0, v - high / 2 - y, y - under));
    // Where pictures overlap, the one with the nearer middle.
    const score = away + Math.hypot(x - u, y - v) / 100;
    if (away < reach && score < least) [best, least] = [index, score];
  });
  return best;
}
const stage = $("#stage");
const fingers = new Map(); // Where each finger or the mouse button is held.
stage.addEventListener("pointerdown", event => {
  if (state.axes !== "solid" || event.button) return;
  fingers.set(event.pointerId, [event.clientX, event.clientY]);
  // A second finger always means turning or zooming, never a tap.
  if (fingers.size > 1) {
    dragging = true;
    if (!held) activate(null);
    for (const id of fingers.keys()) stage.setPointerCapture(id);
  }
  if (event.pointerType === "mouse") event.preventDefault();
});
stage.addEventListener("pointermove", event => {
  pointing = true;
  const grip = fingers.get(event.pointerId);
  if (!grip) {
    const family = held ? picked : familyUnder(event);
    // On the terrain, leaving a family shows every one again. Flat, the last one stays.
    if (family !== null || state.axes === "solid") activate(family);
    return;
  }
  const [dx, dy] = [event.clientX - grip[0], event.clientY - grip[1]];
  if (!dragging && Math.hypot(dx, dy) < 4) return;
  if (!dragging) {
    dragging = true;
    stage.setPointerCapture(event.pointerId);
    if (!held) activate(null);
  }
  const others = [...fingers].filter(([id]) => id !== event.pointerId).map(([, spot]) => spot);
  fingers.set(event.pointerId, [event.clientX, event.clientY]);
  if (others.length) {
    // The ground follows both fingers: twisting spins it, pinching zooms, and sliding turns and tilts.
    const reach = ([x, y]) => [x - others[0][0], y - others[0][1]], before = reach(grip), after = reach([event.clientX, event.clientY]);
    const twist = Math.atan2(before[0] * after[1] - before[1] * after[0], before[0] * after[0] + before[1] * after[1]);
    home = { ...home, scale: zoomed(Math.hypot(...after) / Math.max(1, Math.hypot(...before))) };
    return orbit(dx * 0.004 - twist, dy * 0.003);
  }
  orbit(dx * 0.008, dy * 0.006);
});
function orbit(yaw, pitch) {
  home = { ...home, yaw: home.yaw + yaw, pitch: Math.min(1.5, Math.max(0.12, home.pitch + pitch)) };
  glide(0, 0);
}
const zoomed = factor => Math.min(300, Math.max(80, home.scale * factor));
function zoomBy(factor) {
  home = { ...home, scale: zoomed(factor) };
  glide(0, 0);
}
for (const type of ["pointerup", "pointercancel"]) stage.addEventListener(type, event => {
  const tapped = fingers.delete(event.pointerId) && !dragging;
  if (!fingers.size) dragging = false;
  if (type === "pointerup" && (tapped || state.axes !== "solid")) hold(familyUnder(event));
});
// One finger can still scroll the page up and down. Two fingers never do.
for (const type of ["touchstart", "touchmove"]) stage.addEventListener(type, event => {
  if (state.axes === "solid" && event.touches.length > 1 && event.cancelable) event.preventDefault();
}, { passive: false });
stage.addEventListener("wheel", event => {
  if (state.axes !== "solid") return;
  // At either limit, the page scrolls instead.
  if (event.deltaY > 0 ? home.scale <= 80 : home.scale >= 300) return;
  event.preventDefault();
  zoomBy(Math.exp(-event.deltaY * 0.0012));
}, { passive: false });
stage.addEventListener("keydown", event => {
  const turns = { ArrowLeft: [-0.12, 0], ArrowRight: [0.12, 0], ArrowUp: [0, 0.08], ArrowDown: [0, -0.08] }[event.key];
  if (state.axes !== "solid" || !(turns || event.key === "+" || event.key === "-")) return;
  event.preventDefault();
  if (turns) orbit(...turns);
  else zoomBy(event.key === "+" ? 1.1 : 1 / 1.1);
});
svg.addEventListener("focusin", event => { if (event.target.dataset?.family && !held) activate(Number(event.target.dataset.family)); });
svg.addEventListener("keydown", event => {
  if ((event.key !== "Enter" && event.key !== " ") || !event.target.dataset?.family) return;
  event.preventDefault();
  hold(Number(event.target.dataset.family));
});
document.addEventListener("keydown", event => { if (event.key === "Escape") hold(null); });
function leave(event) {
  if (event.pointerType !== "mouse" || dragging) return;
  pointing = false;
  if (!held) activate(null);
}
stage.addEventListener("pointerleave", leave);
// Redrawing removes what is under the mouse, and then the browser may not say that it left.
document.addEventListener("pointermove", event => { if (pointing && !stage.contains(event.target)) leave(event); });
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => { colors = null; redraw(); });

stage.tabIndex = -1;
prepare();
setAxes(state.axes);
drawIcons();
new ResizeObserver(() => {
  const panel = stage.parentElement.clientWidth;
  stage.parentElement.style.setProperty("--panel", `${panel}px`);
  halfWidth = SIZE / 2 * panel / stage.clientWidth;
  redraw();
}).observe(stage);
