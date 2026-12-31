const COHORT_NAMES = { qf: "Quality-filtered", tournament: "Tournament", late_tournament: "Late tournament" };
const MAP_NAMES = { overall: "All maps", day: "Day", night: "Night", dusk: "Dusk", twilight: "Twilight" };
const SURFACES = { observed: "Win rate", value: "Upgrade value", both: "Compare" };
const KNOWN = { observed: "enough", value: "valued" };
const LEVELS = [30, 35, 40, 45, 50, 55, 60, 65, 70, 75]; // Win chances with a contour.
const FINE = 24; // Steps between neighboring points when drawing the surface.
const SIDE = 4 * FINE + 1;
const SIZE = 720, STEP = 130; // The drawing's size, and the distance between points.
const RIM = 10; // Fine steps of color beyond the outer points.
const SHEET = SIDE + 2 * RIM;
const DIAMOND = 0.76; // How much smaller the map gets when it stands on its corner.
const FULL_COLOR = 0.8; // Log-odds this far from even get the full color.
const TICK = 420; // Time each slice stays up while playing, in ms.

const RISE = 1.35; // How tall the terrain is for each unit of log-odds.
const BASE = -1.35; // Where its floor is.
const HOVER = 0.16; // How fast it turns by itself, in radians a second.
const LAP = 34; // Seconds to fly around once.
const VIEWS = { straight: "Speed × warriors", turned: "Total × mix", solid: "3D" };
const MOVES = { still: "Still", hover: "Hover", fly: "Fly" };
// Where the camera looks from. Flat views look straight down. Lift raises the terrain and adds perspective.
const CAMERAS = {
  straight: { yaw: 0, pitch: Math.PI / 2, lift: 0, scale: STEP, distance: 8, x: 0, y: 0, z: 0, right: 44, down: -30 },
  turned: { yaw: -Math.PI / 4, pitch: Math.PI / 2, lift: 0, scale: STEP * DIAMOND, distance: 8, x: 0, y: 0, z: 0, right: 0, down: 0 },
  solid: { yaw: 0.6, pitch: 0.62, lift: 1, scale: 103, distance: 8, x: 0, y: 0, z: -0.1, right: 0, down: -95 },
};
// The flight: up from no upgrades along the busy middle, over the top, and back down past all speed.
const COURSE = [[-1.7, -1.7], [-1.1, -0.2], [-0.2, 1.0], [1.1, 1.5], [1.8, 0.6], [1.3, -0.7], [0.4, -1.6], [-0.9, -2.0]];

const state = { cohort: "qf", map: "overall", surface: "observed", axes: "straight", move: "still", flow: false, slice: -1 };
let camera = { ...CAMERAS.straight };
let ground = null; // Heights on screen, which glide from one surface to the next.
let flown = 0; // How far around the course, from 0 to 1.
let look = { yaw: 0, pitch: 0 }; // Dragging while flying looks around.
let shares = null; // The shares on screen, which glide from one time to the next.
let active = null;
let playing = null;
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
const teamHtml = lineup => '<div class="team" aria-hidden="true">' + lineup.map(worker =>
  `<span class="worker"><img alt="" src="${sprites[worker[0]][worker[1] ? "warrior" : "drone"]}">${worker[2] ? GLYPHS[1] : ""}</span>`).join("") + "</div>";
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

// How solid the color is: full where teams spend over 5% of their time, gone below 0.05%.
const solid = share => Math.min(1, Math.max(0, (Math.log10(share + 1e-7) + 3.3) / 2));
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
// speed. Area is the share of all time that teams spend as that family; rare ones are left out.
// They are laid out in two rows, with plain drones and speed drones, which are narrow, on the left.
const RARE = 0.005, GAP = 0.05, STRETCH = 0.2;
const TILE = [124, 74], ROW = 35, COLUMNS = 6, DETAIL = 3; // A family's picture, in icon units, and pixels in each.
const PER_UNIT = 0.0165; // How wide an icon unit is on the ground for a family that is there all the time.
const iconWidth = type => type < 2 ? 27 : 60;
const familyRows = teams.map(team => {
  const [narrow, wide] = [0, 1].map(big => team.map(workerType).filter(type => (type > 1) === Boolean(big)));
  return wide.length === 2 ? [[narrow[0], wide[0]], [narrow[1], wide[1]]] : [[...narrow, ...wide].slice(0, 2), [...narrow, ...wide].slice(2)];
});
const familyWidths = familyRows.map(rows => Math.max(...rows.map(row => iconWidth(row[0]) + iconWidth(row[1]))));

// One picture with every family. Each has a dark outline, so that it shows on any ground.
let inkReady = false;
async function drawFamilies() {
  const picture = document.createElement("canvas"), context = picture.getContext("2d"), [width, height] = TILE.map(size => size * DETAIL);
  [picture.width, picture.height] = [COLUMNS * width, COLUMNS * height];
  const style = "<style>.bolt{fill:#ffd92e}.none{fill:none;stroke:#f1efe6;stroke-width:4.5}.ink0{fill:#0f0f0f}.ink1{fill:#8a8a8a}.ink2{fill:#c8c8c8}.ink3{fill:#e4e4e4}.ink4{fill:#fff}</style>";
  const shapes = [SHAPES[0].replace('r="5.5"', 'r="9.5"'), ...SHAPES.slice(1)];
  const icons = await Promise.all(shapes.map(async shape => {
    const image = new Image();
    image.src = "data:image/svg+xml," + encodeURIComponent(`<svg xmlns="http://www.w3.org/2000/svg" width="${60 * DETAIL}" height="${36 * DETAIL}" viewBox="6 -8 60 36">${style}${shape}</svg>`);
    await image.decode();
    return image;
  }));
  let symbols = "";
  familyRows.forEach((rows, family) => {
    const [cell, plain] = [0, 1].map(() => Object.assign(document.createElement("canvas"), { width, height }));
    const draw = cell.getContext("2d"), ink = plain.getContext("2d");
    rows.forEach((row, r) => {
      // Rows line up on the left, so that the narrow icons make a column.
      let left = (TILE[0] - familyWidths[family]) / 2;
      for (const type of row) {
        ink.drawImage(icons[type], (left + iconWidth(type) / 2 - 30) * DETAIL, (1.5 + r * ROW) * DETAIL);
        left += iconWidth(type);
      }
    });
    for (let turn = 0; turn < 24; turn++) draw.drawImage(plain, 1.3 * DETAIL * Math.cos(turn * Math.PI / 12), 1.3 * DETAIL * Math.sin(turn * Math.PI / 12));
    draw.globalCompositeOperation = "source-in";
    draw.fillStyle = "#141414";
    draw.fillRect(0, 0, width, height);
    draw.globalCompositeOperation = "source-over";
    draw.drawImage(plain, 0, 0);
    context.drawImage(cell, family % COLUMNS * width, Math.floor(family / COLUMNS) * height);
    symbols += `<symbol id="family${family}" viewBox="0 0 ${width} ${height}"><image width="${width}" height="${height}" href="${cell.toDataURL()}"/></symbol>`;
  });
  document.body.insertAdjacentHTML("beforeend", `<svg width="0" height="0" class="icons" aria-hidden="true">${symbols}</svg>`);
  terrain?.dress(picture);
  inkReady = true;
  redraw();
}

let members = []; // For each spot, its families, most common first.
function layFamilies() {
  // In 3D they are drawn longer, like markings on a road, because the ground is seen from low down.
  const known = view()[KNOWN[mainSurface()]], stretch = 1 + STRETCH * camera.lift;
  return members.map((families, i) => {
    const shown = known[i] ? families.map(family => ({ ...family, share: family.share * shares[i] })).filter(({ share }) => share > RARE * 0.8) : [];
    const widths = shown.map(({ share, index }) => PER_UNIT * Math.sqrt(share) * familyWidths[index]);
    // Families too big for their spot shrink together, mostly at the very start of a game.
    const total = widths.reduce((sum, width) => sum + width, 0) + GAP * Math.max(0, shown.length - 1), fit = Math.min(1, 0.98 / total, 0.56 / (PER_UNIT * TILE[1] * Math.sqrt(shown[0]?.share ?? 0)));
    const tall = shown.length ? PER_UNIT * Math.sqrt(shown[0].share) * TILE[1] * fit * stretch : 0;
    let left = -total * fit / 2;
    return {
      wide: total * fit, tall,
      number: shown.length ? LIFT_UP - tall / 2 : 0, // It goes under them, on the viewer's side.
      families: shown.map(({ index, share }, n) => {
        const x = left + widths[n] * fit / 2;
        left += (widths[n] + GAP) * fit;
        // Fades in and out around the limit, as the clock runs.
        return { index, x, y: LIFT_UP, half: PER_UNIT * Math.sqrt(share) * TILE[0] / 2 * fit, stretch, strength: Math.min(1, Math.max(0, (share / RARE - 0.8) / 0.4)) };
      }),
    };
  });
}
const LIFT_UP = 0.07; // Families sit a little above the middle of the spot, to leave room for the number.
let laid = []; // The families on screen.
// A place near a spot, across and up as the viewer sees it, as speed and warriors.
const beside = (s, m, across, up) => [s + across * Math.cos(camera.yaw) + up * Math.sin(camera.yaw), m - across * Math.sin(camera.yaw) + up * Math.cos(camera.yaw)];
// Other families fade while a spot is read or arrows are shown, most of all under the labels.
function fade(i) {
  if (active === null) return state.flow ? 0.35 : 1;
  return active === i ? 1 : changes(active).some(({ to, value }) => to === i && value !== null) ? 0.15 : 0.35;
}
function ink() {
  const families = new Float32Array(75), frames = new Float32Array(300);
  if (inkReady) laid.forEach(({ families: shown }, i) => shown.forEach(({ index, x, y, half, strength }, n) => {
    families[3 * i + n] = index;
    frames.set([x, y, half, fade(i) * strength * Math.max(0, 1.5 * camera.lift - 0.5)], 4 * (3 * i + n));
  }));
  return { families, frames, facing: camera.yaw, shape: TILE[1] / TILE[0] * (1 + STRETCH * camera.lift) };
}
// The same families for the flat views.
function familiesFlat(i) {
  const strong = Math.max(0, 1 - 3 * camera.lift);
  return `<g class="team" data-point="${i}" opacity="${fade(i)}">` + laid[i].families.map(({ index, x, y, half, stretch, strength }) => {
    const [u, v] = place(...beside(i % 5, Math.floor(i / 5), x, y)), w = 2 * half * camera.scale, h = w * TILE[1] / TILE[0] * stretch;
    return `<use href="#family${index}" opacity="${(strength * strong).toFixed(2)}" x="${(u - w / 2).toFixed(1)}" y="${(v - h / 2).toFixed(1)}" width="${w.toFixed(1)}" height="${h.toFixed(1)}"/>`;
  }).join("") + "</g>";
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
    terrain.draw({ camera, rise: RISE, base: BASE, colors, ghost: state.surface === "both", ...ink() });
    return;
  }
  const paint = sheet.getContext("2d"), image = paint.createImageData(SHEET, SHEET);
  for (let row = 0; row < SHEET; row++) for (let column = 0; column < SHEET; column++) {
    const from = (SHEET - 1 - row) * SHEET + column, height = ground[from], strength = Math.min(1, Math.abs(height) / FULL_COLOR) * 0.85;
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
  if (camera.lift > 0.7 && state.move !== "fly") {
    // Along the two edges nearest the camera, at the floor.
    const nearer = (a, b) => project(...a, BASE)[2] > project(...b, BASE)[2];
    const front = nearer([2, 0], [2, 4]) ? -0.75 : 4.75, side = nearer([0, 2], [4, 2]) ? -0.75 : 4.75;
    const beyond = at => at < 0 ? at - 0.65 : at + 0.65;
    for (let i = 0; i <= 4; i++) {
      const [x, y] = project(i, front, BASE), [u, v] = project(side, i, BASE);
      out += text(x - 8, y, i) + placed(GLYPHS[1], x + 2, y - 11, 13, 21) + text(u - 16, v, i, 'class="end"') + placed(GLYPHS[2], u - 12, v - 10, 32, 20);
    }
    const [x, y] = project(2, beyond(front), BASE), [u, v] = project(beyond(side), 2, BASE);
    out += text(x, y, "Speed", 'class="title"') + text(u, v, "Warriors", 'class="title"');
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
  laid = layFamilies();
  drawColor();
  const data = view(), solidity = camera.lift;
  const names = state.surface === "both" ? ["observed", "value"] : [state.surface];
  let lines = "", levels = "";
  seen = Array.from({ length: 25 }, (_, i) => visible(i % 5, Math.floor(i / 5)));
  const taken = [];
  for (const name of names) for (const { level, line } of drawn[name].lines) {
    const known = data[KNOWN[name]];
    const kind = `${state.surface === "both" && name === "value" ? " value" : ""}${level === 50 ? " even" : ""}`;
    const spots = line.map(([s, m]) => place(s, m));
    const sure = line.map(spot => backed(known, spot));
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
      const crowd = Math.min(Math.hypot(s - Math.round(s), m - Math.round(m)) * 100, 52) + Math.min(...taken.map(spot => Math.hypot(spot[0] - x, spot[1] - y)), 90);
      const edge = Math.min(s, m, 4 - s, 4 - m) < 0.12 ? 40 : 0;
      const [ds, dm] = [s - Math.round(s), m - Math.round(m)], [cos, sin] = [Math.cos(camera.yaw), Math.sin(camera.yaw)];
      const team = laid[5 * Math.round(m) + Math.round(s)], aside = Math.abs(ds * cos - dm * sin), up = ds * sin + dm * cos;
      if (team.families.length && aside < team.wide / 2 + 0.14 && up > team.number - 0.2 && up < LIFT_UP + team.tall / 2 + 0.06) return; // On a family.
      if (!best || crowd - edge > best.score) best = { score: crowd - edge, x, y };
    });
    if (!best) continue;
    taken.push([best.x, best.y]);
    levels += text(best.x, best.y, level + "%", `class="level${kind.replace(" even", "")}"`);
  }

  let bubbles = "", numbers = "", spots = "", arrows = "";
  const shown = data[state.surface === "value" ? "value" : "observed"], known = data[KNOWN[mainSurface()]];
  // Far spots first, so near ones are on top.
  const order = [...seen.keys()].sort((a, b) => project(a % 5, Math.floor(a / 5), 0)[2] - project(b % 5, Math.floor(b / 5), 0)[2]);
  for (const i of solidity > 0 ? order : seen.keys()) {
    const s = i % 5, m = Math.floor(i / 5), [x, y] = place(s, m);
    if (!seen[i]) continue;
    if (solidity < 0.34) bubbles += familiesFlat(i);
    const [a, b] = place(...beside(s, m, 0, laid[i].number));
    numbers += text(a, laid[i].families.length ? b + 8 : b, known[i] ? chance(shown[i]).toFixed(0) : "–", `data-point="${i}" class="win${solid(shares[i]) < 0.35 || !known[i] ? " thin" : ""}"`);
    spots += `<circle class="spot${i === active ? " on" : ""}" data-point="${i}" tabindex="0" role="button" aria-label="${describe(i)}: ${known[i] ? chance(shown[i]).toFixed(1) + "%" : "too few games"}" cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="${(46 * Math.min(1.2, zoom())).toFixed(1)}"/>`;
    if (state.flow && known[i]) {
      const [ds, dm] = data.flow[i], length = Math.hypot(ds, dm);
      if (length < 0.04) continue;
      const from = 17, reach = from + 16 + 46 * length, [u, v] = place(s + ds / length, m + dm / length), unit = Math.hypot(u - x, v - y);
      const a = (u - x) / unit, b = (v - y) / unit, tip = [x + a * reach, y + b * reach], fade = Math.max(0.3, solid(shares[i]));
      arrows += `<g opacity="${fade.toFixed(2)}"><path class="arrow" d="M${x + a * from} ${y + b * from}L${tip[0] - a * 8} ${tip[1] - b * 8}"/><path class="arrowhead" d="M${tip[0]} ${tip[1]}L${tip[0] - a * 12 - b * 6} ${tip[1] - b * 12 + a * 6}L${tip[0] - a * 12 + b * 6} ${tip[1] - b * 12 - a * 6}z"/></g>`;
    }
  }
  svg.innerHTML = lines + bubbles + axes() + levels + arrows + (state.slice >= 0 && state.move !== "fly" ? trail(data) : "") + numbers + '<g id="changes"></g>' + spots;
  drawChanges();
}

// The average team so far, as a line from the start of the game.
function trail(data) {
  const middle = share => [0, 1].map(axis => share.reduce((sum, value, i) => sum + value * (axis ? Math.floor(i / 5) : i % 5), 0));
  const path = data.slices.slice(0, state.slice).map(middle).concat([middle(shares)]).map(([s, m]) => place(s, m));
  const [x, y] = path.at(-1);
  return `<path class="trail" d="M${path.map(spot => spot.map(value => value.toFixed(1)).join(" ")).join("L")}"/><circle class="center" cx="${x}" cy="${y}" r="8"/>`;
}

// The formations at a spot, commonest first. They differ in how many warriors hold the speed.
function mixes(point) {
  const counts = cohorts[state.cohort].samples.naive[state.map].map(row => row[1]);
  const here = formations.map((_, i) => i).filter(i => formations[i][1] + formations[i][3] === point % 5 && formations[i][2] + formations[i][3] === Math.floor(point / 5));
  const total = here.reduce((sum, i) => sum + counts[i], 0);
  return here.map(i => ({ index: i, share: total ? counts[i] / total : 0, wins: 100 * WIN_RATES.rates[`${state.cohort} ${state.map}`][i], enough: cohorts[state.cohort].samples.unique[state.map][i][1] >= 100 }))
    .sort((a, b) => b.share - a.share);
}

// Every upgrade and death from a spot: where it leads, its icon, and what it does to win chance.
// An upgrade also spends a berry.
function changes(point) {
  const data = view(), s = point % 5, m = Math.floor(point / 5);
  const holds = type => mixes(point).some(({ index, share }) => share > 0.02 && formations[index][type]);
  return [
    m < 4 && { name: "One more warrior", icon: GLYPHS[2], to: point + 5, upgrade: true },
    s < 4 && { name: "One more speed", icon: GLYPHS[1], to: point + 1, upgrade: true },
    holds(2) && { name: "Warrior dies", icon: DEATHS[2], to: point - 5 },
    holds(1) && { name: "Speed drone dies", icon: DEATHS[1], to: point - 1 },
    holds(3) && { name: "Speed warrior dies", icon: DEATHS[3], to: point - 6 },
  ].filter(Boolean).map(change => {
    const gap = (name, cost) => data[KNOWN[name]][point] && data[KNOWN[name]][change.to] ? chance(data[name][change.to] - cost) - chance(data[name][point]) : null;
    return { ...change, observed: gap("observed", 0), value: gap("value", change.upgrade ? LANDSCAPE.berry : 0) };
  });
}

// Around the spot under the mouse, each upgrade and death takes over the number where it leads.
// Labels sit on their spots, unless those are too close together on screen. Then they move apart,
// and off the spot being read.
function spread(labels, wide, tall, [x, y]) {
  const push = (a, b, width, height, share) => {
    const dx = b[0] - a[0], dy = b[1] - a[1], across = width - Math.abs(dx), down = height - Math.abs(dy);
    if (across <= 0 || down <= 0) return;
    const [axis, by] = across < down ? [0, across * (dx < 0 ? -1 : 1)] : [1, down * (dy < 0 ? -1 : 1)];
    b[axis] += by * share;
    a[axis] -= by * (1 - share);
  };
  for (let round = 0; round < 60; round++) {
    labels.forEach((label, i) => {
      for (const other of labels.slice(i + 1)) push(label, other, wide + 3, tall + 3, 0.5);
      push([x, y], label, wide / 2 + 16, tall / 2 + 12, 1);
      label[0] = Math.min(SIZE / 2 + halfWidth - wide / 2 - 4, Math.max(SIZE / 2 - halfWidth + wide / 2 + 4, label[0]));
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
  const small = svg.clientWidth < 480, tall = small ? 34 : 24, wide = small ? 100 : 74;
  const [x, y] = place(active % 5, Math.floor(active / 5));
  const shown = changes(active).filter(({ value, to }) => value !== null && seen[to]);
  const labels = spread(shown.map(({ to }) => place(to % 5, Math.floor(to / 5))), wide, tall, [x, y]);
  layer.innerHTML = shown.map(({ icon, upgrade, value }, i) => {
    const [u, v] = labels[i];
    const length = Math.hypot(u - x, v - y), a = (u - x) / length, b = (v - y) / length;
    const box = icon.match(/viewBox="\S+ \S+ (\S+) (\S+)"/).slice(1).map(Number), high = tall - 6, across = high * box[0] / box[1];
    const left = u - wide / 2;
    // The arrow stops at the edge of the label.
    const gap = 5 + Math.min(wide / 2 / Math.max(Math.abs(a), 1e-6), tall / 2 / Math.max(Math.abs(b), 1e-6)), end = [u - a * gap, v - b * gap];
    const arrow = length - gap < 26 ? "" : `<path d="M${x + a * 20} ${y + b * 20}L${end[0] - a * 8} ${end[1] - b * 8}"/>` +
      `<path class="tip" d="M${end[0]} ${end[1]}l${-a * 11 - b * 6} ${-b * 11 + a * 6}l${b * 12} ${-a * 12}z"/>`;
    return `<g class="${upgrade ? "gain" : "loss"}">${arrow}` +
      `<rect x="${left}" y="${v - tall / 2}" width="${wide}" height="${tall}" rx="${tall / 2}"/>` +
      placed(icon, left + wide * 0.27 - across / 2, v - high / 2, across, high) + `<text x="${left + wide * 0.7}" y="${v + 1}">${signed(value)}</text></g>`;
  }).join("");
  const covered = shown.map(({ to }) => to);
  for (const node of svg.querySelectorAll("text.win")) {
    node.classList.toggle("near", Number(node.dataset.point) === active);
    node.classList.toggle("covered", covered.includes(Number(node.dataset.point)));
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
  return `<svg class="dial" viewBox="0 0 120 94" role="img" aria-label="${RARITY[band][1]}: ${odds}">${wedges}` +
    `<path class="needle" d="M${onDial(needle, 48)}L${onDial(needle + 0.5, 4)}L${onDial(needle - 0.5, 4)}z"/><circle class="needle" cx="60" cy="58" r="5"/>` +
    `<text x="60" y="77" class="name">${RARITY[band][1]}</text><text x="60" y="92">${odds}</text></svg>`;
}

const describe = i => `${plural(Math.floor(i / 5), "warrior")}, ${i % 5} with speed`;
function drawDetail() {
  const data = view();
  if (active === null) {
    detail.innerHTML = `<h2>Point at a spot</h2><p>See how often teams there win, and what one more warrior or one more speed is worth from there.</p><p>“Itself” is the upgrade or death alone, counting the berry an upgrade costs. The win rate gap also includes being ahead or behind already.</p><p>Four icons together are a <b>family</b>, the four workers a team has: rings are drones, bolts have speed, wings are warriors. Bigger families are more common${state.slice >= 0 ? " at this point in the game. The dotted line is the average team since the start" : ""}.</p>`;
    return;
  }
  const here = mixes(active), found = changes(active);
  const best = key => Math.max(...found.filter(({ upgrade }) => upgrade).map(change => change[key] ?? -Infinity));
  const cell = (change, key) => `<td${change.upgrade && change[key] === best(key) ? ' class="best"' : ""}>${change[key] === null ? "–" : signed(change[key])}</td>`;
  detail.innerHTML = `<div class="who">${teamHtml(teams[here[0].index])}${dialHtml(shares[active])}</div>` +
    `<div class="big">${data.enough[active] ? chance(data.observed[active]).toFixed(1) + "% wins" : "Too few games"}</div><div>${describe(active)}</div>` +
    `<table><thead><tr><th></th><th>Win rate gap</th><th>Itself</th></tr></thead><tbody>${found.map(change => `<tr><th><span>${change.icon}</span>${change.name}</th>${cell(change, "observed")}${cell(change, "value")}</tr>`).join("")}</tbody></table>` +
    (here.length > 1 ? `<table class="mixes"><thead><tr><th>Who has the speed</th><th>Seen</th><th>Wins</th></tr></thead><tbody>${here.map(({ index, share, wins, enough }) =>
      `<tr><th aria-label="${formations[index].map((n, type) => n ? plural(n, ["drone", "speed drone", "warrior", "speed warrior"][type]) : "").filter(Boolean).join(", ")}">${teams[index].map(worker => glyph(workerType(worker), false)).join("")}</th><td>${(100 * share).toFixed(0)}%</td><td>${enough ? wins.toFixed(0) + "%" : "–"}</td></tr>`).join("")}</tbody></table>` : "");
}

const READING = {
  observed: () => `<h2>How to read it</h2><p><b>Follow a line</b> to trade speed for warriors without changing your win chance. <b>Cross lines</b> to gain or lose. Close together means steep.</p><p>The thick line is an even game.</p>`,
  value: () => `<h2>How to read it</h2><p>This is what the <b>workers themselves</b> are worth, without the head start of teams that already had them.</p><p>It is flatter than the win rate map, and four warriors is no longer a cliff.</p>`,
  both: () => `<h2>How to read it</h2><p><span class="key"></span>Win rate<br><span class="key value"></span>Upgrade value</p><p>Where the solid lines are <b>packed tighter</b> than the dashed ones, much of the win rate gap is teams already being ahead or behind, not the upgrade.</p>`,
  bothSolid: () => `<h2>How to read it</h2><p><span class="key"></span>Win rate: the ground<br><span class="key value mesh"></span>Upgrade value: the mesh</p><p>Where the ground is <b>above the mesh</b>, teams there win more than their workers explain, so they were already ahead. Below it, they were already behind.</p>`,
};
function drawReading() {
  $("#reading").innerHTML = READING[state.surface === "both" && state.axes === "solid" ? "bothSolid" : state.surface]() + (state.flow ? "<p><b>Arrows</b> show the average next step from each spot, counting upgrades and deaths. Longer is more one-sided.</p>" : "") +
    (state.axes === "solid" ? `<p><b>3D:</b> higher ground wins more. ${state.move === "fly" ? "Drag to look around." : "Drag to turn it, scroll or pinch to zoom."}</p>` : "") +
    (state.axes === "turned" ? "<p><b>Turned:</b> right is more upgrades of any kind, up is more warriors than speed. A line that leans shows which mix is better for the same number of upgrades.</p>" : "");
}

const sliceName = slice => {
  if (slice < 0) return "Whole game";
  const clock = seconds => `${Math.floor(seconds / 60)}:${String(seconds % 60).padStart(2, "0")}`;
  return slice === view().slices.length - 1 ? `After ${clock(slice * LANDSCAPE.slice)}` : `${clock(slice * LANDSCAPE.slice)}–${clock((slice + 1) * LANDSCAPE.slice)}`;
};

function redraw() {
  draw();
  drawDetail();
  drawReading();
  $("#when").textContent = sliceName(state.slice);
  $("#clock").setAttribute("aria-valuetext", sliceName(state.slice));
  $("#clock").value = state.slice;
}

// Move the shares, the ground and the camera to where they belong. While hovering or flying, the
// camera then keeps going.
const between = (from, to, t) => {
  const out = Object.fromEntries(Object.keys(to).map(key => [key, lerp(from[key], to[key], t)]));
  const spin = Math.atan2(Math.sin(to.yaw - from.yaw), Math.cos(to.yaw - from.yaw));
  return { ...out, yaw: from.yaw + spin * t };
};
let frame = 0, home = CAMERAS.straight; // Home is where the camera is or is heading.
function glide(time = 350, cameraTime = time) {
  cancelAnimationFrame(frame);
  const goal = state.slice < 0 ? view().share : view().slices[state.slice], land = sheetOf(mainSurface());
  const fromShares = shares ?? goal, fromLand = ground ?? land, fromCamera = { ...camera }, start = performance.now();
  if (still) time = cameraTime = 0;
  let last = start, settled = false;
  const step = now => {
    const past = length => {
      const t = length ? Math.min(1, Math.max(0, now - start) / length) : 1;
      return t * t * (3 - 2 * t);
    };
    const t = past(time), c = past(cameraTime), seconds = Math.min(0.1, Math.max(0, now - last) / 1000);
    last = now;
    if (!settled) {
      shares = goal.map((value, i) => lerp(fromShares[i], value, t));
      ground = t === 1 ? land : land.map((value, i) => lerp(fromLand[i], value, t));
      stale = true;
      settled = t === 1;
    }
    // Hovering waits while a spot is being read.
    if (state.move === "hover" && active === null && !dragging) home = { ...home, yaw: home.yaw + HOVER * seconds };
    if (state.move === "fly") home = flight(seconds);
    camera = c === 1 ? { ...home } : between(fromCamera, home, c);
    const moving = state.move !== "still" && state.axes === "solid";
    if (t < 1 || c < 1 || moving) {
      draw();
      frame = requestAnimationFrame(step);
    } else redraw();
  };
  step(start);
}

// The next moment of the flight: low over a closed curve through the course, looking ahead.
function flight(seconds) {
  if (active === null || !pointing) flown = (flown + seconds / LAP) % 1;
  const curve = at => {
    const n = COURSE.length, u = (at % 1) * n, i = Math.floor(u), t = u - i, [a, b, c, d] = [-1, 0, 1, 2].map(k => COURSE[(i + k + n) % n]);
    return [0, 1].map(k => 0.5 * (2 * b[k] + (c[k] - a[k]) * t + (2 * a[k] - 5 * b[k] + 4 * c[k] - d[k]) * t * t + (3 * b[k] - a[k] - 3 * c[k] + d[k]) * t ** 3));
  };
  const [x, y] = curve(flown), ahead = curve(flown + 0.03);
  const to = { ...CAMERAS.solid, x, y, z: groundAt(x + 2, y + 2) * RISE + 0.15, yaw: Math.atan2(ahead[0] - x, ahead[1] - y) + look.yaw, pitch: Math.min(1.3, Math.max(0.15, 0.42 + look.pitch)), distance: 2.3, scale: 235, down: -70 };
  // Never fly into the hill behind.
  for (let i = 0; i < 12; i++) {
    const [s, m, z] = eyeAt(to);
    if (z > groundAt(s, m) * RISE + 0.3) break;
    to.pitch += 0.06;
  }
  return to;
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
function setMove(move) {
  state.move = move;
  for (const button of $("#move").children) button.setAttribute("aria-pressed", button.textContent === MOVES[move]);
  if (move === "fly") look = { yaw: 0, pitch: 0 };
  else if (state.axes === "solid" && camera.distance < 4) home = { ...CAMERAS.solid, yaw: camera.yaw };
  glide(0, 900);
  drawReading();
}
function setAxes(axes) {
  state.axes = axes;
  $("#move").hidden = axes !== "solid";
  $("#stage").classList.toggle("solid", axes === "solid");
  home = CAMERAS[axes];
  state.move = "still";
  if (axes === "solid") return setMove(still ? "still" : "hover");
  glide(0, 800);
  drawReading();
}
buildTabs("#cohort", COHORT_NAMES, "cohort", undefined, reload);
buildTabs("#map", MAP_NAMES, "map", undefined, reload);
buildTabs("#surface", SURFACES, "surface", undefined, () => { glide(600, 0); redrawText(); });
buildTabs("#turn", terrain ? VIEWS : { straight: VIEWS.straight, turned: VIEWS.turned }, "axes", undefined, () => setAxes(state.axes));
buildTabs("#move", MOVES, "move", undefined, () => setMove(state.move));
$("#move").hidden = true;
$("#flow").addEventListener("change", event => { state.flow = event.target.checked; redraw(); });

function stop() {
  clearInterval(playing);
  playing = null;
  $("#play").textContent = "▶";
  $("#play").setAttribute("aria-label", "Play the game clock");
}
$("#clock").max = view().slices.length - 1;
$("#clock").addEventListener("input", event => {
  stop();
  state.slice = Number(event.target.value);
  glide(200);
});
$("#play").addEventListener("click", () => {
  if (playing) return stop();
  const last = view().slices.length - 1;
  if (state.slice === last) state.slice = -1;
  $("#play").textContent = "❚❚";
  $("#play").setAttribute("aria-label", "Pause");
  const next = () => {
    if (state.slice >= last) return stop();
    state.slice++;
    glide(TICK * 0.9);
  };
  next();
  playing = setInterval(next, TICK);
});

function activate(index) {
  if (index === active) return;
  active = index;
  for (const node of svg.querySelectorAll(".spot")) node.classList.toggle("on", Number(node.dataset.point) === active);
  for (const node of svg.querySelectorAll(".team")) node.setAttribute("opacity", fade(Number(node.dataset.point)));
  if (camera.lift > 0) drawColor();
  drawChanges();
  drawDetail();
}
// The nearest spot in sight under the mouse. Checked by distance, because the drawing may be moving.
function spotUnder(event) {
  const box = svg.getBoundingClientRect(), x = (event.clientX - box.left) * SIZE / box.width, y = (event.clientY - box.top) * SIZE / box.height;
  let best = null, least = 46 * Math.min(1.2, zoom());
  seen.forEach((shown, i) => {
    const spot = place(i % 5, Math.floor(i / 5)), away = Math.hypot(spot[0] - x, spot[1] - y);
    if (shown && away < least) [best, least] = [i, away];
  });
  return best;
}
const stage = $("#stage");
const fingers = new Map(); // Where each finger or the mouse button is held.
stage.addEventListener("pointerdown", event => {
  if (state.axes !== "solid" || event.button || event.target.closest("button")) return;
  fingers.set(event.pointerId, [event.clientX, event.clientY]);
  if (event.pointerType === "mouse") event.preventDefault();
});
stage.addEventListener("pointermove", event => {
  pointing = true;
  const held = fingers.get(event.pointerId);
  if (!held) {
    const spot = spotUnder(event);
    // On the terrain, leaving a spot lets it move again. Flat, the last spot stays.
    if (spot !== null || state.axes === "solid") activate(spot);
    return;
  }
  const [dx, dy] = [event.clientX - held[0], event.clientY - held[1]];
  if (!dragging && Math.hypot(dx, dy) < 4) return;
  if (!dragging) {
    dragging = true;
    stage.setPointerCapture(event.pointerId);
    activate(null);
  }
  const others = [...fingers].filter(([id]) => id !== event.pointerId).map(([, spot]) => spot);
  fingers.set(event.pointerId, [event.clientX, event.clientY]);
  if (others.length) {
    const apart = spot => Math.hypot(spot[0] - others[0][0], spot[1] - others[0][1]);
    return zoomBy(apart([event.clientX, event.clientY]) / Math.max(1, apart(held)));
  }
  orbit(dx * 0.008, dy * 0.006);
});
function orbit(yaw, pitch) {
  if (state.move === "fly") look = { yaw: look.yaw - yaw, pitch: Math.min(0.9, Math.max(-0.3, look.pitch + pitch)) };
  else home = { ...home, yaw: home.yaw + yaw, pitch: Math.min(1.5, Math.max(0.12, home.pitch + pitch)) };
  if (state.move === "still") glide(0, 0);
}
function zoomBy(factor) {
  if (state.move === "fly") return;
  home = { ...home, scale: Math.min(300, Math.max(80, home.scale * factor)) };
  if (state.move === "still") glide(0, 0);
}
for (const type of ["pointerup", "pointercancel"]) stage.addEventListener(type, event => {
  const tapped = fingers.delete(event.pointerId) && !dragging;
  if (!fingers.size) dragging = false;
  if (type === "pointerup" && (tapped || state.axes !== "solid")) activate(spotUnder(event) ?? (state.axes === "solid" ? null : active));
});
stage.addEventListener("wheel", event => {
  if (state.axes !== "solid" || state.move === "fly") return;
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
svg.addEventListener("focusin", event => { if (event.target.dataset?.point && state.move === "still") activate(Number(event.target.dataset.point)); });
function leave(event) {
  if (event.pointerType !== "mouse" || dragging) return;
  pointing = false;
  activate(null);
}
stage.addEventListener("pointerleave", leave);
// Redrawing removes what is under the mouse, and then the browser may not say that it left.
document.addEventListener("pointermove", event => { if (pointing && !stage.contains(event.target)) leave(event); });
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => { colors = null; redraw(); });

stage.tabIndex = -1;
prepare();
glide(0);
drawFamilies();
new ResizeObserver(() => {
  const panel = stage.parentElement.clientWidth;
  stage.parentElement.style.setProperty("--panel", `${panel}px`);
  halfWidth = SIZE / 2 * panel / stage.clientWidth;
  redraw();
}).observe(stage);
