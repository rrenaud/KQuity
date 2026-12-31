// Icons for workers, upgrades and deaths, copied from the periodic table of upgrades.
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
