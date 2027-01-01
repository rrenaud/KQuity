// Every matchup of two lineups, put where its difference in speed and in warriors says.
const $ = selector => document.querySelector(selector);
const COHORT_NAMES = { qf: "Quality-filtered", tournament: "Tournament", late_tournament: "Late tournament" };
const MAP_NAMES = { overall: "All maps", day: "Day", night: "Night", dusk: "Dusk", twilight: "Twilight" };
const FULL_COLOR = 25; // Points away from 50% where the color is strongest.
const MIN_GAMES = 100;
// Matchups and variations too rare to show on their own, by their share of a spot and their seconds per game.
// They are added up in one line instead.
const RARE_MATCHUP = 0.05, RARE_SECONDS = 1;
const SIZES = { 8: "8 lineups", 10: "10 lineups" };
const SHOWS = { surface: "Surfaces", typical: "Typical lineups" };
const { lineups, views } = MATCHUPS; // A lineup counts drones, speed drones, warriors and speed warriors.
const speed = lineups.map(([, s, , both]) => s + both), warriors = lineups.map(([, , w, both]) => w + both);
const state = { show: "surface", size: "8", cohort: "qf", map: "overall" };
// What is being read: a square's key, from either table, or a lineup on its own.
let active = null, held = false, squares = [], pairs = [];

const key = (s, w) => 9 * (w + 4) + s + 4;
const signed = n => n > 0 ? `+${n}` : n < 0 ? `−${-n}` : "0";
const plural = (n, word) => `${n} ${word}${n === 1 ? "" : "s"}`;

// The matchups at each square. The data holds each pair once, and here it is seen from both sides.
function collect() {
  const view = views[`${state.cohort} ${state.map}`];
  pairs = lineups.map(() => []);
  squares = Array.from({ length: 81 }, (_, i) => ({ speed: i % 9 - 4, warriors: Math.floor(i / 9) - 4, moments: 0, wins: 0, games: view.leadGames[i], error: view.leadError[i], matchups: [] }));
  let at = 0;
  const add = (you, them, moments, wins, games) => {
    const error = view.winsError[at], seenError = view.seenError[at];
    const square = squares[key(speed[you] - speed[them], warriors[you] - warriors[them])];
    square.moments += moments;
    square.wins += wins;
    square.matchups.push(pairs[you][them] = { you, them, moments, wins, games, error, seenError });
  };
  for (let a = 0; a < lineups.length; a++) for (let b = a; b < lineups.length; b++, at++) {
    const moments = view.moments[at], wins = view.wins[at], games = view.matchupGames[at];
    if (!moments) continue;
    add(a, b, moments, wins, games);
    if (a !== b) add(b, a, moments, moments - wins, games);
  }
  const events = squares.reduce((sum, { moments }) => sum + moments, 0);
  for (const square of squares) {
    square.share = square.moments / events;
    square.rate = square.games >= MIN_GAMES ? 100 * square.wins / square.moments : null;
    square.matchups.sort((a, b) => b.moments - a.moments);
  }
}

const tint = rate => `color-mix(in oklab, var(${rate < 50 ? "--below" : "--above"}) ${Math.min(100, Math.abs(rate - 50) / FULL_COLOR * 100).toFixed(1)}%, var(--mid))`;
function describe({ speed, warriors }) {
  const you = [], them = [];
  (speed > 0 ? you : them).push(speed && `${Math.abs(speed)} speed`);
  (warriors > 0 ? you : them).push(warriors && plural(Math.abs(warriors), "warrior"));
  const [yours, theirs] = [you, them].map(list => list.filter(Boolean).join(" and "));
  return [yours && `You lead by ${yours}.`, theirs && `They lead by ${theirs}.`].filter(Boolean).join(" ") || "Same speed and same warriors on both teams.";
}

const NAMES = ["drone", "speed drone", "warrior", "speed warrior"];
const nameOf = lineup => lineups[lineup].map((n, type) => n && plural(n, NAMES[type])).filter(Boolean).join(", ");
const rateOf = pair => pair && pair.games >= MIN_GAMES ? 100 * pair.wins / pair.moments : null;
const shown = (rate, digits = 0) => rate === null ? "–" : rate.toFixed(digits);
const ends = (rate, error) => [Math.max(0, rate - error), Math.min(100, rate + error)];
const bigHtml = (rate, error) => `<div class="big">${rate === null ? "–<small>too few games</small>" : `${rate.toFixed(1)}%<small>wins${error ? `, ± ${error.toFixed(1)}` : ""}</small>`}</div>`;

// Win rates with their 95% ranges, all on one scale that also has room for the line to compare them with.
function winCells(rows, line, digits = 0) {
  const known = rows.filter(({ rate }) => rate !== null).map(({ rate, error }) => ends(rate, error));
  const low = Math.min(line ?? 100, ...known.map(([from]) => from)), high = Math.max(line ?? 0, ...known.map(([, to]) => to));
  const at = rate => (high > low ? 3 + 94 * (rate - low) / (high - low) : 50).toFixed(1);
  return rows.map(({ rate, error }) => {
    if (rate === null) return '<td class="ranged"><span>–</span></td>';
    // Two teams with the same lineup win half each, and there is nothing to measure.
    if (!error) return `<td class="ranged"><span>${rate.toFixed(digits)}</span>${rows.some(row => row.error) ? `<span class="range"><i class="line" style="left:${at(line)}%"></i></span>` : ""}</td>`;
    const [from, to] = ends(rate, error);
    return `<td class="ranged" title="${rate.toFixed(1)}%, 95% range ${from.toFixed(1)} to ${to.toFixed(1)}%"><span>${rate.toFixed(digits)}</span><span class="range"><i class="line" style="left:${at(line)}%"></i><i class="whisker" style="left:${at(from)}%;right:${(100 - at(to)).toFixed(1)}%"></i><i class="dot" style="left:${at(rate)}%"></i></span></td>`;
  });
}
// Shares as bars from zero, with their ranges. The longest range fills the width.
function seenCells(rows) {
  const top = Math.max(...rows.map(({ share, error }) => ends(share, error ?? 0)[1]));
  return rows.map(({ share, error }) => {
    const [from, to] = ends(share, error ?? 0);
    return `<td class="ranged" title="${share.toFixed(1)}% of this spot${error === null ? "" : `, 95% range ${from.toFixed(1)} to ${to.toFixed(1)}%`}"><span>${share.toFixed(0)}%</span><span class="range"><i class="bar" style="width:${(97 * share / top).toFixed(1)}%"></i>${error === null ? "" : `<i class="whisker" style="left:${(97 * from / top).toFixed(1)}%;right:${(100 - 97 * to / top).toFixed(1)}%"></i>`}</span></td>`;
  });
}
const rangeNote = line => `<p class="ranges">Whiskers are 95% ranges.${line === null ? "" : ` The line is ${line === 50 ? "an even game" : `the ${line.toFixed(1)}% above`}.`}</p>`;

// The typical lineups, from the one that does worst against the others to the one that does best, over all games.
collect();
const typicals = Object.fromEntries(Object.entries(MATCHUPS.typical).map(([size, { lineups: chosen }]) => {
  const strength = you => chosen.reduce((sum, them) => sum + rateOf(pairs[you][them]), 0);
  return [size, [...chosen].sort((a, b) => strength(a) - strength(b))];
}));
let typical = typicals[state.size];

// Seconds that one team spends in each lineup in an average game.
function secondsPerGame() {
  const { games } = views[`${state.cohort} ${state.map}`];
  return FORMATION_TIMES[state.cohort][state.map].map(slices => slices.reduce((sum, time) => sum + time, 0) / games / 2);
}
const total = numbers => numbers.reduce((sum, n) => sum + n, 0);
const time = seconds => seconds < 0.5 ? "under 1 s" : `${seconds.toFixed(0)} s`;
const clock = seconds => `${Math.floor(Math.round(seconds) / 60)}:${String(Math.round(seconds) % 60).padStart(2, "0")}`;

// What one lineup has that the other does not. Plain drones go without saying.
const leftover = (own, other) => [3, 2, 1].map(type => glyph(type, false).repeat(Math.max(0, lineups[own][type] - lineups[other][type]))).join("");
const leftHtml = (own, other, side) => { const icons = leftover(own, other); return icons ? `<span class="lead ${side}">${icons}</span>` : "<span></span>"; };
const headHtml = (lineup, side) => `<button type="button" class="head ${side}" data-i="${lineup}" aria-label="${nameOf(lineup)}">${[3, 2, 1, 0].map(type => glyph(type, false).repeat(lineups[lineup][type])).join("")}</button>`;
// The characters, from plain drone to speed warrior, as on the upgrade landscape.
const workerType = ([, isWarrior, hasSpeed]) => 2 * isWarrior + hasSpeed;
const teamHtml = lineup => [...FORMATION_DATA.lineups[lineup]].sort((a, b) => workerType(a) - workerType(b)).map(worker =>
  `<span class="worker"><img alt="" src="${FORMATION_DATA.sprites[worker[0]][worker[1] ? "warrior" : "drone"]}">${worker[2] ? GLYPHS[1] : ""}</span>`).join("");
function drawTypical() {
  $("#board").style.setProperty("--n", typical.length - 1);
  const columns = typical.slice(0, -1), rows = typical.slice(1).reverse();
  let html = '<div class="corner"><span>You ↓</span><span>Them →</span></div>' + columns.map(them => headHtml(them, "them")).join("");
  for (const you of rows) {
    html += headHtml(you, "you");
    for (const them of columns) {
      // The other half is the same matchups seen from the other side.
      if (typical.indexOf(them) >= typical.indexOf(you)) { html += '<div class="cell none"></div>'; continue; }
      const rate = rateOf(pairs[you][them]);
      html += `<button type="button" class="cell" data-i="${you}-${them}" style="--tint:${rate === null ? "var(--mid)" : tint(rate)}" aria-label="${nameOf(you)} against ${nameOf(them)}: ${rate === null ? "too few games" : `wins ${shown(rate)}%`}">` +
        `${leftHtml(you, them, "you")}${leftHtml(them, you, "them")}<b>${shown(rate)}</b></button>`;
    }
  }
  $("#board").innerHTML = html;
}

function drawBoard() {
  $("#board").className = state.show;
  $("#detail").className = `box ${state.show === "typical" ? "typical" : "surface"}-detail`;
  drawSurfaces();
  ({ surface: () => { $("#board").innerHTML = ""; }, typical: drawTypical })[state.show]();
  mark();
}

// A lineup's workers, upgrades first. Those the other team matches are faint, and so are plain drones, which have nothing to match.
function lineupHtml(own, other, side) {
  const workers = [3, 2, 1, 0].flatMap(type => Array.from({ length: lineups[own][type] }, (_, n) => `<span class="${other === null ? type ? "" : "plain" : !type || n < lineups[other][type] ? "same" : ""}">${glyph(type, false)}</span>`));
  const name = nameOf(own);
  return `<span class="lineup ${side}" role="img" aria-label="${name}" title="${name}">${workers.join("")}</span>`;
}
// How a lineup does against each typical one, or how a matchup does on each map.
function typicalDetail() {
  if (active === null) return "<h2>Pick a matchup</h2><p>Point at a square to see one lineup against another, or at a lineup to see how it does against all of them. Click to hold it.</p><p>Blue is what you have that they do not, and orange is what they have that you do not. The rest cancels out.</p><p>Lineups further right and further up win more.</p>";
  const [you, them] = String(active).split("-").map(Number), { games: all } = views[`${state.cohort} ${state.map}`];
  if (them === undefined) {
    const seconds = secondsPerGame();
    const wins = winCells(typical.map(other => other === you ? { rate: 50, error: 0 } : { rate: rateOf(pairs[you][other]), error: pairs[you][other]?.error }), 50);
    return `<div class="full">${lineupHtml(you, null, "you")}</div><p>${nameOf(you)}<br>A team has this ${(100 * seconds[you] / total(seconds)).toFixed(0)}% of the time.</p>` +
      `<table><thead><tr><th>Against</th><th>Games</th><th class="ranged">Wins</th></tr></thead><tbody>${typical.map((other, n) => `<tr><td>${lineupHtml(other, null, "them")}</td><td>${(pairs[you][other]?.games ?? 0).toLocaleString()}</td>${wins[n]}</tr>`).join("")}</tbody></table>${rangeNote(50)}`;
  }
  const pair = pairs[you][them], rate = rateOf(pair), at = pairIndex(you, them);
  const rows = Object.entries(MAP_NAMES).map(([map, name]) => {
    const view = views[`${state.cohort} ${map}`], games = view.matchupGames[at], moments = view.moments[at], wins = you < them ? view.wins[at] : moments - view.wins[at];
    return { map, name, games, rate: rateOf({ games, moments, wins }), error: view.winsError[at] };
  }), wins = winCells(rows, rate, 1);
  const maps = rows.map(({ map, name, games }, n) => `<tr${map === state.map ? ' class="on"' : ""}><td>${name}</td><td>${games.toLocaleString()}</td>${wins[n]}</tr>`).join("");
  return bigHtml(rate, pair?.error) +
    `<div class="full">${lineupHtml(you, them, "you")}<small>vs</small>${lineupHtml(them, you, "them")}</div><p>In ${((pair?.games ?? 0) / all * 100).toFixed(0)}% of games at some point, either way round.</p>` +
    `<table><thead><tr><th>Map</th><th>Games</th><th class="ranged">Wins</th></tr></thead><tbody>${maps}</tbody></table>${rangeNote(rate)}`;
}
// Where a pair is in the data, which goes row by row through the half with the second no earlier than the first.
function pairIndex(a, b) {
  const [first, second] = a < b ? [a, b] : [b, a];
  return first * lineups.length - first * (first - 1) / 2 + second - first;
}
// What a team has during an average game: each typical lineup, and the ones close to it.
function drawCommon() {
  const box = $("#common");
  box.hidden = state.show !== "typical";
  if (box.hidden) return;
  const { closest } = MATCHUPS.typical[state.size], { games } = views[`${state.cohort} ${state.map}`];
  const seconds = secondsPerGame(), stays = FORMATION_TIMES.stays[state.cohort][state.map], slices = FORMATION_TIMES[state.cohort][state.map];
  const all = slices[0].map((_, slice) => total(slices.map(times => times[slice])));
  const rows = typical.map(lineup => {
    const variations = lineups.map((_, i) => i).filter(i => i !== lineup && closest[i] === lineup && seconds[i] > 0).sort((a, b) => seconds[b] - seconds[a]);
    return { lineup, variations, extra: total(variations.map(i => seconds[i])) };
  }).sort((a, b) => seconds[b.lineup] + b.extra - seconds[a.lineup] - a.extra);
  const widest = Math.max(...rows.map(({ lineup, extra }) => seconds[lineup] + extra));
  box.innerHTML = `<h2>What you see in a game</h2><p>An average game lasts ${clock(total(seconds))}. This is how one team spends it. Every other lineup counts as a variation of the typical one it is closest to.</p>` +
    `<div class="scroll"><table><thead><tr><th>Lineup</th><th>Time per game, with variations</th><th>Exactly this <span class="bar"><i></i></span></th><th>Comes up</th><th>Lasts</th><th>Share of teams, start to 3:00+</th><th>Variations <span class="bar"><i class="more"></i></span></th></tr></thead><tbody>` +
    rows.map(({ lineup, variations, extra }) => {
      // How many teams have it at each point of the game, among games still going.
      const shares = slices[lineup].map((time, slice) => all[slice] ? time / all[slice] : 0), top = Math.max(...shares);
      const shape = shares.map((share, slice) => `<i style="height:${(100 * share / top).toFixed(0)}%" title="${clock(slice * FORMATION_TIMES.slice)}${slice === shares.length - 1 ? " and later" : ""}: ${(100 * share).toFixed(1)}% of teams"></i>`).join("");
      const main = variations.filter(i => seconds[i] >= RARE_SECONDS), rest = variations.slice(main.length);
      return `<tr><td><div class="team" role="img" aria-label="${nameOf(lineup)}" title="${nameOf(lineup)}">${teamHtml(lineup)}</div></td>` +
        `<td><div class="bar"><i style="width:${(62 * seconds[lineup] / widest).toFixed(1)}%"></i><i class="more" style="width:${(62 * extra / widest).toFixed(1)}%"></i><b>${time(seconds[lineup] + extra)}</b></div></td>` +
        `<td>${time(seconds[lineup])}</td><td>${(stays[lineup] / games / 2).toFixed(1)}×</td><td>${stays[lineup] ? time(seconds[lineup] * games * 2 / stays[lineup]) : "–"}</td><td><div class="shape">${shape}</div></td>` +
        `<td><div class="variations">${main.map(i => `<span>${lineupHtml(i, lineup, "")}${time(seconds[i])}</span>`).join("")}${rest.length ? `<span class="rest">${rest.length} rare, ${time(total(rest.map(i => seconds[i])))}</span>` : ""}</div></td></tr>`;
    }).join("") + "</tbody></table></div>";
}
function drawDetail() {
  if (String(active).includes(":")) { $("#detail").innerHTML = againstDetail(); return; }
  if (state.show === "typical") { $("#detail").innerHTML = typicalDetail(); return; }
  if (active === null) {
    $("#detail").innerHTML = "<h2>Pick a spot</h2><p>Drag to turn the surfaces. Point at a spot to see which lineups end up there. Click to hold it.</p><p>Height and color are how often you win. The thick line is an even game.</p><p>A speed warrior counts as both.</p><p>Behind in warriors? Read it as the other team: if they win 61%, you win 39%.</p>";
    return;
  }
  const square = squares[active], { rate, error, games, matchups, moments, share } = square;
  const common = matchups.filter((pair, n) => n < 3 || pair.moments >= RARE_MATCHUP * moments), rare = matchups.slice(common.length);
  const sum = (name, pairs) => total(pairs.map(pair => pair[name]));
  // Too few games say little about how far off they are.
  const seen = seenCells(common.map(pair => ({ share: 100 * pair.moments / moments, error: rate === null ? null : pair.seenError })));
  const wins = winCells(common.map(pair => ({ rate: rateOf(pair), error: pair.error })), rate);
  const rows = common.map(({ you, them }, n) => `<tr><td>${lineupHtml(you, them, "you")}</td><td>${lineupHtml(them, you, "them")}</td>${seen[n]}${wins[n]}</tr>`).join("");
  $("#detail").innerHTML = `${bigHtml(rate, error)}<p>${describe(square)}<br>${games.toLocaleString()} games, ${share >= 0.001 ? (100 * share).toFixed(1) : "under 0.1"}% of all events</p>` +
    `<table><thead><tr><th>You</th><th>Them</th><th class="ranged">Seen</th><th class="ranged">Wins</th></tr></thead><tbody>${rows}${rare.length ? `<tr class="rare"><td colspan="2">${plural(rare.length, "rarer matchup")} together</td><td class="ranged"><span>${(100 * sum("moments", rare) / moments).toFixed(0)}%</span></td><td class="ranged"><span>${shown(rateOf({ games: sum("games", rare), wins: sum("wins", rare), moments: sum("moments", rare) }))}</span></td></tr>` : ""}</tbody></table>${rate === null ? "" : rangeNote(common.some(pair => pair.error) ? rate : null)}`;
}

const keyOf = button => button.dataset.i.includes("-") ? button.dataset.i : Number(button.dataset.i);
const cellOf = event => { const cell = event.target.closest("#board button"); return cell ? keyOf(cell) : null; };
function mark() {
  if (state.show === "surface") requestDraw();
  for (const cell of document.querySelectorAll("#board button")) {
    const i = keyOf(cell), part = String(active).split("-");
    cell.classList.toggle("on", i === active);
    // A matchup points out its two lineups, and a lineup its matchups.
    cell.classList.toggle("near", state.show === "typical" && active !== null && i !== active && (part[1] ? cell.matches(".head.you") && String(i) === part[0] || cell.matches(".head.them") && String(i) === part[1] : String(i).split("-").includes(part[0]) && cell.matches(".cell")));
    cell.classList.toggle("held", held && i === active);
    cell.setAttribute("aria-pressed", held && i === active);
  }
  drawDetail();
}
function pick(i) { if (!held && i !== active) { active = i; mark(); } }

function tabs(id, names) {
  $(`#${id}`).innerHTML = Object.entries(names).map(([value, name]) => `<button type="button" data-value="${value}" aria-pressed="${state[id] === value}">${name}</button>`).join("");
  $(`#${id}`).addEventListener("click", event => {
    const button = event.target.closest("button");
    if (!button) return;
    if (id === "show" && state.show !== button.dataset.value) active = null, held = false;
    state[id] = button.dataset.value;
    if (id === "size") {
      typical = typicals[state.size];
      active = null, held = false;
    }
        for (const other of button.parentNode.children) other.setAttribute("aria-pressed", other === button);
    redraw();
  });
}
const typicalNote = (seconds = secondsPerGame()) => `The <b>${state.size === "8" ? "eight" : "ten"} lineups</b> were picked by rule from all 35, to be common and different from each other. A team has one of them ${(100 * total(typical.map(i => seconds[i])) / total(seconds)).toFixed(0)}% of the time here. In all games, it is at most one speed or one warrior away from one of them ${(100 * MATCHUPS.typical[state.size].near).toFixed(0)}% of the time. `;
function redraw() {
  collect();
  if (state.show !== "typical" && active !== null && !String(active).includes(":") && !squares[active].moments) active = null, held = false;
  $("#lede").textContent = state.show === "typical" ? `${state.size === "8" ? "Eight" : "Ten"} typical lineups against each other. Cancel out what both teams have, and see how often what is left wins.` : "How often you win, by how far ahead you are in speed and warriors. Along the thick line, one makes up for the other.";
  drawBoard();
  drawCommon();
  const onTable = state.show === "typical";
  $("#foot").innerHTML = `From ${views[`${state.cohort} ${state.map}`].games.toLocaleString()} games. ${typicalNote()}<b>Win rate</b> is how often the team with that ${onTable ? "lineup" : "lead"} went on to win, counted at every event of the matchup. Teams with more upgrades are often already ahead in other ways, so a bigger lead does not cause all of the extra wins. ${onTable ? "" : "The ground between spots is filled in. Where there are few games it is faded, and leans toward how those lineups do against everyone. "}A dash means fewer than ${MIN_GAMES} games. The <b>95% ranges</b> treat each game as one result, however many events it has. They do not allow for the same players being in many games, so the true ranges are a little wider. Faint workers in a matchup cancel out: both teams have one. Plain drones are always faint, as they have no upgrade to compare.`;
}

$("#key").innerHTML = NAMES.map((name, type) => `<span><span class="lineup"><span class="${type ? "" : "plain"}">${glyph(type, false)}</span></span>${name}</span>`).join("") + "<span>Faint: cancels out</span>";

$("#board").addEventListener("pointerover", event => { if (event.pointerType === "mouse") pick(cellOf(event)); });
$("#board").addEventListener("pointerleave", event => { if (event.pointerType === "mouse") pick(null); });
$("#board").addEventListener("focusin", event => { if (event.target.matches(":focus-visible")) pick(cellOf(event)); });
$("#board").addEventListener("click", event => {
  const i = cellOf(event);
  if (i === null) return;
  held = !(held && i === active);
  active = i;
  mark();
});
addEventListener("keydown", event => { if (event.key === "Escape") { held = false; active = null; mark(); } });
tabs("show", SHOWS);
tabs("size", SIZES);
tabs("cohort", COHORT_NAMES);
tabs("map", MAP_NAMES);
redraw();
