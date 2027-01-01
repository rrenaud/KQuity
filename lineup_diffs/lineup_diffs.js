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
let opened = null; // The warrior count whose exact lineups are listed, as "spot:warriors".

const key = (s, w) => 9 * (w + 4) + s + 4;
const signed = n => n > 0 ? `+${n}` : n < 0 ? `−${-n}` : "0";
const total = numbers => numbers.reduce((sum, n) => sum + n, 0);
const plural = (n, word) => `${n} ${word}${n === 1 ? "" : "s"}`;

// When they have no warriors and you have two or more, it matters whether you hold all three warrior gates.
// The data has both cases for each lead, and last for all those with equal speed.
const lockoutsOf = (view, lead) => view.lockouts.slice(2 * lead, 2 * lead + 2).map(([moments, wins, games, error, seenError], n) => ({ name: n ? "Not locked out" : "Locked out", moments, wins, games, error, seenError })).filter(({ moments }) => moments);

// The matchups at each square. The data holds each pair once, and here it is seen from both sides.
function collect() {
  const view = views[`${state.cohort} ${state.map}`];
  pairs = lineups.map(() => []);
  squares = Array.from({ length: 81 }, (_, i) => ({ speed: i % 9 - 4, warriors: Math.floor(i / 9) - 4, moments: 0, wins: 0, games: view.leadGames[i], error: view.leadError[i], moves: i < 36 ? [] : view.moves[i - 36], matchups: [] }));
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
  // Each lead split by how many warriors you have, in the order of the data.
  let level = 0;
  for (const square of squares) {
    square.levels = [];
    for (let own = Math.max(0, square.warriors); own <= Math.min(4, 4 + square.warriors); own++, level++) {
      const matchups = square.matchups.filter(({ you }) => warriors[you] === own);
      if (matchups.length) square.levels.push({ own, other: own - square.warriors, matchups, moments: total(matchups.map(pair => pair.moments)), wins: total(matchups.map(pair => pair.wins)), games: view.levelGames[level], error: view.levelError[level], seenError: view.levelSeenError[level], split: own > 1 && own === square.warriors ? lockoutsOf(view, square.games ? key(square.speed, own) - 54 : 0) : [] });
    }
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
// How usual a spot is, on the same dial as on the upgrade landscape. Here it is a share of events.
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
const whole = share => share < 0.5 ? "&lt;1" : share.toFixed(0);
// Shares as bars from zero, with their ranges. The longest range fills the width.
function seenCells(rows) {
  const top = Math.max(...rows.map(({ share, error }) => ends(share, error ?? 0)[1]));
  return rows.map(({ share, error }) => {
    const [from, to] = ends(share, error ?? 0);
    return `<td class="ranged" title="${share.toFixed(1)}% of this spot${error === null ? "" : `, 95% range ${from.toFixed(1)} to ${to.toFixed(1)}%`}"><span>${whole(share)}%</span><span class="range"><i class="bar" style="width:${(97 * share / top).toFixed(1)}%"></i>${error === null ? "" : `<i class="whisker" style="left:${(97 * from / top).toFixed(1)}%;right:${(100 - 97 * to / top).toFixed(1)}%"></i>`}</span></td>`;
  });
}
const rangeNote = (line, more = "") => `<p class="ranges">Whiskers are 95% ranges.${line === null ? "" : ` The line is ${line === 50 ? "an even game" : `the ${line.toFixed(1)}% above`}.`}${more}</p>`;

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

// What changes next from a lead, as one bar: for you, for them, or the game ends.
function nextHtml({ moves }) {
  const all = total(moves);
  if (all < MIN_MOVES) return "";
  const parts = [["won", "You win", moves[9]], ["you", "You gain", total(moves.slice(5, 9))], ["them", "They gain", total(moves.slice(0, 4))], ["lost", "They win", moves[10]]].map(([kind, name, n]) => ({ kind, name, share: 100 * n / all }));
  return `<div class="next"><h3>What changes next</h3><div>${parts.map(({ kind, name, share }) => `<i class="${kind}" style="width:${share.toFixed(2)}%" title="${name}: ${share.toFixed(1)}%"></i>`).join("")}</div><p>${parts.map(({ kind, name, share }) => `<span><i class="${kind}"></i>${name} ${whole(share)}%</span>`).join("")}</p></div>`;
}

// What each upgrade adds to an even game, with one scale for all games and maps, and how much a lockout adds.
const PIXELS = 3.6; // For each point.
function drawRule() {
  const box = $("#rule"), view = views[`${state.cohort} ${state.map}`];
  box.hidden = state.show !== "surface";
  if (box.hidden) return;
  // A range as wide as this says little.
  const known = view.steps.map(step => step && step[1] <= 5 ? step : null);
  const top = PIXELS * 20 + 18, bottom = PIXELS * Math.max(10, ...known.map(step => step ? step[1] - step[0] : 0));
  const bars = (name, type, steps) => `<div class="steps"><h3>${name}<span class="lineup">${glyph(type, false)}</span></h3><div class="bars" style="height:${(top + bottom + 38).toFixed(0)}px">${steps.map((step, n) => {
    const order = ["1st", "2nd", "3rd", "4th"][n];
    if (!step) return `<div title="Too few games"><b style="top:${top - 20}px">–</b><span>${order}</span></div>`;
    const [points, error] = step, at = value => top - PIXELS * value;
    return `<div title="${order} ${type === 1 ? "speed" : "warrior"}: ${points > 0 ? "+" : "−"}${Math.abs(points).toFixed(1)} points, 95% range ${(points - error).toFixed(1).replace("-", "−")} to ${(points + error).toFixed(1).replace("-", "−")}">` +
      `<i class="${points < 0 ? "down" : ""}" style="top:${Math.min(top, at(points)).toFixed(1)}px;height:${(PIXELS * Math.abs(points)).toFixed(1)}px"></i><i class="reach" style="top:${at(points + error).toFixed(1)}px;height:${(2 * PIXELS * error).toFixed(1)}px"></i>` +
      `<b style="top:${(points < 0 ? at(points - error) + 2 : at(points + error) - 20).toFixed(1)}px">${points > 0 ? "+" : "−"}${Math.abs(points).toFixed(0)}</b><span>${order}</span></div>`;
  }).join("")}<em style="top:${top}px"></em></div></div>`;
  const lockouts = lockoutsOf(view, 27).map((pair, n) => {
    const rate = rateOf(pair), [from, to] = rate === null ? [] : ends(rate, pair.error);
    return `<div class="rate"${rate === null ? ' title="Too few games"' : ` title="${rate.toFixed(1)}%, 95% range ${from.toFixed(1)} to ${to.toFixed(1)}%"`}><span>${n ? "Not all gates" : "Locked out"}</span><div>${rate === null ? "" : `<i style="width:${rate.toFixed(1)}%"></i><i class="reach" style="left:${from.toFixed(1)}%;width:${(to - from).toFixed(1)}%"></i>`}<em></em></div><b>${rate === null ? "–" : `${rate.toFixed(0)}%`}</b></div>`;
  }).join("");
  box.innerHTML = `<div class="adds"><h2>What each upgrade adds</h2><p>Points of win rate, from an even game. Add up each team’s upgrades and compare.</p><div class="both">${bars("Warriors", 2, known.slice(0, 4))}${bars("Speed", 1, known.slice(4))}</div></div>` +
    `<div class="lockout"><h2>The exception: lockout</h2><p>They have no warriors and cannot make any: you have two or more, and hold all three warrior gates.</p>${lockouts}<p class="ranges">How often you win at equal speed. The line is an even game.</p></div>`;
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
    $("#detail").innerHTML = "<h2>Pick a spot</h2><p>Drag to turn the surfaces. Point at a spot to see which lineups end up there, and where the lead goes next. Click to hold it.</p><p>Height and color are how often you win. The thick line is an even game.</p><p>A speed warrior counts as both.</p><p>Behind in warriors? Read it as the other team: if they win 61%, you win 39%.</p>";
    return;
  }
  const square = squares[active], { rate, error, games, moments, share } = square;
  // One row for each warrior count, and the exact lineups under the one that is open. They share their scales.
  const entries = square.levels.flatMap(level => {
    const split = level.split.map(pair => ({ pair, name: pair.name }));
    if (opened !== `${active}:${level.own}`) return [{ level, pair: level }, ...split];
    const sorted = [...level.matchups].sort((a, b) => b.moments - a.moments);
    return [{ level, pair: level, open: true }, ...split, ...sorted.filter((pair, n) => n < 3 || pair.moments >= RARE_MATCHUP * level.moments).map(pair => ({ pair })), { rest: sorted.filter((pair, n) => n >= 3 && pair.moments < RARE_MATCHUP * level.moments) }];
  });
  const drawn = entries.filter(({ pair }) => pair);
  // Too few games say little about how far off they are.
  const seen = seenCells(drawn.map(({ pair }) => ({ share: 100 * pair.moments / moments, error: rate === null ? null : pair.seenError })));
  const wins = winCells(drawn.map(({ pair }) => ({ rate: rateOf(pair), error: pair.error })), rate);
  const count = (n, side) => `<span class="count ${side}"><b>${n}</b>${glyph(2, false)}</span>`;
  const rows = entries.map(({ level, pair, open, rest, name }) => {
    if (rest) return rest.length ? `<tr class="rare"><td colspan="2">${plural(rest.length, "rarer matchup")}</td><td class="ranged"><span>${whole(100 * total(rest.map(pair => pair.moments)) / moments)}%</span></td><td></td></tr>` : "";
    const n = drawn.findIndex(entry => entry.pair === pair);
    if (name) return `<tr class="split"><td colspan="2">${name}</td>${seen[n]}${wins[n]}</tr>`;
    if (!level) return `<tr class="exact"><td>${lineupHtml(pair.you, pair.them, "you")}</td><td>${lineupHtml(pair.them, pair.you, "them")}</td>${seen[n]}${wins[n]}</tr>`;
    return `<tr class="level${open ? " open" : ""}" data-level="${level.own}"><td><button type="button" aria-expanded="${!!open}" aria-label="${plural(level.own, "warrior")} against ${level.other}: exact lineups">${count(level.own, "you")}</button></td><td>${count(level.other, "them")}</td>${seen[n]}${wins[n]}</tr>`;
  }).join("");
  $("#detail").innerHTML = `<div class="top"><div>${bigHtml(rate, error)}<p>${describe(square)}<br>${games.toLocaleString()} games, ${share >= 0.001 ? (100 * share).toFixed(1) : "under 0.1"}% of events</p></div>${dialHtml(share)}</div>${nextHtml(square)}` +
    `<table class="levels"><thead><tr><th>Your warriors</th><th>Theirs</th><th class="ranged">Seen</th><th class="ranged">Wins</th></tr></thead><tbody>${rows}</tbody></table>${rate === null ? "" : rangeNote(square.levels.some(level => level.error) ? rate : null, `${square.levels.some(level => level.split.length) ? "<br>Locked out: you hold all three warrior gates." : ""}<br>${held ? "Click a row for its exact lineups." : "Click the spot, then a row, for its exact lineups."}`)}`;
}

const keyOf = button => button.dataset.i.includes("-") ? button.dataset.i : Number(button.dataset.i);
const cellOf = event => { const cell = event.target.closest("#board button"); return cell ? keyOf(cell) : null; };
function mark() {
  if (state.show === "surface") label();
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
  $("#lede").textContent = state.show === "typical" ? `${state.size === "8" ? "Eight" : "Ten"} typical lineups against each other. Cancel out what both teams have, and see how often what is left wins.` : "How often you win, by how far ahead you are in speed and warriors. Bigger dots come up more often. Along the thick line, one makes up for the other.";
  drawRule();
  drawBoard();
  drawCommon();
  const onTable = state.show === "typical";
  $("#foot").innerHTML = `From ${views[`${state.cohort} ${state.map}`].games.toLocaleString()} games. ${typicalNote()}<b>Win rate</b> is how often the team with that ${onTable ? "lineup" : "lead"} went on to win, counted at every event of the matchup. Teams with more upgrades are often already ahead in other ways, so a bigger lead does not cause all of the extra wins. ${onTable ? "" : "<b>What each upgrade adds</b> is fitted to all matchups at once. Adding it up explains about 99% of how much they differ. A fourth warrior is rare, and leaves nobody for berries or the snail. The ground between spots is filled in. It is faded where a spot is rare. The <b>arcs</b> are the next change in either lead, whichever team it comes from: an upgrade or a death. Where there are few games, its height leans toward how those lineups do against everyone. "}A dash means fewer than ${MIN_GAMES} games. The <b>95% ranges</b> treat each game as one result, however many events it has. They do not allow for the same players being in many games, so the true ranges are a little wider. Faint workers in a matchup cancel out: both teams have one. Plain drones are always faint, as they have no upgrade to compare.`;
}

$("#key").innerHTML = NAMES.map((name, type) => `<span><span class="lineup"><span class="${type ? "" : "plain"}">${glyph(type, false)}</span></span>${name}</span>`).join("") + "<span>Faint: cancels out</span>";

$("#detail").addEventListener("click", event => {
  const row = event.target.closest(".level");
  if (!row) return;
  const id = `${active}:${row.dataset.level}`, typed = document.activeElement?.closest(".level");
  opened = opened === id ? null : id;
  drawDetail();
  // The row was drawn again, so put the keyboard back on it.
  if (typed) $(`#detail .level[data-level="${row.dataset.level}"] button`).focus({ preventScroll: true });
});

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
