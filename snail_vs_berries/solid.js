"use strict";
// The map as solid ground with WebGL: the higher, the more often Blue wins. Points are in the flat drawing's own
// units, so with the camera straight above and no lift, everything lands where the flat map has it.
const TALL = 2.7; // Height of a sure win, in hundreds of drawing units.
const ABOVE = { yaw: 0, pitch: Math.PI / 2, scale: 100, lift: 0, distance: 16, x: 0, y: 0, z: 0 };
let camera = { ...ABOVE }, home = { yaw: 0.45, pitch: 0.66, scale: 81, lift: 1, distance: 16, x: 0.36, y: 0, z: 0.6 };

const worldOf = (x, y) => [(x - FULL / 2) / 100, (HIGH / 2 - y) / 100];
function heightAt(x, y) {
  const percent = (x - LEFT) / WIDE * 100, berries = (BOTTOM - y) / ROW;
  if (percent < 0 || percent > 100 || berries < -0.5 || berries > 12.5) return 0;
  return (berries > 11.5 ? 100 : groundAt(percent, berries)) / 100 * TALL * camera.lift;
}
// Where a point shows up in the drawing, and how much bigger or smaller things there look. Must match the shader.
function project(x, y, z = 0) {
  const { yaw, pitch, lift, scale, distance } = camera, [u, v] = worldOf(x, y), a = u - camera.x, b = v - camera.y, h = z - camera.z * lift;
  const across = a * Math.cos(yaw) - b * Math.sin(yaw), along = a * Math.sin(yaw) + b * Math.cos(yaw);
  const near = -along * Math.cos(pitch) + h * Math.sin(pitch), size = scale / Math.max(0.05, 1 - lift * near / distance);
  return [FULL / 2 + across * size, HIGH / 2 - (along * Math.sin(pitch) + h * Math.cos(pitch)) * size, size / 100];
}
// The spot on the map under a point of the drawing: the first ground or floor that the view from the camera meets.
function groundUnder(x, y) {
  const { yaw, pitch, scale, distance } = camera, a = (x - FULL / 2) / scale, b = (HIGH / 2 - y) / scale;
  const at = near => {
    const size = 1 - near / distance, along = b * size * Math.sin(pitch) - near * Math.cos(pitch), across = a * size;
    return [FULL / 2 + 100 * (camera.x + across * Math.cos(yaw) + along * Math.sin(yaw)), HIGH / 2 - 100 * (camera.y - across * Math.sin(yaw) + along * Math.cos(yaw)), camera.z + near * Math.sin(pitch) + b * size * Math.cos(pitch)];
  };
  const under = near => { const [u, v, z] = at(near); return z <= heightAt(u, v); };
  for (let near = distance * 0.95; near > -2 * distance; near -= 0.04) if (under(near)) {
    let [low, high] = [near, near + 0.04];
    for (let i = 0; i < 8; i++) { const half = (low + high) / 2; under(half) ? low = half : high = half; }
    const [u, v] = at(low), onHive = u >= HIVE.left && u < LEFT && v >= HIVE.top && v <= HIVE.top + HIVE.high, onTrack = u >= LEFT && u <= LEFT + TRACK.wide && v >= TRACK.top && v <= TRACK.top + TRACK.high;
    return onHive || onTrack || heightAt(u, v) > 0 ? [u, v] : null;
  }
  return null;
}
// Whether anything stands between a point and the camera.
function seen(x, y, z) {
  if (camera.lift < 0.3) return true;
  const back = camera.distance * Math.cos(camera.pitch), [u, v] = worldOf(x, y), start = z + 0.05;
  const to = [camera.x - back * Math.sin(camera.yaw) - u, camera.y - back * Math.cos(camera.yaw) - v, camera.z + camera.distance * Math.sin(camera.pitch) - start];
  for (let t = 0.004; t < 1; t += 0.004) {
    const up = start + to[2] * t;
    if (up > TALL) return true;
    if (heightAt(x + 100 * to[0] * t, y - 100 * to[1] * t) > up) return false;
  }
  return true;
}

const ground = (canvas => {
  const gl = canvas.getContext("webgl2", { antialias: true, premultipliedAlpha: true });
  if (!gl) return null;
  const program = gl.createProgram();
  for (const [type, source] of [[gl.VERTEX_SHADER, `#version 300 es
in vec3 spot; in vec3 facts; in vec3 more;
uniform vec4 turn; uniform vec4 lens; uniform vec3 target; uniform vec2 page;
out float wins; out vec2 slope; out vec2 uv; flat out float kind;
void main() {
  wins = facts.x; slope = facts.yz; uv = more.xy; kind = more.z;
  vec2 p = spot.xy - target.xy;
  float z = (spot.z - target.z) * lens.z, x = p.x * turn.x - p.y * turn.y, y = p.x * turn.y + p.y * turn.x;
  float up = y * turn.w + z * turn.z, near = -y * turn.z + z * turn.w;
  gl_Position = vec4(vec2(x, up) * lens.x * 2.0 / page, -0.05 * near, 1.0 - lens.z * near / lens.y);
}`], [gl.FRAGMENT_SHADER, `#version 300 es
precision highp float;
in float wins; in vec2 slope; in vec2 uv; flat in float kind;
uniform vec3 bands[10]; uniform vec3 ink, side; uniform float lift, dot_, held, hot; uniform sampler2D picture;
out vec4 color;
void main() {
  vec3 sun = normalize(vec3(-0.45, -0.35, 0.82));
  float step_ = max(fwidth(wins), 1e-5), light = mix(1.0, 0.5 + 0.6 * max(0.0, dot(normalize(vec3(-slope, 1.0)), sun)), lift);
  vec3 paint;
  if (kind < 0.5) {
    paint = bands[int(clamp(floor(wins / 10.0), 0.0, 9.0))] * light;
    float level = floor(wins / 10.0 + 0.5) * 10.0, away = abs(wins - level) / step_, wide = (level == held ? 2.3 : level == hot ? 1.6 : level == 50.0 ? 1.2 : 0.5) * dot_;
    paint = mix(paint, ink, (1.0 - smoothstep(wide - 0.5, wide + 0.5, away)) * (level == held || level == 50.0 ? 1.0 : level == hot ? 0.75 : 0.4));
  } else if (kind < 1.5) paint = side;
  else if (kind < 2.5) paint = vec3(0.078, 0.31, 0.694);
  else if (kind < 3.5) paint = vec3(0.055, 0.22, 0.5);
  else paint = texture(picture, uv).rgb;
  color = vec4(paint, 1.0);
}`]]) {
    const shader = gl.createShader(type);
    gl.shaderSource(shader, source);
    gl.compileShader(shader);
    if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(shader));
    gl.attachShader(program, shader);
  }
  gl.linkProgram(program);
  gl.useProgram(program);
  const uniform = name => gl.getUniformLocation(program, name);

  const data = [], indices = [];
  const point = (x, y, wins, kind, slope = [0, 0], uv = [0, 0], high = wins) => data.push(...worldOf(x, y), high / 100 * TALL, wins, ...slope, ...uv, kind) / 9 - 1;
  const quad = (a, b, c, d) => indices.push(a, b, c, b, d, c);
  const rows = [-0.5, ...Array.from({ length: 45 }, (_, j) => j / 4), 11.5];
  const grid = rows.map(berries => Array.from({ length: 101 }, (_, percent) => {
    const across = groundAt(percent + 1, berries) - groundAt(percent - 1, berries), up = groundAt(percent, berries + 0.5) - groundAt(percent, berries - 0.5);
    return point(X(percent), Y(berries), groundAt(percent, berries), 0, [across / (WIDE / 50) * TALL, up / ROW * TALL]);
  }));
  grid.slice(1).forEach((row, j) => row.slice(1).forEach((_, i) => quad(grid[j][i], grid[j][i + 1], grid[j + 1][i], grid[j + 1][i + 1])));
  // Walls down to the floor.
  const wall = (line, kind) => {
    const pairs = line.map(([x, y, wins]) => [point(x, y, wins, kind), point(x, y, 0, kind)]);
    pairs.slice(1).forEach(([a, b], i) => quad(pairs[i][0], a, pairs[i][1], b));
  };
  const along = Array.from({ length: 101 }, (_, percent) => percent);
  for (const berries of [-0.5, 11.5]) wall(along.map(percent => [X(percent), Y(berries), groundAt(percent, berries)]), 1);
  for (const percent of [0, 100]) wall(rows.map(berries => [X(percent), Y(berries), groundAt(percent, berries)]), 1);
  // The 12th berry is a sure win.
  const [low, high] = [Y(11.5) - 2, Y(12.5)];
  quad(...[[0, low], [100, low], [0, high], [100, high]].map(([percent, y]) => point(X(percent), y, 100, 2)));
  wall([[0, low], [100, low], [100, high], [0, high], [0, low]].map(([percent, y]) => [X(percent), y, 100]), 3);
  const solidCount = indices.length;
  const picture = (x, y, wide, tall) => quad(...[[0, 1], [1, 1], [0, 0], [1, 0]].map(([u, v]) => point(x + u * wide, y + v * tall, 0, 4, [0, 0], [u, v])));
  picture(HIVE.left, HIVE.top, HIVE.wide, HIVE.high);
  picture(LEFT, TRACK.top, TRACK.wide, TRACK.high);

  gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(data), gl.STATIC_DRAW);
  gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, gl.createBuffer());
  gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, new Uint16Array(indices), gl.STATIC_DRAW);
  ["spot", "facts", "more"].forEach((name, i) => {
    const location = gl.getAttribLocation(program, name);
    gl.enableVertexAttribArray(location);
    gl.vertexAttribPointer(location, 3, gl.FLOAT, false, 36, 12 * i);
  });
  const pictures = ["hive.png", "track.png"].map((source, i) => {
    const texture = gl.createTexture(), image = new Image();
    const fill = (...pixels) => {
      gl.bindTexture(gl.TEXTURE_2D, texture);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, ...pixels);
    };
    fill(1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array(i ? [29, 31, 61, 255] : [20, 79, 177, 255]));
    image.onload = () => {
      fill(gl.RGBA, gl.UNSIGNED_BYTE, image);
      gl.generateMipmap(gl.TEXTURE_2D);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
      for (const edge of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T]) gl.texParameteri(gl.TEXTURE_2D, edge, gl.CLAMP_TO_EDGE);
      if (raised) render();
    };
    image.src = source;
    return texture;
  });

  // Any CSS color as red, green and blue.
  const brush = Object.assign(document.createElement("canvas"), { width: 1, height: 1 }).getContext("2d", { willReadFrequently: true });
  const probe = document.body.appendChild(Object.assign(document.createElement("i"), { hidden: true }));
  const rgb = css => {
    probe.style.color = css;
    brush.fillStyle = getComputedStyle(probe).color;
    brush.fillRect(0, 0, 1, 1);
    return [...brush.getImageData(0, 0, 1, 1).data.slice(0, 3)].map(channel => channel / 255);
  };
  return {
    color() {
      gl.uniform3fv(uniform("bands"), Array.from({ length: 10 }, (_, i) => rgb(shade(10 * i + 5))).flat());
      gl.uniform3fv(uniform("ink"), rgb("var(--ink)"));
      gl.uniform3fv(uniform("side"), rgb("color-mix(in oklab, var(--ink) 24%, var(--mid))"));
    },
    draw() {
      const [width, height] = [canvas.clientWidth, canvas.clientHeight].map(size => Math.round(size * devicePixelRatio));
      if (canvas.width !== width || canvas.height !== height) Object.assign(canvas, { width, height });
      gl.viewport(0, 0, width, height);
      gl.enable(gl.DEPTH_TEST);
      gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
      gl.uniform4f(uniform("turn"), Math.cos(camera.yaw), Math.sin(camera.yaw), Math.cos(camera.pitch), Math.sin(camera.pitch));
      gl.uniform4f(uniform("lens"), camera.scale, camera.distance, camera.lift, 0);
      gl.uniform3f(uniform("target"), camera.x, camera.y, camera.z);
      gl.uniform2f(uniform("page"), FULL, HIGH);
      gl.uniform1f(uniform("lift"), camera.lift);
      gl.uniform1f(uniform("held"), held ?? -1);
      gl.uniform1f(uniform("hot"), hot ?? -1);
      gl.uniform1f(uniform("dot_"), Math.max(0.6 * devicePixelRatio, width / FULL));
      gl.drawElements(gl.TRIANGLES, solidCount, gl.UNSIGNED_SHORT, 0);
      pictures.forEach((texture, i) => {
        gl.bindTexture(gl.TEXTURE_2D, texture);
        gl.drawElements(gl.TRIANGLES, 6, gl.UNSIGNED_SHORT, 2 * (solidCount + 6 * i));
      });
    },
  };
})($("#ground"));

// Everything that stands on the ground and faces the viewer: berries, the snail, dots and words.
const onGround = (x, y) => { const z = heightAt(x, y); return [...project(x, y, z), seen(x, y, z)]; };
function overlay() {
  const big = phone.matches, taken = [], { berries: full, percent } = here, x = X(percent), y = Y(full);
  let out = "";
  const write = (at, content, kind, size, angle = 0, room = 0) => {
    const [a, b, , shown] = at, half = size * String(content).length * 0.29, turn = angle * Math.PI / 180;
    const wide = Math.abs(half * Math.cos(turn)) + Math.abs(size / 2 * Math.sin(turn)), tall = Math.abs(half * Math.sin(turn)) + Math.abs(size / 2 * Math.cos(turn));
    if (!shown || a < wide || a > FULL - wide || b < tall || b > HIGH - tall) return;
    // Slanted text takes up a row of small squares, not one big box.
    const count = Math.max(1, Math.ceil(2 * half / size)), reach = Math.max(0, half - size / 2);
    const pieces = Array.from({ length: count }, (_, i) => {
      const t = count > 1 ? reach * (2 * i / (count - 1) - 1) : 0;
      return [a + t * Math.cos(turn), b + t * Math.sin(turn), size / 2, size / 2];
    });
    if (pieces.some(([x, y, e, f]) => taken.some(([c, d, g, h]) => Math.abs(x - c) < e + g + room && Math.abs(y - d) < f + h + room))) return;
    taken.push(...pieces);
    out += text(a, b, content, `class="${kind}"${angle ? ` transform="rotate(${angle.toFixed(1)} ${a.toFixed(1)} ${b.toFixed(1)})"` : ""}`);
  };
  // The way a line on the map runs on screen, kept so that text along it is not upside down.
  const tilt = (from, to) => {
    const angle = Math.atan2(to[1] - from[1], to[0] - from[0]) * 180 / Math.PI;
    return angle > 90 ? angle - 180 : angle <= -90 ? angle + 180 : angle;
  };
  for (let n = 1; n <= 12; n++) {
    const at = onGround(holeX(n), Y(n)), size = 54 * at[2];
    if (!at[3]) continue;
    if (n <= full) out += `<image class="picture" href="berry.png" x="${at[0] - size / 2}" y="${at[1] - size / 2}" width="${size}" height="${size}"/>`;
    out += text(at[0], at[1], n, `class="hole${n === full ? " last" : n < full ? " in" : ""}"`);
  }
  // The guide runs over the ground, from the hive to the point and on to the snail.
  const way = [], stop = TRACK.top + TRACK.ground;
  for (let t = 0; t <= 40; t++) way.push(onGround(LEFT + (x - LEFT) * t / 40, y));
  for (let t = 1; t <= 40; t++) way.push(onGround(x, y + (Y(-0.5) - y) * t / 40));
  if (full) way.unshift([...project(holeX(full) + 30, y), true]);
  way.push([...project(x, Y(-0.5) + 1), true], [...project(x, stop), true]);
  out += `<path class="guide" d="${way.map(([a, b, , shown], i) => shown ? `${i && way[i - 1][3] ? "L" : "M"}${a.toFixed(1)} ${b.toFixed(1)}` : "").join("")}"/>`;
  for (const stop of stops[held] ?? []) {
    const at = onGround(X(stop.percent), Y(stop.berries));
    if (!at[3]) continue;
    taken.push([at[0], at[1], 6, 6]);
    out += `<circle class="dot" cx="${at[0].toFixed(1)}" cy="${at[1].toFixed(1)}" r="4.5"/>`;
  }
  const point = onGround(x, y);
  if (point[3]) out += `<circle class="here" cx="${point[0].toFixed(1)}" cy="${point[1].toFixed(1)}" r="10"/>`;
  const foot = onGround(x, stop);
  if (foot[3]) {
    taken.push([foot[0], foot[1] - RIDER.high * foot[2] / 2, RIDER.wide * foot[2] / 2, RIDER.high * foot[2] / 2]);
    out += snailAt(foot[0], foot[1], foot[2]);
  }

  const words = big ? 26 : 16, sides = big ? 26 : 19, small = big ? 20 : 12.5, [a, b] = [7, 9].map(n => onGround(X(SURFACE.even[n]), Y(n)));
  const middle = onGround(X(SURFACE.even[8]), Y(8)), lean = tilt(a, b), normal = lean * Math.PI / 180;
  write([middle[0] - (big ? 32 : 24) * Math.sin(normal), middle[1] + (big ? 32 : 24) * Math.cos(normal), 1, middle[3]], "Even game", "level even-name", words, lean);
  write(onGround(X(50), Y(12)), "12th berry: Blue wins", "over", big ? 21 : 13, tilt(project(X(20), Y(12)), project(X(80), Y(12))));
  write(onGround(X(big ? 22 : 20), Y(9.6)), "Blue ahead", "side", sides);
  write(onGround(X(76.5), Y(3.6)), "Blue behind", "side", sides);
  for (const [level, berries] of Object.entries(labelsAt())) write(onGround(X(Math.max(contour(Number(level))[Math.round(berries * 4) + 1][0], 4)), Y(berries)), `${level}%`, `level${Number(level) === held ? " held" : ""}`, small, 0, 2);
  const under = TRACK.top + TRACK.high + (big ? 20 : 15);
  for (const share of ticksAt()) write(onGround(X(share), under), tickName(share), "tick", big ? 23 : 14);
  write(onGround(X(50), under + (big ? 34 : 28)), "How far Gold's snail is to the net", "title", words, tilt(project(X(20), under), project(X(80), under)));
  write(onGround(big ? 8 : 14, Y(6)), "Berries in Blue's hive", "title", words, tilt(project(14, Y(2)), project(14, Y(10))));
  plot.innerHTML = out;
}
function render() { ground.draw(); overlay(); }

// Turning it on and off tilts the flat map up into ground, and back.
let raised = false, frame = 0;
function glide(to, time, after = () => {}) {
  cancelAnimationFrame(frame);
  const from = { ...camera }, began = performance.now();
  if (matchMedia("(prefers-reduced-motion: reduce)").matches) time = 0;
  const step = now => {
    const t = time ? clamp((now - began) / time, 0, 1) : 1, eased = t * t * (3 - 2 * t);
    for (const key in to) camera[key] = from[key] + (to[key] - from[key]) * eased;
    render();
    if (t < 1) frame = requestAnimationFrame(step); else after();
  };
  time ? frame = requestAnimationFrame(step) : step(began);
}
function setView(solid) {
  for (const button of document.querySelectorAll("#view button")) button.setAttribute("aria-pressed", String((button.dataset.view === "solid") === solid));
  $("#hint").hidden = !solid;
  hot = null;
  if (solid) {
    raised = true;
    stage.classList.add("solid");
    ground.color();
    glide(home, 700);
  } else if (raised) {
    home = { ...home, yaw: Math.atan2(Math.sin(home.yaw), Math.cos(home.yaw)) };
    camera.yaw = Math.atan2(Math.sin(camera.yaw), Math.cos(camera.yaw));
    glide(ABOVE, 700, () => { raised = false; stage.classList.remove("solid"); draw(); });
  }
}
const zoomTo = scale => { home.scale = clamp(scale, 60, 260); glide(home, 0); };
function orbit(yaw, pitch) {
  home.yaw += yaw;
  home.pitch = clamp(home.pitch + pitch, 0.15, 1.5);
  glide(home, 0);
}

const fingers = new Map();
let dragging = false;
stage.addEventListener("pointerdown", event => {
  if (!raised || event.button) return;
  fingers.set(event.pointerId, [event.clientX, event.clientY]);
  if (fingers.size > 1) {
    dragging = true;
    for (const id of fingers.keys()) stage.setPointerCapture(id);
  }
});
stage.addEventListener("pointermove", event => {
  if (!raised) return;
  const grip = fingers.get(event.pointerId);
  if (!grip) return hover(event);
  const [dx, dy] = [event.clientX - grip[0], event.clientY - grip[1]];
  if (!dragging && Math.hypot(dx, dy) < 4) return;
  if (!dragging) { dragging = true; stage.setPointerCapture(event.pointerId); }
  const other = [...fingers].find(([id]) => id !== event.pointerId)?.[1];
  fingers.set(event.pointerId, [event.clientX, event.clientY]);
  if (!other) return orbit(dx * 0.008, dy * 0.006);
  // The ground follows both fingers: twist to turn, pinch to zoom, slide to turn and tilt.
  const before = [grip[0] - other[0], grip[1] - other[1]], after = [event.clientX - other[0], event.clientY - other[1]];
  const twist = Math.atan2(before[0] * after[1] - before[1] * after[0], before[0] * after[0] + before[1] * after[1]);
  home.scale = clamp(home.scale * Math.hypot(...after) / Math.max(1, Math.hypot(...before)), 60, 260);
  orbit(dx * 0.004 - twist, dy * 0.003);
});
for (const type of ["pointerup", "pointercancel"]) stage.addEventListener(type, event => {
  const tapped = fingers.delete(event.pointerId) && !dragging;
  if (!fingers.size) dragging = false;
  if (raised && tapped && type === "pointerup") press(event);
});
// One finger can still scroll the page up and down. Two fingers never do.
for (const type of ["touchstart", "touchmove"]) stage.addEventListener(type, event => {
  if (raised && event.touches.length > 1 && event.cancelable) event.preventDefault();
}, { passive: false });
stage.addEventListener("wheel", event => {
  // At either limit, the page scrolls instead.
  if (!raised || (event.deltaY > 0 ? home.scale <= 60 : home.scale >= 260)) return;
  event.preventDefault();
  zoomTo(home.scale * Math.exp(-event.deltaY * 0.0012));
}, { passive: false });
plot.addEventListener("keydown", event => {
  const turn = event.shiftKey && { ArrowLeft: [-0.12, 0], ArrowRight: [0.12, 0], ArrowUp: [0, 0.08], ArrowDown: [0, -0.08] }[event.key];
  if (!raised || !(turn || event.key === "+" || event.key === "-")) return;
  event.preventDefault();
  turn ? orbit(...turn) : zoomTo(home.scale * (event.key === "+" ? 1.1 : 1 / 1.1));
});
if (ground) {
  $("#view").hidden = false;
  for (const button of document.querySelectorAll("#view button")) button.addEventListener("click", () => setView(button.dataset.view === "solid"));
  matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => { if (raised) { ground.color(); render(); } });
  new ResizeObserver(() => { if (raised) render(); }).observe(stage);
}
draw();
