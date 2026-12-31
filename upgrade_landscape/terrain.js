// Draws the landscape as solid terrain with WebGL. The camera math must match project() in
// landscape.js, which puts the numbers and icons on top.
const VERTEX = `#version 300 es
in vec2 spot; in float height; in float solid; in vec2 slope; in float floor_;
uniform vec4 turn; uniform vec4 lens; uniform vec3 target; uniform vec2 shift; uniform float rise; uniform float base; uniform float half_;
out float h; out float dense; out vec3 normal; out vec2 at; out float wall;
void main() {
  h = height; dense = solid; at = spot; wall = floor_;
  normal = normalize(vec3(-slope * rise, 1.0));
  float z = mix(height * rise, base * lens.z, floor_) - target.z;
  vec2 p = spot - target.xy;
  float x = p.x * turn.x - p.y * turn.y, y = p.x * turn.y + p.y * turn.x;
  float up = y * turn.w + z * turn.z, near = -y * turn.z + z * turn.w, w = 1.0 - lens.z * near / lens.y;
  gl_Position = vec4((x * lens.x + shift.x * w) / half_, (up * lens.x - shift.y * w) / 360.0, -0.05 * near, w);
}`;
const FRAGMENT = `#version 300 es
precision highp float;
in float h; in float dense; in vec3 normal; in vec2 at; in float wall;
uniform vec3 mid, above, below, ink, wire, stroke; uniform float lift; uniform float full; uniform bool ghost;
// Up to three families at each spot, inked into the ground: which one, then where it is, half
// its width and how strong its ink is. Places has up to four icons for each: where it is from the
// middle and which picture. Tile is the room for a family, then for an icon. Facing says which way is up.
uniform sampler2D atlas; uniform highp sampler2D places; uniform vec4 tile; uniform float families[75]; uniform float shape; uniform vec4 frames[75]; uniform vec2 facing;
out vec4 color;
vec2 turn(vec2 v) { return vec2(v.x * facing.x - v.y * facing.y, v.x * facing.y + v.y * facing.x); }
float line(float value, float width) { float step_ = fwidth(value), f = abs(fract(value - 0.5) - 0.5) / step_;
  // Fades out where lines would run together, such as at the edge of a hill.
  return (1.0 - smoothstep(width - 0.5, width + 0.5, f)) * (1.0 - smoothstep(0.12, 0.3, step_)); }
void main() {
  float light = mix(1.0, 0.62 + 0.5 * max(0.0, dot(normalize(normal), normalize(vec3(-0.5, 0.35, 0.8)))), lift);
  float percent = 100.0 / (1.0 + exp(-h));
  if (ghost) {
    float mesh = max(line(at.x * 2.0, 0.6), line(at.y * 2.0, 0.6));
    float a = (0.13 + 0.55 * mesh) * lift * (0.25 + 0.75 * dense);
    color = vec4(wire * a, a);
    return;
  }
  vec3 paint = mix(mid, h > 0.0 ? above : below, min(1.0, abs(percent - 50.0) / full));
  paint = mix(paint, mix(mid, paint, 0.12 + 0.88 * dense), lift) * light;
  vec2 off = max(abs(at) - 2.0, 0.0); // Beyond the outer points, which are 2 from the middle.
  if (wall > 0.001) paint = mix(mid, ink, 0.22);
  else {
    float even = line((percent - 50.0) / 100.0, 1.6);
    paint = mix(paint, stroke, max(even * 0.95, line(percent / 5.0, 0.7) * 0.5) * lift * (0.25 + 0.75 * dense) * (1.0 - smoothstep(0.0, 0.03, max(off.x, off.y))));
  }
  vec2 across = turn(dFdx(at)), down = turn(dFdy(at));
  // A family can reach past the middle between two spots, so look at all four around here.
  for (int corner = 0; corner < 4; corner++) {
    vec2 spot = floor(at + 2.0) + vec2(corner % 2, corner / 2);
    if (wall > 0.001 || min(spot.x, spot.y) < 0.0 || max(spot.x, spot.y) > 4.0) continue;
    vec2 here = turn(at + 2.0 - spot);
    for (int n = 0; n < 3; n++) {
      int family = int(spot.y * 5.0 + spot.x) * 3 + n;
      vec4 frame = frames[family];
      if (frame.w <= 0.0) continue;
      vec2 off = here - frame.xy, size = vec2(frame.z, frame.z * shape);
      if (abs(off.x) >= size.x || abs(off.y) >= size.y) continue;
      vec2 unit = tile.xy / 2.0 / size, at_ = off * unit; // In icon units.
      vec4 ink = vec4(0.0);
      for (int k = 0; k < 4; k++) {
        vec4 icon = texelFetch(places, ivec2(k, int(families[family] + 0.5)), 0);
        if (icon.w < 0.5) break;
        vec2 inside = (at_ - icon.xy) / tile.zw + 0.5;
        if (min(inside.x, inside.y) <= 0.0 || max(inside.x, inside.y) >= 1.0) continue;
        vec2 zoom = unit / tile.zw / vec2(3.0, 1.0);
        vec4 one = textureGrad(atlas, vec2((icon.z + inside.x) / 3.0, 1.0 - inside.y), across * zoom, down * zoom);
        ink = one + ink * (1.0 - one.a);
      }
      paint = mix(paint, ink.rgb / max(ink.a, 0.001) * mix(light, 1.0, 0.5), ink.a * frame.w);
    }
  }
  float a = mix(dense, 1.0, lift);
  color = vec4(paint * a, a);
}`;

// A square mesh, with walls down to a floor around its edge. Returns null without WebGL 2.
function makeTerrain(canvas, side, rim, fine) {
  const gl = canvas.getContext("webgl2", { antialias: true, premultipliedAlpha: true });
  if (!gl) return null;
  const build = (vertex, fragment) => {
    const program = gl.createProgram();
    for (const [type, source] of [[gl.VERTEX_SHADER, vertex], [gl.FRAGMENT_SHADER, fragment]]) {
      const shader = gl.createShader(type);
      gl.shaderSource(shader, source);
      gl.compileShader(shader);
      if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(shader));
      gl.attachShader(program, shader);
    }
    gl.linkProgram(program);
    return { program, uniform: name => gl.getUniformLocation(program, name) };
  };
  const ground = build(VERTEX, FRAGMENT);
  const { program, uniform } = ground;
  const aim = (uniform, camera, half) => {
    gl.uniform4f(uniform("turn"), Math.cos(camera.yaw), Math.sin(camera.yaw), Math.cos(camera.pitch), Math.sin(camera.pitch));
    gl.uniform4f(uniform("lens"), camera.scale, camera.distance, camera.lift, 0);
    gl.uniform3f(uniform("target"), camera.x, camera.y, camera.z);
    gl.uniform2f(uniform("shift"), camera.right, camera.down);
    gl.uniform1f(uniform("half_"), half);
  };

  // Mesh points first, then the edge twice: at the surface and at the floor.
  const edge = [];
  for (let i = 0; i < side - 1; i++) edge.push(i);
  for (let i = 0; i < side - 1; i++) edge.push(i * side + side - 1);
  for (let i = side - 1; i > 0; i--) edge.push((side - 1) * side + i);
  for (let i = side - 1; i > 0; i--) edge.push(i * side);
  const from = [...Array(side * side).keys(), ...edge, ...edge];
  const indices = [];
  for (let j = 0; j < side - 1; j++) for (let i = 0; i < side - 1; i++) {
    const a = j * side + i;
    indices.push(a, a + 1, a + side, a + 1, a + side + 1, a + side);
  }
  const top = indices.length;
  edge.forEach((_, i) => {
    const next = (i + 1) % edge.length, a = side * side + i, b = side * side + next;
    indices.push(a, b, a + edge.length, b, b + edge.length, a + edge.length);
  });
  const mesh = gl.createVertexArray();
  gl.bindVertexArray(mesh);
  gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, gl.createBuffer());
  gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, new Uint16Array(indices), gl.STATIC_DRAW);
  const STRIDE = 7;
  const layers = [0, 1].map(() => ({ buffer: gl.createBuffer(), data: new Float32Array(from.length * STRIDE) }));
  const attributes = [["spot", 2, 0], ["height", 1, 2], ["solid", 1, 3], ["slope", 2, 4], ["floor_", 1, 6]].map(([name, size, at]) => [gl.getAttribLocation(program, name), size, at]);
  for (const [location] of attributes) gl.enableVertexAttribArray(location);

  const atlas = gl.createTexture(), places = gl.createTexture();
  // The atlas stays in slot 0, and where the icons go in slot 1.
  function arrange(icons) {
    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, places);
    gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, 4, icons.length / 16, 0, gl.RGBA, gl.FLOAT, icons);
    for (const filter of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_2D, filter, gl.NEAREST);
    gl.activeTexture(gl.TEXTURE0);
  }
  function dress(picture) {
    gl.bindTexture(gl.TEXTURE_2D, atlas);
    gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, true);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, picture);
    gl.generateMipmap(gl.TEXTURE_2D);
    for (const edge of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T]) gl.texParameteri(gl.TEXTURE_2D, edge, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  }
  function fill(layer, heights, dense) {
    const { data } = layer;
    from.forEach((k, n) => {
      const i = k % side, j = (k - i) / side, o = n * STRIDE;
      const west = Math.max(0, i - 1), east = Math.min(side - 1, i + 1), south = Math.max(0, j - 1), north = Math.min(side - 1, j + 1);
      data[o] = (i - rim) / fine - 2;
      data[o + 1] = (j - rim) / fine - 2;
      data[o + 2] = heights[k];
      data[o + 3] = dense[k];
      data[o + 4] = (heights[j * side + east] - heights[j * side + west]) * fine / (east - west);
      data[o + 5] = (heights[north * side + i] - heights[south * side + i]) * fine / (north - south);
      data[o + 6] = n >= side * side + edge.length ? 1 : 0;
    });
    gl.bindBuffer(gl.ARRAY_BUFFER, layer.buffer);
    gl.bufferData(gl.ARRAY_BUFFER, data, gl.DYNAMIC_DRAW);
  }
  function show(layer, count) {
    gl.bindBuffer(gl.ARRAY_BUFFER, layer.buffer);
    for (const [location, size, at] of attributes) gl.vertexAttribPointer(location, size, gl.FLOAT, false, STRIDE * 4, at * 4);
    gl.drawElements(gl.TRIANGLES, count, gl.UNSIGNED_SHORT, 0);
  }
  return {
    dress,
    set: (which, heights, dense) => fill(layers[which], heights, dense),
    draw({ full, camera, rise, base, colors, ghost, families, frames, icons, tile, facing, shape }) {
      const [width, height] = [canvas.clientWidth, canvas.clientHeight].map(size => Math.round(size * (devicePixelRatio || 1)));
      if (canvas.width !== width || canvas.height !== height) [canvas.width, canvas.height] = [width, height];
      gl.viewport(0, 0, width, height);
      const half = 360 * width / height;
      gl.useProgram(program);
      gl.bindVertexArray(mesh);
      aim(uniform, camera, half);
      gl.enable(gl.DEPTH_TEST);
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
      gl.depthMask(true);
      gl.clearColor(0, 0, 0, 0);
      gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
      gl.uniform1f(uniform("rise"), rise * camera.lift);
      gl.uniform1f(uniform("base"), base);
      gl.uniform1f(uniform("lift"), camera.lift);
      gl.uniform1f(uniform("full"), full);
      for (const [name, value] of Object.entries(colors)) gl.uniform3f(uniform(name), ...value.map(channel => channel / 255));
      arrange(icons);
      gl.uniform1i(uniform("atlas"), 0);
      gl.uniform1i(uniform("places"), 1);
      gl.uniform4fv(uniform("tile"), tile);
      gl.uniform1fv(uniform("families"), families);
      gl.uniform1f(uniform("shape"), shape);
      gl.uniform4fv(uniform("frames"), frames);
      gl.uniform2f(uniform("facing"), Math.cos(facing), Math.sin(facing));
      gl.uniform1i(uniform("ghost"), 0);
      show(layers[0], camera.lift > 0 ? indices.length : top);
      if (ghost) {
        gl.depthMask(false);
        gl.uniform1i(uniform("ghost"), 1);
        show(layers[1], top);
      }
    },
  };
}
