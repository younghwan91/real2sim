// The programs for the graphics card.

/** One triangle over the whole target. */
export const COVER = `
void main() {
  gl_Position = vec4(gl_VertexID == 1 ? 3.0 : -1.0, gl_VertexID == 2 ? 3.0 : -1.0, 0.0, 1.0);
}`;

const HEAD = `
precision highp float;
precision highp int;
precision highp sampler2D;
precision highp isampler2D;
precision highp usampler2D;
#define WIDE 1024
ivec2 at(int i) { return ivec2(i % WIDE, i / WIDE); }
`;

/** Where every vertex is: the sum of the knots of its patch. The numbers go out as bits of integers, which every WebGL 2 can draw into. */
export const PLACES = `${HEAD}
uniform sampler2D rigid; // three weights, and the first knot of the patch * 16 + the number of its bends
uniform sampler2D bends; // three texels of four weights each
uniform sampler2D knots;
layout(location = 0) out ivec4 made;
void main() {
  int i = int(gl_FragCoord.y) * WIDE + int(gl_FragCoord.x);
  vec4 its = texelFetch(rigid, at(i), 0);
  int code = int(its.w), first = code >> 4, count = code & 15;
  vec4 sum = texelFetch(knots, at(first), 0) + its.x * texelFetch(knots, at(first + 1), 0) + its.y * texelFetch(knots, at(first + 2), 0) + its.z * texelFetch(knots, at(first + 3), 0);
  for (int k = 0; k < count; k += 4) {
    vec4 weight = texelFetch(bends, at(3 * i + k / 4), 0);
    for (int j = 0; j < 4 && k + j < count; j++) sum += weight[j] * texelFetch(knots, at(first + 4 + k + j), 0);
  }
  made = floatBitsToInt(sum);
}`;

/** Across which way the sheet lies at every vertex, from two of the faces around it. */
export const NORMALS = `${HEAD}
uniform isampler2D places;
uniform usampler2D around; // the next and the previous corner in two faces
layout(location = 0) out ivec4 made;
vec3 place(uint i) { return intBitsToFloat(texelFetch(places, at(int(i)), 0)).xyz; }
void main() {
  int i = int(gl_FragCoord.y) * WIDE + int(gl_FragCoord.x);
  vec3 here = place(uint(i));
  uvec4 its = texelFetch(around, at(i), 0);
  vec3 across = cross(place(its.x) - here, place(its.y) - here) + cross(place(its.z) - here, place(its.w) - here);
  made = floatBitsToInt(vec4(across / max(length(across), 1e-12), 0.0));
}`;

const SCENE = `
uniform mat4 cabin; // the cabin's frame -> world
uniform mat4 seen; // world -> picture
`;

/** `depth` of a part: 0 outside, 1 cabin, 2 body, 3 what carries and drives it. `peel` takes them away one after the other. */
export const CAR_VERTEX = `${HEAD}${SCENE}
uniform isampler2D places, normals;
uniform sampler2D parts; // a row of colours, one of finishes, and one of the colours seen from below
uniform float peel;
in vec3 position; // at rest, as a share of the box
in float part;
in vec2 open; // how much light comes to either side
out vec3 rest, world, across;
out float strain, there;
out vec2 light;
flat out vec4 paint, finish, spray;
uniform vec3 low, high;
void main() {
  vec4 its = intBitsToFloat(texelFetch(places, at(gl_VertexID), 0));
  paint = texelFetch(parts, ivec2(int(part), 0), 0);
  finish = texelFetch(parts, ivec2(int(part), 1), 0);
  spray = texelFetch(parts, ivec2(int(part), 2), 0);
  rest = mix(low, high, position);
  strain = its.w;
  light = open;
  there = finish.w > 2.5 ? 1.0 : clamp(1.0 + finish.w - peel, 0.0, 1.0);
  world = (cabin * vec4(its.xyz, 1.0)).xyz;
  across = mat3(cabin) * intBitsToFloat(texelFetch(normals, at(gl_VertexID), 0)).xyz;
  gl_Position = there <= GONE ? vec4(2.0, 2.0, 2.0, 1.0) : seen * vec4(world, 1.0);
}`;

/** The hall's lamps as a mirror shows them: rows of square lamps in three planes. `blur` is how rough the mirror is. */
const LAMPS = `
uniform vec3 eye;
float rows(vec2 q, vec2 size, vec2 cell, float blur) {
  vec2 edge = smoothstep(-blur - 0.03, blur + 0.03, size - abs(q));
  vec2 lamp = smoothstep(-blur, blur + 0.004, 0.39 * cell - abs(fract(q / cell) - 0.5) * cell);
  return edge.x * edge.y * mix(0.6, lamp.x * lamp.y, exp(-6.0 * blur));
}
vec3 hall(vec3 from, vec3 way, float rough) {
  vec3 light = mix(vec3(0.012, 0.013, 0.016), vec3(0.05, 0.053, 0.06), smoothstep(-0.05, 0.5, way.z));
  if (eye.z < 0.0 && way.z < -0.02) { // whoever looks from the pit has lamps down there, too
    float far = (-2.6 - from.z) / way.z;
    light += vec3(1.0, 0.985, 0.95) * 2.4 * rows(from.xy + far * way.xy - vec2(-1.8, 0.0), vec2(2.9, 1.65), vec2(0.58, 0.55), rough * far * 0.55) * smoothstep(0.02, 0.2, -way.z);
  }
  if (way.z > 0.02) {
    float far = (3.4 - from.z) / way.z;
    vec2 q = from.xy + far * way.xy - vec2(-1.8, 0.0);
    light += vec3(1.0, 0.985, 0.95) * 5.0 * rows(q, vec2(2.9, 1.65), vec2(0.58, 0.55), rough * far * 0.55) * smoothstep(0.02, 0.2, way.z);
  }
  if (abs(way.y) > 0.02) {
    float side = sign(way.y), far = (5.2 * side - from.y) / way.y;
    vec2 q = from.xz + far * way.xz - vec2(-1.8, 2.55);
    light += vec3(0.94, 0.98, 1.0) * 3.2 * rows(q, vec2(3.4, 0.75), vec2(0.62, 0.5), rough * far * 0.55) * smoothstep(0.02, 0.15, abs(way.y));
  }
  return light;
}
vec3 around(vec3 n) { // the same lamps on something matte
  float up = 0.5 + 0.5 * (eye.z < 0.0 ? abs(n.z) : n.z);
  return vec3(0.055, 0.057, 0.062) + vec3(1.0, 0.985, 0.95) * (0.62 * up * up + 0.2 * abs(n.y) * up);
}
vec3 shown(vec3 light) { // to what a screen can show
  light = light * (2.51 * light + 0.03) / (light * (2.43 * light + 0.59) + 0.14);
  return mix(12.92 * light, 1.055 * pow(max(light, 0.0), vec3(1.0 / 2.4)) - 0.055, step(0.0031308, light));
}
`;

/** Steel that glows the more it was bent: a quarter of the scale at 1 percent, and one more for every five times as much. What the patches of a page make up
 * where nothing was bent stays dark. */
const GLOW = `
vec3 glow(float strain) {
  float s = strain < 0.01 ? 0.25 * smoothstep(0.003, 0.01, strain) : min(1.0, 0.25 + 0.25 * log(100.0 * strain) / log(5.0));
  vec3 a = vec3(0.10, 0.105, 0.115), b = vec3(0.45, 0.035, 0.02), c = vec3(0.95, 0.22, 0.02), d = vec3(1.0, 0.62, 0.10), e = vec3(1.0, 0.95, 0.75);
  return s < 0.25 ? mix(a, b, s / 0.25) : s < 0.5 ? mix(b, c, (s - 0.25) / 0.25) : s < 0.75 ? mix(c, d, (s - 0.5) / 0.25) : mix(d, e, (s - 0.75) / 0.25);
}
`;

const CAR_INPUTS = `
uniform vec4 cut; // a plane through the car at rest: what lies beyond it is not drawn
uniform float peel;
uniform float bent; // 0 painted, 1 coloured by how much it was bent
in vec3 rest, world, across;
in float strain, there;
in vec2 light;
flat in vec4 paint, finish; // colour, metal; rough, clear coat, see-through, depth
flat in vec4 spray; // colour of the underside, and whether it has one
layout(location = 0) out vec4 color;
`;

export const CAR_FRAGMENT = `${HEAD}${SCENE}${LAMPS}${GLOW}${CAR_INPUTS}
const mat4 BAYER = mat4(0.0, 12.0, 3.0, 15.0, 8.0, 4.0, 11.0, 7.0, 2.0, 14.0, 1.0, 13.0, 10.0, 6.0, 9.0, 5.0);
void main() {
  float beyond = dot(cut.xyz, rest) - cut.w;
  if (beyond > 0.0) discard;
  if (there < 1.0 && (BAYER[int(gl_FragCoord.x) & 3][int(gl_FragCoord.y) & 3] + 0.5) / 16.0 > there) discard;
  vec3 to_eye = normalize(eye - world);
  vec3 flat_across = normalize(cross(dFdx(world), dFdy(world)));
  vec3 n = normalize(across);
  float sky = dot(n, to_eye) > 0.0 ? light.x : light.y;
  if (dot(flat_across, to_eye) < 0.0) flat_across = -flat_across;
  if (dot(n, flat_across) < 0.0) n = -n;
  n = normalize(mix(flat_across, n, smoothstep(0.55, 0.8, dot(n, flat_across)))); // a crease stays sharp
  float facing = max(dot(n, to_eye), 0.02);
  vec3 mirror = reflect(-to_eye, n);
  float under = spray.a * smoothstep(0.1, 0.4, -to_eye.z);
  vec3 base = mix(mix(paint.rgb, spray.rgb, under), glow(strain), bent);
  float matte = max(under, bent);
  float metal = mix(paint.a, 0.0, matte), rough = mix(finish.x, 0.55, matte), coat = mix(finish.y, 0.0, matte);
  vec3 straight = mix(vec3(0.04), base, metal);
  float grazing = pow(1.0 - facing, 5.0);
  bool open = cut.xyz != vec3(0.0); // the light comes in where the car is cut
  bool inside = finish.w > 0.5 && finish.w < 3.2 && eye.z > 0.0 && !open; // there it is darker as long as the outside is there
  sky = mix(open ? 0.55 : 0.10, 1.0, sky) * (inside ? mix(1.0, 0.45, clamp(1.0 - peel, 0.0, 1.0)) : 1.0);
  float clear = sky * sky;
  vec3 seen_light = base * (1.0 - metal) * around(n) * sky + (straight + (1.0 - straight) * grazing * (1.0 - rough)) * hall(world, mirror, rough) * clear;
  float film = coat * (0.045 + 0.955 * grazing);
  seen_light = seen_light * (1.0 - film) + film * hall(world, mirror, 0.012) * clear;
  seen_light += bent * glow(strain) * smoothstep(0.01, 0.25, strain) * 0.9;
  float edge = 1.0 - smoothstep(0.0, 1.8, -beyond / max(fwidth(beyond), 1e-6));
  if (open) seen_light = mix(seen_light, vec3(0.5, 0.72, 1.0) * 1.4, edge);
  color = vec4(shown(seen_light), 1.0);
}`;

/** The outside once it has been taken away: only its outlines, as a breath on the picture. */
export const GHOST_FRAGMENT = `${HEAD}${SCENE}${CAR_INPUTS}
uniform vec3 eye;
void main() {
  if (dot(cut.xyz, rest) - cut.w > 0.0) discard;
  vec3 to_eye = normalize(eye - world);
  float rim = pow(1.0 - abs(dot(normalize(across), to_eye)), 3.0);
  color = vec4(vec3(0.45, 0.62, 1.0) * rim * 0.16 * (1.0 - there), 0.0);
}`;

/** Panes: dark, and a mirror for the lamps. */
export const GLASS_FRAGMENT = `${HEAD}${SCENE}${LAMPS}${CAR_INPUTS}
void main() {
  if (dot(cut.xyz, rest) - cut.w > 0.0) discard;
  vec3 to_eye = normalize(eye - world);
  vec3 n = normalize(across);
  if (dot(n, to_eye) < 0.0) n = -n;
  float film = 0.05 + 0.95 * pow(1.0 - max(dot(n, to_eye), 0.02), 5.0);
  vec3 light = film * hall(world, reflect(-to_eye, n), 0.01);
  float dark = mix(0.55, 0.9, film) * there;
  color = vec4(shown(light + vec3(0.004, 0.006, 0.007)) * there, dark);
}`;

export const THING_VERTEX = `${HEAD}
uniform mat4 modelMatrix, seen;
in vec3 position;
in vec3 normal;
out vec3 world, across, own;
void main() {
  own = position;
  world = (modelMatrix * vec4(position, 1.0)).xyz;
  across = mat3(modelMatrix) * normal;
  gl_Position = seen * vec4(world, 1.0);
}`;

/** The floor: dark, fading into the stage, with the lamps in it and the shade below the car. */
export const FLOOR_FRAGMENT = `${HEAD}${LAMPS}
uniform vec3 stage;
uniform vec4 shade; // the middle of the car's shade and half its size
in vec3 world, across, own;
layout(location = 0) out vec4 color;
void main() {
  vec3 to_eye = normalize(eye - world);
  float below = to_eye.z < 0.0 ? 0.0 : 1.0;
  float grazing = pow(1.0 - max(abs(to_eye.z), 0.02), 5.0);
  vec2 q = abs(world.xy - shade.xy) - shade.zw + 0.35;
  float far = length(max(q, 0.0)) + min(max(q.x, q.y), 0.0);
  float dark = 1.0 - 0.93 * (1.0 - smoothstep(-0.25, 0.75, far));
  vec3 light = vec3(0.055, 0.057, 0.06) * (0.35 + 0.65 * dark) * dark + (0.02 + 0.3 * grazing) * hall(world, reflect(-to_eye, vec3(0.0, 0.0, 1.0)), 0.22) * dark;
  vec2 line = abs(fract(world.xy + 0.5) - 0.5) / fwidth(world.xy);
  light += 0.012 * (1.0 - min(min(line.x, line.y), 1.0)) * dark;
  float there = 1.0 - smoothstep(2.5, 7.5, length(world.xy - vec2(-1.8, 0.0)));
  color = vec4(mix(stage, shown(light), there * below), mix(0.0, 1.0, below));
}`;

/** The obstacle: solid for who stands on the car's side, a pane of glass for who looks from behind it. */
export const OBSTACLE_FRAGMENT = `${HEAD}${LAMPS}
uniform vec3 size;
in vec3 world, across, own;
layout(location = 0) out vec4 color;
void main() {
  vec3 to_eye = normalize(eye - world), n = normalize(across);
  float facing = dot(n, to_eye);
  bool front = n.x < -0.5 && facing > 0.0;
  vec3 e = size / 2.0 - abs(own);
  float near = min(max(e.x, e.y), min(max(e.y, e.z), max(e.x, e.z)));
  float edge = 1.0 - smoothstep(0.0, 1.5 * fwidth(near) + 0.004, near);
  vec3 light = vec3(0.52, 0.5, 0.47) * around(n) * 0.8;
  float film = n.x < -0.5 ? 0.05 + 0.95 * pow(1.0 - abs(facing), 5.0) : 0.0;
  vec3 pane = film * hall(world, reflect(-to_eye, facing < 0.0 ? -n : n), 0.02) + vec3(0.002, 0.003, 0.005);
  color = front ? vec4(shown(light), 1.0) : vec4(shown(pane + vec3(0.5, 0.6, 0.8) * edge * 0.35), 0.06);
}`;
