// What the graphics card computes for the live stage. Light is linear and in the film's own units until the last line of `shown`.
//
// The empty room is the film's own picture, thrown back onto table and wall from where the camera stood. The things change its light as the
// renderer's `contract.look.behind` does: (plate - gloss0) * lit / open + gloss1. Both kinds of light come from many small lamps, each with a
// shadow map of its own in one large picture.

export const SIDE = 8; // shadow maps in a row of the large picture, and rows
export const PER_LAMP = 6; // four numbers each: pos; power; normal; right and 1 / tan of half its view; up and near; ahead and far

const LAMPS = `
layout(std140) uniform Lamps { vec4 lamps[${SIDE * SIDE * PER_LAMP}]; };
uniform int lampCount;
vec4 of(int lamp, int which) { return lamps[lamp * ${PER_LAMP} + which]; }
`;

/** Draws every caster into the map of every lamp at once. */
export const CASTERS = {
  vertexShader: `
precision highp float;
precision highp int;
uniform mat4 modelMatrix;
in vec3 position;
${LAMPS}
void main() {
  int lamp = gl_InstanceID;
  vec4 right = of(lamp, 3), up = of(lamp, 4), ahead = of(lamp, 5);
  vec3 from = (modelMatrix * vec4(position, 1.0)).xyz - of(lamp, 0).xyz;
  float z = dot(from, ahead.xyz), near = up.w, far = ahead.w;
  vec2 at = vec2(dot(from, right.xyz), dot(from, up.xyz)) * right.w;
  vec2 tile = (vec2(lamp % ${SIDE}, lamp / ${SIDE}) * 2.0 + 1.0) / ${SIDE}.0 - 1.0;
  gl_Position = vec4(at / ${SIDE}.0 + tile * z, (z * (far + near) - 2.0 * far * near) / (far - near), z);
}`,
  fragmentShader: `
precision highp float;
out vec4 nothing;
void main() { nothing = vec4(0.0); }`,
};

const LIGHT = `
${LAMPS}
uniform highp sampler2DShadow shade;
const float PI = 3.14159265, FADES = 0.12; // m

/** How much of a lamp's light reaches p: 0 to 1. */
float reaches(int lamp, vec3 from, float push) {
  vec4 right = of(lamp, 3), up = of(lamp, 4), ahead = of(lamp, 5);
  float z = dot(from, ahead.xyz), near = up.w, far = ahead.w;
  vec2 at = vec2(dot(from, right.xyz), dot(from, up.xyz)) * right.w / z;
  if (z < near || max(abs(at.x), abs(at.y)) > 0.985) return 1.0;
  float depth = min(far * (z - near) / (z * (far - near)), 1.0) - push;
  float left = texture(shade, vec3((vec2(lamp % ${SIDE}, lamp / ${SIDE}) + at * 0.5 + 0.5) / ${SIDE}.0, depth));
  return mix(left, 1.0, smoothstep(0.0, FADES, z - far)); // so far behind the things their shadow has become too soft to be seen
}

/** GGX: how much of the light from \`to\` a rough surface throws towards the eye, times the cosine to the lamp. */
float mirrors(vec3 n, vec3 eye, vec3 to, float rough, float f0) {
  vec3 h = normalize(eye + to);
  float a2 = rough * rough * rough * rough;
  float nh = max(dot(n, h), 0.0), nl = max(dot(n, to), 0.0), nv = max(dot(n, eye), 1e-3);
  float d = nh * nh * (a2 - 1.0) + 1.0;
  float see = 0.5 / (nl * sqrt(nv * nv * (1.0 - a2) + a2) + nv * sqrt(nl * nl * (1.0 - a2) + a2));
  float f = f0 + (1.0 - f0) * pow(1.0 - max(dot(eye, h), 0.0), 5.0);
  return a2 / (PI * d * d) * see * f * nl;
}

/** What falls on p from one lamp: power / d2 times the cosine at the lamp; 0 when the lamp is behind the surface. */
vec3 falls(int lamp, vec3 p, vec3 n, out vec3 to) {
  to = of(lamp, 0).xyz - p;
  float d2 = dot(to, to);
  to *= inversesqrt(d2);
  vec4 normal = of(lamp, 2);
  float facing = normal.w > 0.0 ? max(0.0, -dot(normal.xyz, to)) : 1.0;
  return of(lamp, 1).rgb * facing / d2;
}
`;

const SHOWN = `
const float NEAR = 0.9; // PI times the share of the view of a place on the table that a thing beside it takes
uniform mat3 recorded;
uniform sampler2D curve;
uniform bool curved;
/** Scene light -> what the file of the film would hold. */
vec3 shown(vec3 light) {
  vec3 x = clamp(recorded * light, 0.0, 1.0);
  if (curved) return vec3(texture(curve, vec2(x.r, 0.5)).r, texture(curve, vec2(x.g, 0.5)).r, texture(curve, vec2(x.b, 0.5)).r);
  return mix(12.92 * x, 1.055 * pow(x, vec3(1.0 / 2.4)) - 0.055, step(0.0031308, x));
}
`;

const PLACE = `
precision highp float;
uniform mat4 modelMatrix, viewMatrix, projectionMatrix;
in vec3 position, normal;
in vec2 uv;
out vec3 at, facing;
out vec2 chart;
void main() {
  vec4 world = modelMatrix * vec4(position, 1.0);
  at = world.xyz;
  facing = mat3(modelMatrix) * normal;
  chart = uv;
  gl_Position = projectionMatrix * viewMatrix * world;
}`;

/** A thing: its paint under the lamps, with the light that the table throws back at it. */
export const THING = {
  vertexShader: PLACE,
  fragmentShader: `
precision highp float;
precision highp int;
in vec3 at, facing;
in vec2 chart;
uniform vec3 cameraPosition, color, glow;
uniform sampler2D paint;
uniform bool painted, mirrored;
uniform float roughness, f0;
layout(location = 0) out vec4 pixel;
${LIGHT}
${SHOWN}
void main() {
  if (mirrored && at.z < 0.0) discard;
  vec3 n = normalize(gl_FrontFacing != mirrored ? facing : -facing), eye = normalize(cameraPosition - at);
  if (mirrored) eye = normalize(vec3(cameraPosition.xy, -cameraPosition.z) - at);
  vec3 matte = vec3(0.0), shine = vec3(0.0), to;
  for (int lamp = 0; lamp < lampCount; lamp++) {
    vec3 light = falls(lamp, at, n, to);
    float c = dot(n, to);
    if (c <= 0.0) continue;
    light *= reaches(lamp, at - of(lamp, 0).xyz + n * 1e-3, 2e-4);
    matte += light * c;
    shine += light * mirrors(n, eye, to, roughness, f0);
  }
  matte += glow * PI * (0.5 - 0.5 * n.z);
  vec3 own = painted ? texture(paint, chart).rgb : color;
  vec3 light = own / PI * matte + shine;
  pixel = mirrored ? vec4(light, 1.0) : vec4(shown(light), 1.0);
}`,
};

/** What the things do to the light on table and wall, for a smaller picture that `ROOM` reads. Soft light needs no more. */
export const CHANGE = {
  vertexShader: PLACE,
  fragmentShader: `
precision highp float;
precision highp int;
in vec3 at, facing;
uniform vec3 cameraPosition;
uniform float roughness, f0, clear;
layout(location = 0) out vec4 left;
layout(location = 1) out vec4 before;
layout(location = 2) out vec4 after;
${LIGHT}
void main() {
  vec3 n = normalize(gl_FrontFacing ? facing : -facing), eye = normalize(cameraPosition - at), to;
  vec3 lit = vec3(0.0), open = vec3(0.0), shine = vec3(0.0), kept = vec3(0.0);
  for (int lamp = 0; lamp < lampCount; lamp++) {
    vec3 falling = falls(lamp, at, n, to);
    float c = dot(n, to);
    if (c <= 0.0) continue;
    float share = reaches(lamp, at + n * clear - of(lamp, 0).xyz, 0.0);
    vec3 back = falling * mirrors(n, eye, to, roughness, f0);
    open += falling * c;
    lit += falling * c * share;
    shine += back;
    kept += back * share;
  }
  left = vec4(lit / max(open, 1e-6), dot(open, vec3(1.0 / 3.0)));
  before = vec4(shine, 1.0);
  after = vec4(kept, 1.0);
}`,
};

/** Table, wall and what stands around: the film's picture, in the light that the things leave. */
export const ROOM = {
  vertexShader: PLACE,
  fragmentShader: `
precision highp float;
precision highp int;
in vec3 at, facing;
uniform vec3 cameraPosition, plain, stage;
uniform vec4 across, upward;
uniform mat4 film;
uniform sampler2D plate, straight, mirror, left, before, after;
uniform bool charted;
uniform highp sampler2D seen;
uniform vec2 screen;
uniform float roughness, f0, gloss, soft, apart;
layout(location = 0) out vec4 pixel;
${SHOWN}
void main() {
  vec4 there = film * vec4(at, 1.0);
  vec2 uv = there.xy / there.w * 0.5 + 0.5;
  vec2 past = max(max(-uv, uv - 1.0), 0.0);
  float beyond = there.w > 0.0 ? max(past.x, past.y) : 1.0;
  vec2 border = min(uv, 1.0 - uv);
  float filmed = 0.0;
  if (there.w > 0.0 && beyond == 0.0 && texture(seen, uv).r + 2e-3 > there.z / there.w * 0.5 + 0.5)
    filmed = apart > 0.0 ? smoothstep(0.0, 0.04 * apart, min(border.x, border.y)) : 1.0;
  // What the film does not show is what lies around it, without detail
  vec4 place = vec4(at, 1.0);
  vec3 other = charted ? texture(straight, clamp(vec2(dot(across, place), dot(upward, place)), 0.0, 1.0)).rgb : plain;
  vec3 light = mix(other, texture(plate, uv).rgb, filmed);

  vec2 here = gl_FragCoord.xy / screen;
  vec4 lit = textureLod(left, here, soft);
  vec3 shine = textureLod(before, here, soft).rgb;
  vec3 share = min(vec3(1.0), light / max(shine, 1e-6));
  vec3 changed = (light - shine * share) * lit.rgb + textureLod(after, here, soft).rgb * share;
  if (gloss > 0.0) {
    vec3 n = normalize(facing), eye = normalize(cameraPosition - at);
    float grazing = pow(1.0 - max(dot(n, eye), 0.0), 5.0);
    changed += textureLod(mirror, here, 2.0).rgb * (f0 + (max(1.0 - roughness, f0) - f0) * grazing);
    // The things shine on the matte wood beside them as well: a coarse mirror image tells how much of them is near
    changed += light / max(lit.a, 1e-3) * textureLod(mirror, here, 5.0).rgb * NEAR;
  }
  pixel = vec4(mix(shown(changed), stage, smoothstep(0.02, 0.5, beyond)), 1.0);
}`,
};

/** Which thing is where, for the line around it. */
export const MARK = {
  vertexShader: `
precision highp float;
uniform mat4 modelMatrix, viewMatrix, projectionMatrix;
in vec3 position;
void main() { gl_Position = projectionMatrix * viewMatrix * modelMatrix * vec4(position, 1.0); }`,
  fragmentShader: `
precision highp float;
uniform vec4 mark;
out vec4 pixel;
void main() { pixel = mark; }`,
};

/** A line around what is chosen, and a fainter one around what a pointer is over. */
export const AROUND = {
  vertexShader: `
precision highp float;
in vec3 position;
out vec2 at;
void main() { at = position.xy * 0.5 + 0.5; gl_Position = vec4(position.xy, 0.0, 1.0); }`,
  fragmentShader: `
precision highp float;
in vec2 at;
uniform sampler2D marks;
uniform vec2 screen;
uniform vec3 chosen, pointed;
uniform float wide;
out vec4 pixel;
void main() {
  vec2 here = texture(marks, at).rg, near = vec2(0.0);
  for (int k = 0; k < 16; k++) {
    float way = float(k) * 0.3927;
    near = max(near, texture(marks, at + wide * vec2(cos(way), sin(way)) / screen).rg);
  }
  vec2 line = near * (1.0 - here);
  pixel = line.r > 0.0 ? vec4(chosen, line.r) : vec4(pointed, 0.8 * line.g);
}`,
};

/** Only how far away: for what the film's camera could see. */
export const DEPTH = {
  vertexShader: `
precision highp float;
uniform mat4 modelMatrix, viewMatrix, projectionMatrix;
in vec3 position;
void main() { gl_Position = projectionMatrix * viewMatrix * modelMatrix * vec4(position, 1.0); }`,
  fragmentShader: `
precision highp float;
out vec4 nothing;
void main() { nothing = vec4(0.0); }`,
};
