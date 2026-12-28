// The light of the look: many small lamps, each with a small shadow map in one large picture, all drawn in one go.

import * as THREE from "three";
import { small } from "./lamps.js";
import { CASTERS, PER_LAMP, SIDE } from "./shaders.js";

const LAMPS = SIDE * SIDE;
const MAP_PX = 256; // of one shadow map

export class Shade {
  /** @param {import("./lamps.js").Lamp[]} lights @param {number[]} middle of the things */
  constructor(lights, middle) {
    this.lamps = small(lights, middle, LAMPS);
    this.numbers = new Float32Array(4 * PER_LAMP * LAMPS);
    this.lamps.forEach(({ pos, power, normal }, k) => this.numbers.set([...pos, 0, ...power, 0, ...(normal ?? [0, 0, 0]), normal ? 1 : 0], 4 * PER_LAMP * k));
    this.block = new THREE.UniformsGroup().setName("Lamps").setUsage(THREE.DynamicDrawUsage).add(new THREE.Uniform(this.numbers));
    const depth = new THREE.DepthTexture(SIDE * MAP_PX, SIDE * MAP_PX, THREE.UnsignedIntType);
    depth.compareFunction = THREE.LessEqualCompare;
    depth.minFilter = depth.magFilter = THREE.LinearFilter;
    this.maps = new THREE.WebGLRenderTarget(SIDE * MAP_PX, SIDE * MAP_PX, { depthTexture: depth });
    this.casters = new THREE.Scene();
    /** What every shader is told that asks how much light falls somewhere. */
    this.tells = { lampCount: { value: this.lamps.length }, shade: { value: depth } };
  }

  /** A material that asks for the lamps. @param {THREE.ShaderMaterialParameters} how */
  lit(how) {
    return Object.assign(new THREE.RawShaderMaterial({ glslVersion: THREE.GLSL3, ...how }), { uniformsGroups: [this.block] });
  }

  /** What throws the shadow of a shape. @param {THREE.BufferGeometry} geometry */
  caster(geometry) {
    const many = new THREE.InstancedBufferGeometry();
    many.index = geometry.index;
    many.setAttribute("position", geometry.getAttribute("position"));
    many.instanceCount = this.lamps.length;
    const made = new THREE.Mesh(many, this.lit({ ...CASTERS, side: THREE.BackSide }));
    made.frustumCulled = false;
    return made;
  }

  /** Every lamp looks at the things and at nothing else, so that its map is used up. @param {{at: THREE.Vector3, reach: number}[]} places */
  aim(places) {
    const low = new THREE.Vector3(Infinity, Infinity, Infinity);
    const high = low.clone().negate();
    for (const { at, reach } of places) {
      low.min(at.clone().subScalar(reach));
      high.max(at.clone().addScalar(reach));
    }
    const middle = low.clone().add(high).multiplyScalar(0.5);
    const reach = places.reduce((most, its) => Math.max(most, its.at.distanceTo(middle) + its.reach), 0) * 1.02;
    const [ahead, right, up] = [new THREE.Vector3(), new THREE.Vector3(), new THREE.Vector3()];
    this.lamps.forEach(({ pos }, k) => {
      ahead.set(middle.x - pos[0], middle.y - pos[1], middle.z - pos[2]);
      const far = ahead.length();
      ahead.divideScalar(far);
      right.set(ahead.y, -ahead.x, 0);
      if (right.lengthSq() < 1e-8) right.set(1, 0, 0);
      up.crossVectors(right.normalize(), ahead);
      const wide = far > 1.05 * reach ? reach / Math.sqrt(far * far - reach * reach) : 4;
      this.numbers.set([right.x, right.y, right.z, 1 / wide, up.x, up.y, up.z, Math.max(far - reach, 0.02), ahead.x, ahead.y, ahead.z, far + reach], 4 * (PER_LAMP * k + 3));
    });
  }

  /** @param {THREE.WebGLRenderer} renderer @param {THREE.Camera} any three.js wants one; the maps have their own */
  draw(renderer, any) {
    renderer.setRenderTarget(this.maps);
    renderer.clear();
    renderer.render(this.casters, any);
  }
}
