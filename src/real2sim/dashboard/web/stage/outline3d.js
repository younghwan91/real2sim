// A line around the thing that is chosen, and a fainter one around the one that a pointer is over; also where something hides them.

import * as THREE from "three";
import { AROUND, MARK } from "./shaders.js";
import { token } from "./shapes3d.js";

const LINE_PX = 2.5; // css px

export class Outline {
  constructor() {
    this.marks = new THREE.WebGLRenderTarget(4, 4, { samples: 4 });
    this.mark = new THREE.RawShaderMaterial({
      glslVersion: THREE.GLSL3,
      ...MARK,
      uniforms: { mark: { value: new THREE.Vector4() } },
      blending: THREE.AdditiveBlending,
      transparent: true,
      depthTest: false,
      depthWrite: false,
      side: THREE.DoubleSide,
    });
    this.tells = {
      marks: { value: this.marks.texture },
      screen: { value: new THREE.Vector2(1, 1) },
      wide: { value: LINE_PX },
      chosen: { value: token("--stage-accent") },
      pointed: { value: token("--stage-ink") },
    };
    const whole = new THREE.BufferGeometry().setAttribute("position", new THREE.BufferAttribute(new Float32Array([-1, -1, 0, 3, -1, 0, -1, 3, 0]), 3));
    const over = new THREE.Mesh(whole, new THREE.RawShaderMaterial({ glslVersion: THREE.GLSL3, ...AROUND, uniforms: this.tells, transparent: true, depthTest: false, depthWrite: false }));
    over.frustumCulled = false;
    this.scene = new THREE.Scene().add(over);
  }

  /** @param {THREE.Vector2} size device px @param {number} ratio device px per css px */
  resize(size, ratio) {
    this.marks.setSize(size.x, size.y);
    this.tells.screen.value.copy(size);
    this.tells.wide.value = LINE_PX * ratio;
  }

  /** @param {THREE.WebGLRenderer} renderer @param {THREE.Scene} things @param {THREE.Camera} eye @param {THREE.Object3D | undefined} chosen
   * @param {THREE.Object3D | undefined} pointed */
  draw(renderer, things, eye, chosen, pointed) {
    const both = [chosen, pointed === chosen ? undefined : pointed];
    if (!both.some((one) => one?.visible)) return;
    renderer.setRenderTarget(this.marks);
    renderer.setClearColor(0, 0);
    renderer.clear();
    const seen = things.children.map((one) => one.visible);
    things.overrideMaterial = this.mark;
    both.forEach((marked, k) => {
      if (!marked) return;
      things.children.forEach((one, i) => (one.visible = one === marked && seen[i]));
      this.mark.uniforms.mark.value.set(1 - k, k, 0, 1);
      renderer.render(things, eye);
    });
    things.overrideMaterial = null;
    things.children.forEach((one, i) => (one.visible = seen[i]));
    renderer.setRenderTarget(null);
    renderer.render(this.scene, eye);
  }
}
