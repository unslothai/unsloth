// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// The holiday dialog's header: Michael's scene inside a three.js glass globe. Tap to shake it,
// drag to turn it. It only renders while something moves: once the snow settles the loop stops
// until the next shake, so an open dialog idles at zero frames. Loaded with the dialog only.

import {
  AmbientLight,
  BackSide,
  BufferGeometry,
  CanvasTexture,
  CircleGeometry,
  Color,
  CylinderGeometry,
  DirectionalLight,
  Float32BufferAttribute,
  FrontSide,
  Group,
  Mesh,
  MeshStandardMaterial,
  PerspectiveCamera,
  PlaneGeometry,
  Points,
  PointsMaterial,
  SRGBColorSpace,
  Scene,
  ShaderMaterial,
  SphereGeometry,
  type Texture,
  TextureLoader,
  TorusGeometry,
  WebGLRenderer,
} from "three";

export type SnowGlobe = {
  shake: (power?: number) => void;
  setScene: (src: string) => void;
  setColors: (base: string, ring: string) => void;
  setStill: (still: boolean) => void;
  destroy: () => void;
};

const GLASS_VERT = `
varying vec3 vN; varying vec3 vV;
void main() {
  vec4 mv = modelViewMatrix * vec4(position, 1.0);
  vN = normalize(normalMatrix * normal);
  vV = normalize(-mv.xyz);
  gl_Position = projectionMatrix * mv;
}`;
const GLASS_FRAG = `
uniform vec3 uTint; uniform float uSide;
varying vec3 vN; varying vec3 vV;
void main() {
  vec3 n = normalize(vN) * uSide;
  float fres = pow(1.0 - max(dot(n, vV), 0.0), 2.4);
  // A window highlight, upper left, like the reflection on a real globe.
  vec3 L = normalize(vec3(-0.55, 0.6, 0.6));
  float spec = pow(max(dot(reflect(-L, n), vV), 0.0), 60.0);
  gl_FragColor = vec4(mix(uTint, vec3(1.0), spec), fres * 0.55 + spec * 0.9 + 0.04);
}`;

const ART = 1.45;
const SNOW_Y = -0.5;
const N = 240;
const MAX_DPR = 2;

function dotTexture(): CanvasTexture {
  const c = document.createElement("canvas");
  c.width = c.height = 32;
  const x = c.getContext("2d");
  if (x) {
    const g = x.createRadialGradient(16, 16, 0, 16, 16, 16);
    g.addColorStop(0, "rgba(255,255,255,1)");
    g.addColorStop(0.5, "rgba(255,255,255,0.8)");
    g.addColorStop(1, "rgba(255,255,255,0)");
    x.fillStyle = g;
    x.fillRect(0, 0, 32, 32);
  }
  return new CanvasTexture(c);
}

export function createSnowGlobe(
  host: HTMLElement,
  opts: { scene: string; still: boolean },
): SnowGlobe | null {
  const canvas = document.createElement("canvas");
  canvas.setAttribute("aria-hidden", "true");
  canvas.style.cssText =
    "display:block;width:100%;height:100%;touch-action:none;cursor:grab";
  host.appendChild(canvas);
  let renderer: WebGLRenderer;
  try {
    renderer = new WebGLRenderer({
      canvas,
      alpha: true,
      antialias: true,
      powerPreference: "low-power",
    });
  } catch {
    canvas.remove();
    return null;
  }
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, MAX_DPR));
  renderer.outputColorSpace = SRGBColorSpace;

  const scene = new Scene();
  const camera = new PerspectiveCamera(28, 1, 0.1, 50);
  camera.position.set(0, 0.35, 5.1);
  camera.lookAt(0, -0.12, 0);
  scene.add(new AmbientLight(0xffffff, 1.4));
  const sun = new DirectionalLight(0xffffff, 2.2);
  sun.position.set(-2, 3, 4);
  scene.add(sun);

  const globe = new Group();
  scene.add(globe);

  // The art stands on the snow and is clipped to the inside of the glass.
  const loader = new TextureLoader();
  let artTex: Texture | null = null;
  const artMat = new ShaderMaterial({
    uniforms: { map: { value: null } },
    vertexShader: `varying vec2 vUv; varying vec2 vP;
      void main() { vUv = uv; vP = position.xy + vec2(0.0, ${(SNOW_Y + ART / 2).toFixed(3)});
      gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }`,
    fragmentShader: `uniform sampler2D map; varying vec2 vUv; varying vec2 vP;
      void main() { if (length(vP) > 0.95) discard; vec4 c = texture2D(map, vUv); if (c.a < 0.02) discard;
      gl_FragColor = c;
      #include <colorspace_fragment>
      }`,
    transparent: true,
  });
  const art = new Mesh(new PlaneGeometry(ART, ART), artMat);
  art.position.set(0, SNOW_Y + ART / 2, -0.05);
  art.visible = false;

  const mound = new Mesh(
    new SphereGeometry(
      0.95,
      40,
      12,
      0,
      Math.PI * 2,
      Math.PI * 0.676,
      Math.PI * 0.324,
    ),
    new MeshStandardMaterial({ color: 0xf4f8ff, roughness: 0.9 }),
  );
  const surface = new Mesh(
    new CircleGeometry(0.81, 40),
    new MeshStandardMaterial({ color: 0xffffff, roughness: 0.95 }),
  );
  surface.rotation.x = -Math.PI / 2;
  surface.position.y = SNOW_Y;

  const sphere = new SphereGeometry(1, 48, 32);
  const glass = (side: typeof BackSide | typeof FrontSide, sign: number) =>
    new ShaderMaterial({
      uniforms: {
        uTint: { value: new Color("#cfeaff") },
        uSide: { value: sign },
      },
      vertexShader: GLASS_VERT,
      fragmentShader: GLASS_FRAG,
      transparent: true,
      depthWrite: false,
      side,
    });
  const back = new Mesh(sphere, glass(BackSide, -1));
  const front = new Mesh(sphere, glass(FrontSide, 1));
  back.renderOrder = 1;
  front.renderOrder = 3;

  const baseMat = new MeshStandardMaterial({
    color: 0x1f7a2c,
    roughness: 0.5,
    metalness: 0.1,
  });
  const base = new Mesh(new CylinderGeometry(0.82, 1.0, 0.42, 48), baseMat);
  base.position.y = -0.98;
  const ringMat = new MeshStandardMaterial({
    color: 0xffcc00,
    roughness: 0.3,
    metalness: 0.8,
  });
  const ring = new Mesh(new TorusGeometry(0.82, 0.045, 12, 48), ringMat);
  ring.rotation.x = Math.PI / 2;
  ring.position.y = -0.77;

  // Snow inside the water: a few hundred points, stepped on the CPU only while the loop runs.
  const pos = new Float32Array(N * 3);
  const vel = new Float32Array(N * 3);
  for (let i = 0; i < N; i++) {
    const r = Math.cbrt(Math.random()) * 0.85;
    const th = Math.random() * Math.PI * 2;
    const ph = Math.acos(2 * Math.random() - 1);
    pos[i * 3] = r * Math.sin(ph) * Math.cos(th);
    pos[i * 3 + 1] = r * Math.cos(ph);
    pos[i * 3 + 2] = r * Math.sin(ph) * Math.sin(th) * 0.6;
  }
  const geo = new BufferGeometry();
  const posAttr = new Float32BufferAttribute(pos, 3);
  geo.setAttribute("position", posAttr);
  const dot = dotTexture();
  const flakes = new Points(
    geo,
    new PointsMaterial({
      size: 0.09,
      map: dot,
      transparent: true,
      depthWrite: false,
      color: 0xffffff,
    }),
  );
  flakes.renderOrder = 2;
  globe.add(art, mound, surface, back, front, base, ring, flakes);

  let still = opts.still;
  let wobble = 0;
  let rotTarget = 0;
  let raf = 0;
  let last = 0;
  let quietFor = 0;

  const step = (dt: number): number => {
    let energy = 0;
    const drag = Math.exp(-2.6 * dt);
    const swirl = 0.6 * dt;
    for (let j = 0; j < N * 3; j += 3) {
      vel[j + 1] -= 0.9 * dt;
      vel[j] += -pos[j + 2] * swirl;
      vel[j + 2] += pos[j] * swirl;
      vel[j] *= drag;
      vel[j + 1] *= drag;
      vel[j + 2] *= drag;
      pos[j] += vel[j] * dt;
      pos[j + 1] += vel[j + 1] * dt;
      pos[j + 2] += vel[j + 2] * dt;
      const d = Math.hypot(pos[j], pos[j + 1], pos[j + 2] / 0.6);
      if (d > 0.9) {
        const k = 0.9 / d;
        pos[j] *= k;
        pos[j + 1] *= k;
        pos[j + 2] *= k;
        vel[j] *= -0.3;
        vel[j + 1] *= -0.3;
        vel[j + 2] *= -0.3;
      }
      if (pos[j + 1] < SNOW_Y + 0.01) {
        pos[j + 1] = SNOW_Y + 0.01;
        vel[j] *= 0.2;
        vel[j + 1] = 0;
        vel[j + 2] *= 0.2;
      } else {
        energy += 1;
      }
    }
    posAttr.needsUpdate = true;
    return energy;
  };

  const render = () => renderer.render(scene, camera);

  const frame = (now: number) => {
    raf = 0;
    const dt = Math.min(0.04, (now - last) / 1000);
    last = now;
    const falling = still ? 0 : step(dt);
    wobble *= Math.exp(-3 * dt);
    globe.rotation.z = Math.sin(now / 90) * wobble * 0.25;
    globe.rotation.y += (rotTarget - globe.rotation.y) * 0.12;
    render();
    const moving =
      falling > 0 ||
      wobble > 0.002 ||
      Math.abs(rotTarget - globe.rotation.y) > 0.001;
    quietFor = moving ? 0 : quietFor + dt;
    // Sleep once everything has settled; a shake or a drag wakes it.
    if (quietFor < 0.2 && !document.hidden) {
      raf = requestAnimationFrame(frame);
    }
  };
  const wake = () => {
    if (raf) {
      return;
    }
    last = performance.now();
    quietFor = 0;
    raf = requestAnimationFrame(frame);
  };

  const shake = (power = 1) => {
    if (still) {
      return;
    }
    for (let j = 0; j < N * 3; j += 3) {
      vel[j] += (Math.random() - 0.5) * 2.2 * power;
      vel[j + 1] += (0.6 + Math.random() * 1.8) * power;
      vel[j + 2] += (Math.random() - 0.5) * 1.2 * power;
    }
    wobble = 0.35 * power;
    wake();
  };

  const resize = () => {
    const w = host.clientWidth;
    const h = host.clientHeight;
    if (!(w && h)) {
      return;
    }
    renderer.setSize(w, h, false);
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
    render();
  };
  const ro = new ResizeObserver(resize);
  ro.observe(host);

  let down: { x: number; t: number } | null = null;
  let dragX = 0;
  const onDown = (e: PointerEvent) => {
    down = { x: e.clientX, t: performance.now() };
    canvas.setPointerCapture(e.pointerId);
  };
  const onMove = (e: PointerEvent) => {
    if (!down) {
      return;
    }
    const dx = e.clientX - down.x;
    rotTarget = Math.max(-0.6, Math.min(0.6, dx / 200));
    if (Math.abs(dx - dragX) > 12) {
      shake(0.35);
    }
    dragX = dx;
    wake();
  };
  const onUp = () => {
    if (down && performance.now() - down.t < 250 && Math.abs(dragX) < 6) {
      shake(1);
    }
    down = null;
    dragX = 0;
    rotTarget = 0;
    wake();
  };
  canvas.addEventListener("pointerdown", onDown);
  canvas.addEventListener("pointermove", onMove);
  canvas.addEventListener("pointerup", onUp);
  canvas.addEventListener("pointercancel", onUp);

  const setScene = (src: string) => {
    loader.load(src, (tex) => {
      tex.colorSpace = SRGBColorSpace;
      artTex?.dispose();
      artTex = tex;
      artMat.uniforms.map.value = tex;
      art.visible = true;
      render();
    });
  };
  setScene(opts.scene);
  resize();
  shake(0.8);

  return {
    shake,
    setScene,
    setColors(baseColor, ringColor) {
      baseMat.color.set(baseColor).lerp(new Color(0x000000), 0.35);
      ringMat.color.set(ringColor);
      render();
    },
    setStill(next) {
      still = next;
      render();
    },
    destroy() {
      cancelAnimationFrame(raf);
      ro.disconnect();
      canvas.removeEventListener("pointerdown", onDown);
      canvas.removeEventListener("pointermove", onMove);
      canvas.removeEventListener("pointerup", onUp);
      canvas.removeEventListener("pointercancel", onUp);
      scene.traverse((o) => {
        if (o instanceof Mesh || o instanceof Points) {
          o.geometry.dispose();
          const m = o.material;
          for (const mat of Array.isArray(m) ? m : [m]) {
            mat.dispose();
          }
        }
      });
      artTex?.dispose();
      dot.dispose();
      renderer.dispose();
      renderer.forceContextLoss();
      canvas.remove();
    },
  };
}
