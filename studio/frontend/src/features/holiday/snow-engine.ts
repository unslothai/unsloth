// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Falling snow: one WebGL draw call a frame. Every flake's path is a function of time in the
// vertex shader, so the CPU uploads nothing per frame; a 2D canvas runs the same paths where
// compositing is in software. Loaded on demand (holiday-snow.tsx), never on the startup path.

export type SnowOptions = {
  color: string;
  /** Draw one still frame and stop (reduced motion). */
  still: boolean;
  software: boolean;
};

export type Snow = {
  update: (next: Partial<SnowOptions>) => void;
  destroy: () => void;
  readonly renderer: "webgl" | "2d";
};

const FPS = 30;
const MAX_DPR = 1.5;
// Flakes per CSS pixel of area, capped so a 4K window costs the same as a laptop.
const DENSITY = 1 / 11000;
const MAX_FLAKES = 150;
const SPRITE = 64;

type Flake = { x: number; seed: number; depth: number; speed: number };

function makeFlakes(n: number): Flake[] {
  return Array.from({ length: n }, () => {
    const depth = Math.random() ** 1.7;
    return {
      x: Math.random(),
      seed: Math.random(),
      depth,
      speed: 0.035 + depth * 0.05 + Math.random() * 0.015,
    };
  });
}

/** Six spokes with a V on each, in the Drive art's style. */
function drawFlake(ctx: CanvasRenderingContext2D, size: number, color: string) {
  const c = size / 2;
  const r = size * 0.42;
  ctx.save();
  ctx.translate(c, c);
  ctx.strokeStyle = color;
  ctx.lineCap = "round";
  ctx.lineWidth = size * 0.08;
  ctx.beginPath();
  for (let i = 0; i < 6; i++) {
    const a = (i * Math.PI) / 3;
    const s = Math.sin(a);
    const co = Math.cos(a);
    const pt = (px: number, py: number): [number, number] => [
      px * co - py * s,
      px * s + py * co,
    ];
    ctx.moveTo(0, 0);
    ctx.lineTo(...pt(0, -r));
    for (const [at, len] of [
      [0.48, 0.2],
      [0.74, 0.14],
    ] as const) {
      ctx.moveTo(...pt(0, -r * at));
      ctx.lineTo(...pt(-r * len, -r * (at + len)));
      ctx.moveTo(...pt(0, -r * at));
      ctx.lineTo(...pt(r * len, -r * (at + len)));
    }
  }
  ctx.stroke();
  ctx.restore();
}

function sprite(color: string): HTMLCanvasElement {
  const c = document.createElement("canvas");
  c.width = c.height = SPRITE;
  const ctx = c.getContext("2d");
  if (ctx) {
    drawFlake(ctx, SPRITE, color);
  }
  return c;
}

const HEX = /^#?([0-9a-f]{6})$/i;

function rgb(color: string): [number, number, number] {
  const m = HEX.exec(color.trim());
  const n = m ? Number.parseInt(m[1], 16) : 0xffffff;
  return [((n >> 16) & 255) / 255, ((n >> 8) & 255) / 255, (n & 255) / 255];
}

// Shared by both renderers so a flake falls the same way in each.
// y wraps through the window plus a margin; x sways with depth.
const VERT = `
attribute vec4 aFlake; // x (0..1), seed, depth (0 far..1 near), speed
uniform float uTime, uPx;
uniform vec2 uSize;
varying float vDepth, vSpin, vKind;
void main() {
  float depth = aFlake.z, seed = aFlake.y;
  float y = fract(seed + uTime * aFlake.w) * (uSize.y + 40.0) - 20.0;
  float x = aFlake.x * uSize.x + sin(uTime * (0.4 + depth * 0.5) + seed * 40.0) * (6.0 + depth * 18.0);
  gl_Position = vec4(x / uSize.x * 2.0 - 1.0, 1.0 - y / uSize.y * 2.0, 0.0, 1.0);
  vKind = step(0.72, depth);
  gl_PointSize = (mix(2.0, 5.0, depth) + vKind * (6.0 + depth * 8.0)) * uPx;
  vDepth = depth;
  vSpin = uTime * (0.3 + seed) + seed * 6.28;
}`;

const FRAG = `
precision mediump float;
uniform sampler2D uSprite;
uniform vec3 uColor;
varying float vDepth, vSpin, vKind;
void main() {
  vec2 p = gl_PointCoord - 0.5;
  float a;
  if (vKind > 0.5) {
    float s = sin(vSpin), c = cos(vSpin);
    a = texture2D(uSprite, vec2(c * p.x - s * p.y, s * p.x + c * p.y) + 0.5).a;
  } else {
    a = smoothstep(0.5, 0.15, length(p));
  }
  float alpha = a * mix(0.35, 0.9, vDepth);
  gl_FragColor = vec4(uColor * alpha, alpha);
}`;

function createWebGL(
  canvas: HTMLCanvasElement,
  opts: SnowOptions,
  flakes: Flake[],
): Snow | null {
  const gl = canvas.getContext("webgl", {
    alpha: true,
    antialias: false,
    depth: false,
    stencil: false,
    premultipliedAlpha: true,
    powerPreference: "low-power",
  });
  if (!gl) {
    return null;
  }
  const shader = (type: number, src: string) => {
    const s = gl.createShader(type);
    if (!s) {
      return null;
    }
    gl.shaderSource(s, src);
    gl.compileShader(s);
    return gl.getShaderParameter(s, gl.COMPILE_STATUS) ? s : null;
  };
  const vs = shader(gl.VERTEX_SHADER, VERT);
  const fs = shader(gl.FRAGMENT_SHADER, FRAG);
  const prog = gl.createProgram();
  if (!(vs && fs && prog)) {
    return null;
  }
  gl.attachShader(prog, vs);
  gl.attachShader(prog, fs);
  gl.linkProgram(prog);
  if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
    return null;
  }
  // biome-ignore lint/correctness/useHookAtTopLevel: WebGL, not a React hook.
  gl.useProgram(prog);

  const data = new Float32Array(
    flakes.flatMap((f) => [f.x, f.seed, f.depth, f.speed]),
  );
  const buf = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, buf);
  gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW);
  const loc = gl.getAttribLocation(prog, "aFlake");
  gl.enableVertexAttribArray(loc);
  gl.vertexAttribPointer(loc, 4, gl.FLOAT, false, 0, 0);

  const tex = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, tex);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  gl.texImage2D(
    gl.TEXTURE_2D,
    0,
    gl.RGBA,
    gl.RGBA,
    gl.UNSIGNED_BYTE,
    sprite("#ffffff"),
  );

  gl.enable(gl.BLEND);
  gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
  const u = (n: string) => gl.getUniformLocation(prog, n);
  const uTime = u("uTime");
  const uSize = u("uSize");
  const uPx = u("uPx");
  const uColor = u("uColor");
  gl.uniform1i(u("uSprite"), 0);

  return loop(
    canvas,
    opts,
    "webgl",
    (t, w, h, px, color) => {
      gl.viewport(0, 0, canvas.width, canvas.height);
      gl.clearColor(0, 0, 0, 0);
      gl.clear(gl.COLOR_BUFFER_BIT);
      gl.uniform1f(uTime, t);
      gl.uniform2f(uSize, w, h);
      gl.uniform1f(uPx, px);
      gl.uniform3fv(uColor, color);
      gl.drawArrays(gl.POINTS, 0, flakes.length);
    },
    () => {
      gl.deleteBuffer(buf);
      gl.deleteTexture(tex);
      gl.deleteProgram(prog);
      gl.deleteShader(vs);
      gl.deleteShader(fs);
      gl.getExtension("WEBGL_lose_context")?.loseContext();
    },
  );
}

function create2D(
  canvas: HTMLCanvasElement,
  opts: SnowOptions,
  flakes: Flake[],
): Snow | null {
  const ctx = canvas.getContext("2d");
  if (!ctx) {
    return null;
  }
  let tint = "";
  let img = sprite("#ffffff");
  return loop(
    canvas,
    opts,
    "2d",
    (t, w, h, px, color) => {
      const hex = color.join();
      if (hex !== tint) {
        tint = hex;
        const [r, g, b] = color.map((c) => Math.round(c * 255));
        img = sprite(`rgb(${r} ${g} ${b})`);
      }
      ctx.setTransform(px, 0, 0, px, 0, 0);
      ctx.clearRect(0, 0, w, h);
      ctx.fillStyle = `rgb(${color.map((c) => Math.round(c * 255)).join(" ")})`;
      for (const f of flakes) {
        const y = ((f.seed + t * f.speed) % 1) * (h + 40) - 20;
        const x =
          f.x * w +
          Math.sin(t * (0.4 + f.depth * 0.5) + f.seed * 40) *
            (6 + f.depth * 18);
        ctx.globalAlpha = 0.35 + f.depth * 0.55;
        if (f.depth >= 0.72) {
          const s = 6 + f.depth * 8 + 5;
          ctx.drawImage(img, x - s / 2, y - s / 2, s, s);
        } else {
          const r = (2 + f.depth * 3) / 2;
          ctx.beginPath();
          ctx.arc(x, y, r, 0, Math.PI * 2);
          ctx.fill();
        }
      }
      ctx.globalAlpha = 1;
    },
    () => {
      // A 2D context holds no GPU objects to free.
    },
  );
}

/** Frame pacing, sizing, visibility and teardown shared by both renderers. */
function loop(
  canvas: HTMLCanvasElement,
  initial: SnowOptions,
  renderer: "webgl" | "2d",
  draw: (
    t: number,
    w: number,
    h: number,
    px: number,
    color: [number, number, number],
  ) => void,
  dispose: () => void,
): Snow {
  let opts = initial;
  let color = rgb(opts.color);
  let w = 0;
  let h = 0;
  let px = 1;
  let raf = 0;
  let last = 0;
  // A random phase so a reload does not restart every flake at the top.
  const start = performance.now() - Math.random() * 60_000;
  const frameMs = 1000 / FPS;

  const paint = (now: number) => {
    last = now;
    if (w > 0 && h > 0) {
      draw((now - start) / 1000, w, h, px, color);
    }
  };
  const tick = (now: number) => {
    raf = 0;
    if (document.hidden || opts.still) {
      return;
    }
    if (now - last >= frameMs - 1) {
      paint(now);
    }
    raf = requestAnimationFrame(tick);
  };
  const run = () => {
    if (!(raf || document.hidden || opts.still)) {
      raf = requestAnimationFrame(tick);
    }
  };
  const resize = () => {
    w = canvas.clientWidth;
    h = canvas.clientHeight;
    px = Math.min(window.devicePixelRatio || 1, MAX_DPR);
    canvas.width = Math.max(1, Math.round(w * px));
    canvas.height = Math.max(1, Math.round(h * px));
    // Resizing clears the canvas: repaint now so a still frame or a paused tab is not left blank.
    paint(performance.now());
  };
  const ro = new ResizeObserver(resize);
  ro.observe(canvas);
  document.addEventListener("visibilitychange", run);
  resize();
  run();

  return {
    renderer,
    update(next) {
      opts = { ...opts, ...next };
      color = rgb(opts.color);
      paint(performance.now());
      run();
    },
    destroy() {
      cancelAnimationFrame(raf);
      raf = 0;
      ro.disconnect();
      document.removeEventListener("visibilitychange", run);
      dispose();
    },
  };
}

/** Mounts a canvas in `host` and starts the snow; destroy() removes it again. */
export function createSnow(host: HTMLElement, opts: SnowOptions): Snow | null {
  const area = window.innerWidth * window.innerHeight;
  const n = Math.min(MAX_FLAKES, Math.max(24, Math.round(area * DENSITY)));
  const mount = () => {
    const canvas = document.createElement("canvas");
    canvas.setAttribute("aria-hidden", "true");
    canvas.style.cssText = "display:block;width:100%;height:100%";
    host.appendChild(canvas);
    return canvas;
  };
  const wrap = (snow: Snow | null, canvas: HTMLCanvasElement): Snow | null => {
    if (!snow) {
      canvas.remove();
      return null;
    }
    return {
      ...snow,
      destroy: () => {
        snow.destroy();
        canvas.remove();
      },
    };
  };
  if (!opts.software) {
    const canvas = mount();
    const gl = wrap(createWebGL(canvas, opts, makeFlakes(n)), canvas);
    if (gl) {
      return gl;
    }
  }
  // A canvas keeps the first context type it is asked for, so 2D gets a fresh one.
  const canvas = mount();
  return wrap(create2D(canvas, opts, makeFlakes(Math.round(n * 0.6))), canvas);
}
