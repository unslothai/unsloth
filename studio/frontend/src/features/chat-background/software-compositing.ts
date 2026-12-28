// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/* Software compositing recomputes each blur every frame. */

export const SOFTWARE_RENDERER = /swiftshader|llvmpipe|softpipe|basic render/i;
export const SOFTWARE_OVERRIDE_KEY = "unsloth_software_compositing";
export const SOFTWARE_OVERRIDE_GLOBAL = "__UNSLOTH_SOFTWARE_COMPOSITING__";

type GL = Pick<WebGLRenderingContext, "getExtension" | "getParameter" | "RENDERER">;

export interface CompositingEnv {
  webgl(): GL | null;
  override(): boolean | null;
}

export function rendererOf(gl: GL): string {
  const info = gl.getExtension("WEBGL_debug_renderer_info") as { UNMASKED_RENDERER_WEBGL: number } | null;
  const name = info ? gl.getParameter(info.UNMASKED_RENDERER_WEBGL) : gl.getParameter(gl.RENDERER);
  return typeof name === "string" ? name : "";
}

export function detectSoftwareCompositing(env: CompositingEnv): boolean {
  const forced = env.override();
  if (forced !== null) return forced;
  let gl: GL | null = null;
  try {
    gl = env.webgl();
  } catch {
    gl = null;
  }
  if (!gl) return true;
  try {
    return SOFTWARE_RENDERER.test(rendererOf(gl));
  } finally {
    // Release now: browsers cap live WebGL contexts.
    (gl.getExtension("WEBGL_lose_context") as { loseContext(): void } | null)?.loseContext();
  }
}

function parseOverride(value: unknown): boolean | null {
  if (value === true || value === "1" || value === "true") return true;
  if (value === false || value === "0" || value === "false") return false;
  return null;
}

export const browserCompositingEnv: CompositingEnv = {
  webgl() {
    if (typeof document === "undefined") return null;
    const canvas = document.createElement("canvas");
    return (canvas.getContext("webgl") ?? canvas.getContext("experimental-webgl")) as GL | null;
  },
  override() {
    const flag = parseOverride((globalThis as Record<string, unknown>)[SOFTWARE_OVERRIDE_GLOBAL]);
    if (flag !== null) return flag;
    try {
      return parseOverride(globalThis.localStorage?.getItem(SOFTWARE_OVERRIDE_KEY));
    } catch {
      return null;
    }
  },
};

let cached: boolean | undefined;

export function softwareCompositing(env: CompositingEnv = browserCompositingEnv): boolean {
  if (cached === undefined) cached = detectSoftwareCompositing(env);
  return cached;
}

export function resetSoftwareCompositing(): void {
  cached = undefined;
}
