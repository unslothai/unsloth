// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified 2026-11-26: add normalized remote API targets while preserving local loopback routing.
// Modified 2026-11-27: expose target generations for stale async response fencing.

import type { ApiTarget } from './api-target.ts'

let apiBase = ''

function detectTauri(): boolean {
  if (typeof window === 'undefined') {
    return false
  }
  return (
    '__TAURI__' in window ||
    '__TAURI_INTERNALS__' in window ||
    window.location?.protocol === 'tauri:'
  )
}

const isTauri = detectTauri()

if (isTauri) {
  // never connects; real port arrives via server-port
  apiBase = 'http://127.0.0.1:0'
}

const initialApiBase = apiBase
const initialApiTarget: ApiTarget = { kind: 'local', port: 0 }
let apiTarget: ApiTarget = initialApiTarget
let apiTargetGeneration = 0
const apiTargetListeners = new Set<() => void>()

/** Lets UI state follow a live target mutation that does not reload the page. */
export function subscribeApiTarget(listener: () => void): () => void {
  apiTargetListeners.add(listener)
  return () => {
    apiTargetListeners.delete(listener)
  }
}

function publishApiTarget() {
  apiTargetGeneration += 1
  for (const listener of apiTargetListeners) listener()
}

const LOOPBACK_BASE_PORT = /^https?:\/\/127\.0\.0\.1:(\d+)$/

export function resetApiBase() {
  if (apiBase === initialApiBase && apiTarget.kind === 'local' && apiTarget.port === 0) return
  apiBase = initialApiBase
  apiTarget = initialApiTarget
  publishApiTarget()
}

export function setApiBase(port: number) {
  const nextBase = `http://127.0.0.1:${port}`
  // A repeated server-port event is not a target switch; publishing it would
  // trip generation fences for work still aimed at the same destination.
  if (apiBase === nextBase && apiTarget.kind === 'local' && apiTarget.port === port) return
  apiBase = nextBase
  apiTarget = { kind: 'local', port }
  publishApiTarget()
}

/** Applies a remote base already normalized by api-target; keeps this leaf module import-free. */
export function applyRemoteApiBase(profileId: string, baseUrl: string) {
  if (!profileId.trim()) {
    throw new Error('A remote API target requires a profile ID')
  }
  if (apiBase === baseUrl && apiTarget.kind === 'remote' && apiTarget.profileId === profileId && apiTarget.baseUrl === baseUrl) return
  apiBase = baseUrl
  apiTarget = { kind: 'remote', profileId, baseUrl }
  publishApiTarget()
}

export function getApiTarget(): ApiTarget {
  return apiTarget
}

/** Changes on every successful target mutation, including a return to an earlier profile. */
export function getApiTargetGeneration(): number {
  return apiTargetGeneration
}

export function getApiBase(): string {
  return apiBase
}

/** null when no port is known yet (the placeholder base is port 0). */
export function getApiPort(): number | null {
  const match = LOOPBACK_BASE_PORT.exec(apiBase)
  if (!match) {
    return null
  }
  const port = Number(match[1])
  return Number.isInteger(port) && port > 0 && port <= 65535 ? port : null
}

export function apiUrl(path: string): string {
  if (path.startsWith('http')) return path
  return `${apiBase}${path}`
}

/** True when url is served by this Studio backend, so a request to it may carry the sign-in. */
export function isStudioUrl(url: string): boolean {
  const page = typeof window === 'undefined' ? 'http://localhost/' : window.location.href
  try {
    // Resolved, not prefixed: "HTTPS://x" and "//x" are other hosts.
    const studio = new URL(apiBase || page)
    return new URL(url, studio).origin === studio.origin
  } catch {
    return false
  }
}

// Media tools link to the backend origin-relative; Desktop's webview origin is not the backend's.
export function backendPathUrl(url: string): string {
  return /^\/(v1|api)\//.test(url) ? apiUrl(url) : url
}

// Signed backend media (the token is the credential): Desktop's img-src blocks the loopback backend, so fetch it.
export function desktopSignedMediaPath(url: string): string | null {
  return apiBase && /^\/(?:api|v1)\/[^?#]+\/file-signed\?token=[^&#]+$/.test(url) ? url : null
}

// Unsigned links 401: navigation has no Authorization header; leading segments are a proxy
// root_path; isStudioUrl resolves like fetch: backslash, tab or newline spellings are other hosts.
export function protectedBackendPath(url: string): string | null {
  return /^(?:\/[^/?#]+)*?\/(?:v1|api)\/[^?#]+(?:\?[^#]*)?$/.test(url) &&
    !/\/file-signed\?/.test(url) &&
    isStudioUrl(url)
    ? url
    : null
}

// Gallery files and video frames load with the session; an image naming a route that forwards or
// acts on the query (the Hub relay) is never fetched; nested /api or /v1 cannot pass.
export function protectedBackendMediaPath(url: string): string | null {
  const path = protectedBackendPath(url)
  if (path === null) return null
  const at = path.search(/\/(?:api|v1)\//)
  return at >= 0 &&
    /^\/(?:api|v1)\/(?:inference\/)?(?:images|video|audio)\/gallery\/[^/?#]+\/(?:file|frame)(?:\?[^#]*)?$/.test(
      path.slice(at),
    )
    ? path
    : null
}

// Signed gallery media: the URL token is the credential, no session; a plain img may load it.
export function isSignedGalleryMediaUrl(url: string): boolean {
  if (!isStudioUrl(url)) return false
  const page = typeof window === 'undefined' ? 'http://localhost/' : window.location.href
  try {
    const parsed = new URL(url, apiBase || page)
    const at = parsed.pathname.search(/\/(?:api|v1)\//)
    return (
      at >= 0 &&
      /^\/(?:api|v1)\/(?:inference\/)?(?:images|video|audio)\/gallery\/[^/]+\/file-signed$/.test(
        parsed.pathname.slice(at),
      ) &&
      parsed.searchParams.has('token')
    )
  } catch {
    return false
  }
}

/** A URL naming one of this backend's /api or /v1 routes, however it is spelled. */
export function isBackendRouteUrl(url: string): boolean {
  if (!isStudioUrl(url)) return false
  const page = typeof window === 'undefined' ? 'http://localhost/' : window.location.href
  try {
    return /\/(?:api|v1)(?:\/|$)/.test(new URL(url, apiBase || page).pathname)
  } catch {
    return false
  }
}

export { isTauri }
