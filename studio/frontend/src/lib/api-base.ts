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

/** One of the desktop app's extra windows (chat_windows.rs): the web app, with no shell commands to call. */
function detectChatWindow(): boolean {
  if (typeof window === 'undefined') return false
  const shell = (window as { __TAURI_INTERNALS__?: { metadata?: { currentWebview?: { label?: string } } } })
    .__TAURI_INTERNALS__
  return /^chat-\d+$/.test(shell?.metadata?.currentWebview?.label ?? '')
}

const inDesktopApp = detectTauri()
const isChatWindow = detectChatWindow()
const isTauri = inDesktopApp && !isChatWindow

if (inDesktopApp) {
  apiBase = 'http://127.0.0.1:0'
}

const initialApiBase = apiBase

const LOOPBACK_BASE_PORT = /^https?:\/\/127\.0\.0\.1:(\d+)$/

export function resetApiBase() {
  apiBase = initialApiBase
}

// The main window finds the backend, and may find it on another port after a restart.
const PORT_KEY = 'unsloth_desktop_port'

export function setApiBase(port: number) {
  apiBase = `http://127.0.0.1:${port}`
  if (!isTauri) return
  try {
    localStorage.setItem(PORT_KEY, String(port))
  } catch {
    // Only chat windows need it.
  }
}

if (isChatWindow) {
  const follow = () => {
    const port = Number(localStorage.getItem(PORT_KEY))
    if (port > 0) setApiBase(port)
  }
  follow()
  window.addEventListener('storage', ({ key }) => {
    if (key === PORT_KEY) follow()
  })
}

export function getApiBase(): string {
  return apiBase
}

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

export function isStudioUrl(url: string): boolean {
  const page = typeof window === 'undefined' ? 'http://localhost/' : window.location.href
  try {
    const studio = new URL(apiBase || page)
    return new URL(url, studio).origin === studio.origin
  } catch {
    return false
  }
}

export function backendPathUrl(url: string): string {
  return /^\/(v1|api)\//.test(url) ? apiUrl(url) : url
}

export function desktopSignedMediaPath(url: string): string | null {
  return apiBase && /^\/(?:api|v1)\/[^?#]+\/file-signed\?token=[^&#]+$/.test(url) ? url : null
}

// Resolve like fetch: odd spellings can name other hosts.
export function protectedBackendPath(url: string): string | null {
  return /^(?:\/[^/?#]+)*?\/(?:v1|api)\/[^?#]+(?:\?[^#]*)?$/.test(url) &&
    !/\/file-signed\?/.test(url) &&
    isStudioUrl(url)
    ? url
    : null
}

// Never allow routes that forward or act on the query.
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

// URL is the credential: <img> may load it.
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

export function isBackendRouteUrl(url: string): boolean {
  if (!isStudioUrl(url)) return false
  const page = typeof window === 'undefined' ? 'http://localhost/' : window.location.href
  try {
    return /\/(?:api|v1)(?:\/|$)/.test(new URL(url, apiBase || page).pathname)
  } catch {
    return false
  }
}

export { inDesktopApp, isChatWindow, isTauri }
