import { isTauri } from "@/lib/api-base";

type InAppLinkHandler = (url: string) => boolean;

let inAppLinkHandler: InAppLinkHandler | null = null;

export function setInAppLinkHandler(handler: InAppLinkHandler | null): void {
  inAppLinkHandler = handler;
}

const EXTERNAL_SCHEMES = /^(https?|mailto):/i;

function isLinuxDesktop(): boolean {
  if (typeof navigator === "undefined") return false;
  return `${navigator.platform} ${navigator.userAgent}`.toLowerCase().includes("linux");
}

/** Rejects when nothing could open it. Linux only: a failed xdg-open falls back to the desktop portal,
 * which reaches the host browser from a distrobox, where xdg-open finds no display. */
export async function openExternalUrl(url: string): Promise<void> {
  if (!EXTERNAL_SCHEMES.test(url.trim())) throw new Error(`Not a web link: ${url}`);
  if (!isTauri) {
    window.open(url, "_blank", "noopener,noreferrer");
    return;
  }
  const { openUrl } = await import("@tauri-apps/plugin-opener");
  try {
    await openUrl(url);
  } catch (launchError) {
    if (!isLinuxDesktop()) throw new Error(String(launchError));
    const { invoke } = await import("@tauri-apps/api/core");
    try {
      await invoke("open_url_portal", { url });
    } catch (portalError) {
      throw new Error(`${String(launchError)}; ${String(portalError)}`);
    }
  }
}

export function openExternalLink(url: string): void {
  if (!EXTERNAL_SCHEMES.test(url.trim())) return;
  openExternalUrl(url).catch(console.error);
}

export function openLink(url: string): boolean {
  if (!url) return false;
  url = url.replace(/[\t\n\r]/g, "");
  let start = 0;
  let end = url.length;
  while (start < end && url.charCodeAt(start) <= 0x20) start++;
  while (end > start && url.charCodeAt(end - 1) <= 0x20) end--;
  url = url.slice(start, end);

  if (/^https?:/i.test(url) && !url.includes("://")) {
    try {
      url = new URL(url).href;
    } catch {
      return true;
    }
  }

  // `//host` is another site; native navigation would replace Studio's page.
  if (/^[\\/]{2}/.test(url)) {
    try {
      url = new URL(`https:${url}`).href;
    } catch {
      return true;
    }
  }

  if (url.startsWith("#")) {
    window.location.hash = url;
    return true;
  }

  if (!url.includes("://") && !url.startsWith("mailto:")) {
    return false;
  }

  if (/^https?:\/\//i.test(url) && inAppLinkHandler?.(url)) {
    return true;
  }

  openExternalLink(url);
  return true;
}
