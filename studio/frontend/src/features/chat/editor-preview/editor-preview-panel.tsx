// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  AlertCircleIcon,
  Cancel01Icon,
  ConnectIcon,
  Copy01Icon,
  Download01Icon,
  HelpCircleIcon,
  ThreeDViewIcon,
  Tick02Icon,
} from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { PlayIcon } from "@/lib/play-icon";
import { useCallback, useEffect, useId, useLayoutEffect, useRef, useState } from "react";
import { Alert } from "@/components/ui/alert";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Popover, PopoverContent, PopoverTrigger } from "@/components/ui/popover";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { Spinner } from "@/components/ui/spinner";
import { authFetch } from "@/features/auth";
import { copyToClipboard } from "@/lib/copy-to-clipboard";
import { ContractArrowsIcon, ExpandArrowsIcon } from "@/lib/expand-icons";
import { downloadBlobStreaming, isDownloadCancelled } from "@/lib/native-files";
import { cn } from "@/lib/utils";
import { EditorLogo } from "./editor-logo";
import { readFrames, readSocketFrames } from "./frame-stream";

const editors = {
  blender: "Blender",
  godot: "Godot",
  unity: "Unity",
  unreal: "Unreal Engine",
  roblox: "Roblox Studio",
};
const statusLabels = {
  waiting: "Waiting for editor",
  live: "Live",
  paused: "Waiting for frames",
  ended: "Disconnected",
};
type Editor = keyof typeof editors;
type LocalSession = { id: string; pairing: string; hosted?: undefined };
type HostedEditor = { id: string; editor: Editor };
type Session = LocalSession | (HostedEditor & { hosted: true; threadId: string });
type Gesture = Partial<Record<"orbit_x" | "orbit_y" | "pan_x" | "pan_y" | "zoom", number>>;

class PreviewRequestError extends Error {
  readonly status: number;

  constructor(message: string, status: number) {
    super(message);
    this.status = status;
  }
}

function isAccessError(error: unknown) {
  return error instanceof PreviewRequestError && (error.status === 401 || error.status === 403);
}

async function request(path: string, init?: RequestInit) {
  const response = await authFetch("/api/editor-preview" + path, init, { retryNetworkErrors: false });
  if (!response.ok) {
    const error = await response.json().catch(() => null);
    throw new PreviewRequestError(
      typeof error?.detail === "string" ? error.detail : "Editor preview request failed.",
      response.status,
    );
  }
  return response;
}

function close(id: string) {
  void request("/sessions/" + id, { method: "DELETE", keepalive: true }).catch(() => undefined);
}

function sessionPath(session: Session, action: string, params?: Record<string, string>) {
  if (!session.hosted) return "/sessions/" + session.id + action;
  const query = new URLSearchParams({ ...params, thread_id: session.threadId });
  return "/host/sessions/" + session.id + action + "?" + query;
}

export function EditorPreviewPanel({ onClose, threadId, shown = true }: { onClose?: () => void; threadId?: string | null; shown?: boolean }) {
  const titleId = useId();
  const controlsId = useId();
  const cloudflare = window.location.hostname.endsWith(".trycloudflare.com");
  const [editor, setEditor] = useState<Editor>("blender");
  const [session, setSession] = useState<Session>();
  const [status, setStatus] = useState<keyof typeof statusLabels>("waiting");
  const [showFrame, setShowFrame] = useState(false);
  const [fill, setFill] = useState(true);
  const [fullscreen, setFullscreen] = useState(false);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(cloudflare);
  const [copyStatus, setCopyStatus] = useState<"copied" | "failed">();
  const active = useRef<Session | undefined>(undefined);
  const mounted = useRef(false);
  const panel = useRef<HTMLElement>(null);
  const surface = useRef<HTMLCanvasElement>(null);
  const drag = useRef<{ id: number; x: number; y: number } | null>(null);
  const pending = useRef<Gesture>({});
  const timer = useRef(0);
  const sending = useRef(false);
  const hostedSocket = useRef<WebSocket | null>(null);
  const hidden = useRef(!shown);
  const drawLatest = useRef(() => {});
  useLayoutEffect(() => {
    hidden.current = !shown;
    if (shown) drawLatest.current();
  }, [shown]);

  const disconnect = useCallback(() => {
    if (active.current && !active.current.hosted) close(active.current.id);
    active.current = undefined;
    drag.current = null;
    pending.current = {};
    window.clearTimeout(timer.current);
    timer.current = 0;
  }, []);

  useEffect(() => {
    mounted.current = true;
    return () => {
      mounted.current = false;
      disconnect();
    };
  }, [disconnect]);

  useEffect(() => {
    const syncFullscreen = () => setFullscreen(document.fullscreenElement === panel.current);
    document.addEventListener("fullscreenchange", syncFullscreen);
    return () => document.removeEventListener("fullscreenchange", syncFullscreen);
  }, []);

  async function toggleFullscreen() {
    const viewport = panel.current;
    if (!viewport) return;
    try {
      if (document.fullscreenElement === viewport) await document.exitFullscreen();
      else await viewport.requestFullscreen();
    } catch {
      setError("Could not switch the viewport to fullscreen.");
    }
  }

  useEffect(() => {
    if (!cloudflare) return;
    if (!threadId) {
      setBusy(false);
      return;
    }
    const controller = new AbortController();
    const { signal } = controller;
    const path = "/host/sessions?" + new URLSearchParams({ thread_id: threadId });
    let timer = 0;
    async function refresh(threadId: string) {
      try {
        const response = await request(path, { signal });
        const available = (await response.json()) as HostedEditor[];
        if (signal.aborted) return;
        const target = available[0];
        setError("");
        if (target?.id !== active.current?.id) {
          disconnect();
          const next = target ? { ...target, hosted: true, threadId } as const : undefined;
          active.current = next;
          setStatus("waiting");
          setShowFrame(false);
          setSession(next);
        }
      } catch (cause) {
        if (!signal.aborted && (!active.current || isAccessError(cause))) {
          disconnect();
          setSession(undefined);
          setShowFrame(false);
          setError(cause instanceof Error ? cause.message : "Could not find this chat's editor viewport.");
        }
      } finally {
        if (!signal.aborted) {
          setBusy(false);
          timer = window.setTimeout(() => void refresh(threadId), 1250);
        }
      }
    }
    void refresh(threadId);
    return () => {
      controller.abort();
      window.clearTimeout(timer);
    };
  }, [cloudflare, disconnect, threadId]);

  useEffect(() => {
    if (!session) return;
    const controller = new AbortController();
    let seen = 0;
    let drawn = 0;
    let noted = false;
    let drawing = false;
    let painting = Promise.resolve();
    let ended = false;
    let latest: Uint8Array<ArrayBuffer> | undefined;
    let output: ImageBitmapRenderingContext | CanvasRenderingContext2D | null = null;
    let animation = 0;
    const bitmaps: ImageBitmap[] = [];
    function noteFrame() {
      const now = performance.now();
      if (!seen || now - seen > 2000) {
        setShowFrame(true);
        setStatus("live");
      }
      seen = now;
    }
    function present() {
      animation = 0;
      const bitmap = bitmaps.shift();
      if (!bitmap) return;
      const canvas = surface.current;
      if (canvas && active.current === session) {
        if (canvas.width !== bitmap.width) canvas.width = bitmap.width;
        if (canvas.height !== bitmap.height) canvas.height = bitmap.height;
        if (output?.canvas !== canvas) {
          output = canvas.getContext("bitmaprenderer") ?? canvas.getContext("2d", { alpha: false });
        }
        if (output && "transferFromImageBitmap" in output) output.transferFromImageBitmap(bitmap);
        else output?.drawImage(bitmap, 0, 0);
        // A held frame counted when it came: drawing it must not turn a paused preview live.
        if (!noted) noteFrame();
      }
      bitmap.close();
      if (bitmaps.length) animation = window.requestAnimationFrame(present);
    }
    function paint() {
      if (!drawing) painting = decode();
      return painting;
    }
    async function decode() {
      drawing = true;
      try {
        while (latest && !controller.signal.aborted) {
          // A hidden tab draws one frame a second, and the newest one as soon as it is shown.
          if (!ended && hidden.current && drawn && performance.now() - drawn < 1000) {
            noted = true;
            noteFrame();
            return;
          }
          const bytes = latest;
          latest = undefined;
          const bitmap = await createImageBitmap(new Blob([bytes], {
            type: bytes[0] === 0x89 ? "image/png" : "image/jpeg",
          })).catch(() => null);
          if (!bitmap) continue;
          if (controller.signal.aborted || active.current !== session) {
            bitmap.close();
            return;
          }
          if (bitmaps.length === 2) bitmaps.shift()?.close();
          bitmaps.push(bitmap);
          drawn = performance.now();
          if (!animation) animation = window.requestAnimationFrame(present);
        }
      } finally { drawing = false; }
    }
    const watch = window.setInterval(() => {
      if (seen && performance.now() - seen > 2000) {
        drag.current = null;
        pending.current = {};
        setStatus((current) => current === "live" ? "paused" : current);
      }
    }, 500);
    const onFrame = (frame: Uint8Array<ArrayBuffer>) => {
      latest = frame;
      noted = false;
      void paint();
    };
    drawLatest.current = () => void paint();
    const receive = async () => {
      if (session.hosted) {
        let retryDelay = 1000;
        let lastFrame = "0";
        while (!controller.signal.aborted) {
          let hadSocketFrames = false;
          try {
            const issued = await request(sessionPath(session, "/ticket"), { method: "POST", signal: controller.signal });
            const { ticket } = await issued.json() as { ticket: string };
            if (controller.signal.aborted) return;
            const url = new URL("/api/editor-preview" + sessionPath(session, "/socket"), window.location.href);
            url.protocol = url.protocol === "https:" ? "wss:" : "ws:";
            const socket = new WebSocket(url, ["studio-editor-preview", ticket]);
            hostedSocket.current = socket;
            const rotate = await readSocketFrames(socket, controller.signal, (frame) => {
              hadSocketFrames = true;
              onFrame(frame);
            });
            if (hostedSocket.current === socket) hostedSocket.current = null;
            if (rotate) {
              retryDelay = 1000;
              continue;
            }
          } catch (cause) {
            if (isAccessError(cause)) throw cause;
          }
          if (hadSocketFrames) retryDelay = 1000;
          const retryAt = performance.now() + retryDelay;
          while (!controller.signal.aborted && performance.now() < retryAt) {
            let delay = 90;
            try {
              const response = await request(sessionPath(session, "/frame", { after: lastFrame }), { signal: controller.signal });
              if (response.status !== 204) {
                onFrame(new Uint8Array(await response.arrayBuffer()));
                lastFrame = response.headers.get("X-Unsloth-Frame") ?? lastFrame;
              }
            } catch (cause) {
              if (controller.signal.aborted || isAccessError(cause)) throw cause;
              delay = 500;
            }
            await new Promise((resolve) => window.setTimeout(resolve, delay));
          }
          retryDelay = Math.min(15000, retryDelay * 2);
        }
        return;
      }
      const response = await request(sessionPath(session, "/frames"), { signal: controller.signal });
      if (!response.body) throw new Error("The viewport stream has no response body.");
      await readFrames(response.body, onFrame);
    };
    function stopFrames() {
      if (controller.signal.aborted) return;
      controller.abort();
      window.clearInterval(watch);
      window.cancelAnimationFrame(animation);
      latest = undefined;
      for (const bitmap of bitmaps.splice(0)) bitmap.close();
    }
    void receive().catch((cause: unknown) => {
      if (controller.signal.aborted || active.current !== session) return;
      if (session.hosted) {
        disconnect();
        setSession(undefined);
        setShowFrame(false);
      } else {
        setError(cause instanceof Error ? cause.message : "Viewport disconnected.");
      }
    }).finally(async () => {
      if (controller.signal.aborted) return;
      // Nothing newer will come: leave the last frame for when the tab is shown.
      if (hidden.current && drawn) {
        ended = true;
        await paint();
        if (controller.signal.aborted) return;
        while (bitmaps.length > 1) bitmaps.shift()?.close();
        present();
      }
      stopFrames();
      setStatus("ended");
    });
    return stopFrames;
  }, [disconnect, session]);

  const input = useCallback((delta: Gesture) => {
    const target = active.current;
    if (!target || status !== "live") return;
    for (const [key, amount] of Object.entries(delta)) {
      const axis = key as keyof Gesture;
      pending.current[axis] = Math.max(-.25, Math.min(.25, (pending.current[axis] ?? 0) + amount));
    }
    if (timer.current || sending.current) return;
    function flush(id: string) {
      timer.current = 0;
      const current = active.current;
      if (current?.id !== id || !Object.keys(pending.current).length) return;
      const body = JSON.stringify(pending.current);
      pending.current = {};
      const socket = hostedSocket.current;
      if (current.hosted && socket?.readyState === WebSocket.OPEN) {
        socket.send(body);
        return;
      }
      sending.current = true;
      void request(sessionPath(current, "/input"), {
        method: "POST", headers: { "Content-Type": "application/json" }, body,
      }).catch(() => undefined).finally(() => {
        sending.current = false;
        const next = active.current?.id;
        if (next && Object.keys(pending.current).length && !timer.current) {
          timer.current = window.setTimeout(() => flush(next), 30);
        }
      });
    }
    timer.current = window.setTimeout(() => flush(target.id), target.hosted ? 16 : 30);
  }, [status]);

  useEffect(() => {
    const canvas = surface.current;
    if (!canvas || status !== "live") return;
    function wheel(event: WheelEvent) {
      event.preventDefault();
      const scale = event.deltaMode === 1 ? 12 : event.deltaMode === 2 ? 200 : 1;
      input({ zoom: event.deltaY * scale / 600 });
    }
    canvas.addEventListener("wheel", wheel, { passive: false });
    return () => canvas.removeEventListener("wheel", wheel);
  }, [status, input]);

  async function start() {
    disconnect();
    setSession(undefined);
    setStatus("waiting");
    setShowFrame(false);
    setCopyStatus(undefined);
    setBusy(true);
    setError("");
    try {
      const response = await request("/sessions/" + editor, { method: "POST" });
      const next = (await response.json()) as LocalSession;
      if (!mounted.current) close(next.id);
      else {
        active.current = next;
        setSession(next);
      }
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Could not start preview.");
    } finally { setBusy(false); }
  }

  async function download() {
    setError("");
    try {
      const response = await request("/adapters/" + editor);
      await downloadBlobStreaming(await response.blob(), "unsloth-preview-" + editor + ".zip");
    } catch (cause) {
      if (isDownloadCancelled(cause)) return;
      setError(cause instanceof Error ? cause.message : "Could not download adapter.");
    }
  }

  const pairedSession = status === "ended" ? undefined : session;
  const localPairing = pairedSession && !pairedSession.hosted ? pairedSession : undefined;
  const editorName = editors[pairedSession?.hosted ? pairedSession.editor : editor];

  async function copyPairingCode() {
    if (!localPairing) return;
    const ok = await copyToClipboard(localPairing.pairing);
    if (active.current === localPairing) setCopyStatus(ok ? "copied" : "failed");
  }

  const pairingInput = localPairing && (
    <Input
      aria-label="Pairing code"
      readOnly
      value={localPairing.pairing}
      className="h-8 min-w-0 font-mono text-ui-12"
      onFocus={(event) => event.currentTarget.select()}
    />
  );
  const copyButton = (
    <Button
      type="button"
      size={showFrame ? "xs" : "sm"}
      variant={showFrame ? "ghost" : "outline"}
      onClick={() => void copyPairingCode()}
    >
      <HugeiconsIcon icon={copyStatus === "copied" ? Tick02Icon : Copy01Icon} />
      {copyStatus === "copied" ? "Copied" : "Copy code"}
    </Button>
  );

  return (
    <section
      ref={panel}
      aria-labelledby={titleId}
      className="@container flex h-full min-h-0 min-w-0 flex-col overflow-hidden bg-background text-foreground"
    >
      <header
        className={cn(
          "flex min-h-11 shrink-0 items-center gap-2 border-b border-border/70 px-3 py-1.5",
          !onClose && !session && "sr-only",
        )}
      >
        <HugeiconsIcon icon={ThreeDViewIcon} className="size-icon shrink-0 text-muted-foreground @max-[420px]:hidden" />
        <div className="flex min-w-0 flex-1 items-center gap-2">
          <h2 id={titleId} className={cn("truncate text-ui-13 font-medium", session && "sr-only")}>
            Editor preview
          </h2>
          {session && (
            <>
              <span className="min-w-0 truncate text-ui-13 font-medium" title={`${editorName} viewport`}>
                {editorName} viewport
              </span>
              <span role="status" className="flex shrink-0 items-center gap-1.5 text-ui-11 text-muted-foreground" title={statusLabels[status]}>
                <span
                  aria-hidden="true"
                  className={cn(
                    "size-1.5 rounded-full bg-current",
                    status === "live" && "bg-primary",
                    status === "paused" && "bg-amber-500",
                  )}
                />
                <span className={status === "paused" && showFrame ? "@max-[500px]:sr-only" : undefined}>
                  {statusLabels[status]}
                </span>
                {status === "paused" && showFrame && (
                  <span aria-hidden="true" className="@min-[501px]:hidden">Paused</span>
                )}
              </span>
            </>
          )}
        </div>
        {showFrame && (
          <div className="flex shrink-0 items-center gap-1">
            <div role="group" aria-label="Viewport sizing" className="inline-flex gap-0.5 rounded-md bg-muted p-0.5">
              {(["Fit", "Fill"] as const).map((mode) => {
                const selected = fill === (mode === "Fill");
                return (
                  <button
                    key={mode}
                    type="button"
                    aria-pressed={selected}
                    title={mode === "Fit" ? "Show the whole scene" : "Fill the viewport, cropping the edges"}
                    className={cn(
                      "rounded-sm px-2 py-1 text-ui-11 font-medium text-muted-foreground outline-none hover:text-foreground focus-visible:ring-2 focus-visible:ring-ring",
                      selected && "bg-background text-foreground shadow-xs",
                    )}
                    onClick={() => setFill(mode === "Fill")}
                  >
                    {mode}
                  </button>
                );
              })}
            </div>
            <Popover>
              <PopoverTrigger asChild>
                <Button type="button" variant="ghost" size="icon-sm" aria-label="Camera controls">
                  <HugeiconsIcon icon={HelpCircleIcon} />
                </Button>
              </PopoverTrigger>
              <PopoverContent align="end" sideOffset={6} container={fullscreen ? panel.current : undefined} className="w-fit gap-1.5 px-3 py-2.5 text-ui-12">
                <p className="font-medium">Camera controls</p>
                <ul className="space-y-1 text-muted-foreground">
                  <li>Drag or use the arrow keys to orbit</li>
                  <li>Hold Shift to pan</li>
                  <li>Scroll or use + and − to zoom</li>
                </ul>
              </PopoverContent>
            </Popover>
            {document.fullscreenEnabled && (
              <Button
                type="button"
                variant="ghost"
                size="icon-sm"
                aria-label={fullscreen ? "Exit fullscreen" : "Fullscreen"}
                title={fullscreen ? "Exit fullscreen" : "Fullscreen"}
                onClick={() => void toggleFullscreen()}
              >
                <HugeiconsIcon icon={fullscreen ? ContractArrowsIcon : ExpandArrowsIcon} />
              </Button>
            )}
          </div>
        )}
        {onClose ? (
          <Button
            type="button"
            variant="ghost"
            size="icon-sm"
            aria-label="Close editor preview"
            onClick={onClose}
          >
            <HugeiconsIcon icon={Cancel01Icon} />
          </Button>
        ) : null}
      </header>
      <div className="flex min-h-0 flex-1 flex-col">
        {!cloudflare ? (
          <div className="flex shrink-0 flex-wrap items-center justify-between gap-2 border-b border-border/70 px-3 py-2">
            <Select
              value={editor}
              disabled={busy || Boolean(pairedSession)}
              onValueChange={(value) => setEditor(value as Editor)}
            >
              <SelectTrigger aria-label="Editor" size="sm">
                <SelectValue />
              </SelectTrigger>
              <SelectContent align="start">
                {Object.entries(editors).map(([id, label]) => (
                  <SelectItem key={id} value={id}>
                    <EditorLogo editor={id} />
                    {label}
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
            <div className="flex flex-wrap items-center gap-2">
              {showFrame && localPairing ? copyButton : null}
              <Button
                type="button"
                size="sm"
                variant="outline"
                aria-label="Download adapter"
                onClick={() => void download()}
              >
                <HugeiconsIcon icon={Download01Icon} />
                <span>
                  Download<span className="@max-[475px]:hidden"> adapter</span>
                </span>
              </Button>
              {pairedSession ? (
                <Button
                  type="button"
                  size="sm"
                  variant="outline"
                  onClick={() => {
                    disconnect();
                    setSession(undefined);
                    setShowFrame(false);
                    setStatus("waiting");
                    setError("");
                  }}
                >
                  Disconnect
                </Button>
              ) : (
                <Button
                  type="button"
                  size="sm"
                  variant="dark"
                  disabled={busy}
                  onClick={() => void start()}
                >
                  {busy ? <Spinner /> : <PlayIcon />}
                  {busy ? "Starting…" : "Start preview"}
                </Button>
              )}
            </div>
          </div>
        ) : null}
        <div className={cn("relative flex min-h-0 flex-1 overflow-hidden", showFrame ? "bg-zinc-900" : "bg-muted/35")}>
          <canvas
            ref={surface}
            aria-label="Interactive editor viewport"
            tabIndex={status === "live" ? 0 : -1}
            aria-describedby={status === "live" ? controlsId : undefined}
            className={cn(
              "absolute inset-0 h-full w-full touch-none focus-visible:outline-2 focus-visible:-outline-offset-2 focus-visible:outline-ring",
              fill ? "object-cover" : "object-contain",
              status === "live" && "cursor-grab active:cursor-grabbing",
              !showFrame && "invisible",
            )}
            onPointerDown={(event) => {
              if (status !== "live" || event.button !== 0) return;
              event.currentTarget.focus();
              event.currentTarget.setPointerCapture(event.pointerId);
              drag.current = {
                id: event.pointerId,
                x: event.clientX,
                y: event.clientY,
              };
            }}
            onPointerMove={(event) => {
              const previous = drag.current;
              if (!previous || previous.id !== event.pointerId) return;
              const canvas = event.currentTarget;
              const bounds = canvas.getBoundingClientRect();
              const scale = (fill ? Math.max : Math.min)(
                bounds.width / canvas.width,
                bounds.height / canvas.height,
              );
              const x =
                (event.clientX - previous.x) / Math.max(1, canvas.width * scale);
              const y =
                (event.clientY - previous.y) / Math.max(1, canvas.height * scale);
              drag.current = {
                id: event.pointerId,
                x: event.clientX,
                y: event.clientY,
              };
              input(
                event.shiftKey
                  ? { pan_x: x, pan_y: y }
                  : { orbit_x: x, orbit_y: y },
              );
            }}
            onPointerUp={() => {
              drag.current = null;
            }}
            onPointerCancel={() => {
              drag.current = null;
            }}
            onLostPointerCapture={() => {
              drag.current = null;
            }}
            onKeyDown={(event) => {
              const delta: Record<string, Gesture> = {
                ArrowLeft: event.shiftKey
                  ? { pan_x: -0.04 }
                  : { orbit_x: -0.04 },
                ArrowRight: event.shiftKey
                  ? { pan_x: 0.04 }
                  : { orbit_x: 0.04 },
                ArrowUp: event.shiftKey
                  ? { pan_y: -0.04 }
                  : { orbit_y: -0.04 },
                ArrowDown: event.shiftKey
                  ? { pan_y: 0.04 }
                  : { orbit_y: 0.04 },
                "+": { zoom: -0.1 },
                "=": { zoom: -0.1 },
                "-": { zoom: 0.1 },
              };
              if (delta[event.key]) {
                event.preventDefault();
                input(delta[event.key]);
              } else if (event.key === "Escape") {
                drag.current = null;
                event.currentTarget.blur();
              }
            }}
          />
          <p id={controlsId} className="sr-only">
            Use arrow keys to orbit, Shift and arrow keys to pan, and plus or minus to zoom.
          </p>
          {!showFrame ? (
            <>
              <div
                aria-hidden="true"
                className="pointer-events-none absolute inset-0 bg-[radial-gradient(circle,var(--border)_1px,transparent_1px)] bg-size-[18px_18px] [mask-image:radial-gradient(ellipse_at_center,#000,transparent_80%)]"
              />
              <div className="relative flex min-w-0 flex-1 overflow-y-auto p-4">
                <div className="m-auto flex w-full max-w-sm flex-col items-center gap-2 text-center">
                  <div className="mb-2 flex size-14 items-center justify-center rounded-xl border border-border/70 bg-card text-primary shadow-xs">
                    <HugeiconsIcon
                      icon={pairedSession ? ConnectIcon : ThreeDViewIcon}
                      className="size-6"
                      strokeWidth={1.5}
                    />
                  </div>
                  {(!cloudflare || session) && (
                    <h3 className="font-heading text-ui-17 font-medium">
                      {cloudflare
                        ? `Connecting to ${editorName}`
                        : pairedSession
                          ? `Connect ${editorName}`
                          : "Open a live viewport"}
                    </h3>
                  )}
                  <p className="max-w-64 text-ui-13 leading-relaxed text-muted-foreground">
                    {cloudflare
                      ? busy
                        ? "Looking for this chat’s editor viewport."
                        : session
                          ? "Waiting for a viewport frame from the editor."
                          : "Use an editor in this chat to open its live viewport."
                      : pairedSession
                        ? `Paste the pairing code into the Unsloth adapter in ${editorName}.`
                        : `Install the adapter in ${editorName}, then start the preview to get a pairing code.`}
                  </p>
                  {localPairing ? (
                    <div className="mt-2 flex w-full flex-wrap justify-center gap-2">
                      <div className="min-w-24 flex-1">{pairingInput}</div>
                      {copyButton}
                    </div>
                  ) : null}
                </div>
              </div>
            </>
          ) : null}
        </div>
        {error ? (
          <Alert
            variant="destructive"
            className="m-3 shrink-0 border-destructive/20 px-3 py-2 text-ui-12 break-words"
          >
            <HugeiconsIcon icon={AlertCircleIcon} />
            <p>{error}</p>
          </Alert>
        ) : null}
        {localPairing && copyStatus === "failed" ? (
          <div className="shrink-0 space-y-2 px-3 py-2 text-ui-12 text-muted-foreground">
            <p role="alert">Select and copy the pairing code manually.</p>
            {showFrame ? pairingInput : null}
          </div>
        ) : null}
      </div>
    </section>
  );
}
