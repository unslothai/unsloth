import { isTauri } from "@/lib/api-base";
import { toast } from "@/lib/toast";
import { useEffect, useRef, useState } from "react";
import { registerNativeAttachmentPath, registerNativeModelPath } from "./api";
import {
  SUPPORTED_DROP_HINT,
  classifyDropPaths,
  nativeFileName,
} from "./drop-paths";
import { nativeDropTargetAt } from "./native-drop-targets";
import { useNativeIntentStore } from "./store";
import type { NativeIntent } from "./types";

export type NativeModelDropState =
  | { status: "idle" }
  | { status: "valid"; action: "load" | "replace" | "chip" }
  | { status: "attach" }
  // An absent reason means the files themselves are the problem.
  | { status: "invalid"; reason?: string };

interface NativeModelDropOptions {
  enabled?: boolean;
  attachmentScope?: string;
  attachmentTargetKey?: string;
  onAttachmentDrop?: (targetKey?: string) => void;
  attachmentTargetAt?: (point: { x: number; y: number }) => string | undefined;
  /** Refuses droppable payloads with this sentence instead of swallowing them. */
  dropsUnsupportedReason?: string;
  nativePathLeasesSupported: boolean;
  hasActiveModel: boolean;
  isModelLoading: boolean;
  onAutoLoad?: (intent: NativeIntent) => Promise<void> | void;
  onAttachImages?: (intents: NativeIntent[], targetKey?: string) => Promise<void> | void;
  onAttachDocuments?: (intents: NativeIntent[], targetKey?: string) => Promise<void> | void;
  onAttachAudio?: (intents: NativeIntent[], targetKey?: string) => Promise<void> | void;
  onAttachVideo?: (intents: NativeIntent[], targetKey?: string) => Promise<void> | void;
}

function canAttachDocs(options: NativeModelDropOptions): boolean {
  return Boolean(options.onAttachDocuments);
}

function canAttachImages(options: NativeModelDropOptions): boolean {
  return Boolean(options.onAttachImages);
}

function canAttachAudio(options: NativeModelDropOptions): boolean {
  return Boolean(options.onAttachAudio);
}

function canAttachVideo(options: NativeModelDropOptions): boolean {
  return Boolean(options.onAttachVideo);
}

function canAutoLoadModel(options: NativeModelDropOptions): boolean {
  return (
    options.nativePathLeasesSupported &&
    !options.isModelLoading &&
    Boolean(options.onAutoLoad)
  );
}

function isActionableKind(
  dropped: ReturnType<typeof classifyDropPaths>,
): boolean {
  return dropped.kind !== "none" && dropped.kind !== "unsupported";
}

function dropStateForPaths(
  paths: string[],
  options: NativeModelDropOptions,
): NativeModelDropState {
  const dropped = classifyDropPaths(paths);
  if (dropped.kind === "none") return { status: "idle" };
  if (options.dropsUnsupportedReason && isActionableKind(dropped)) {
    return { status: "invalid", reason: options.dropsUnsupportedReason };
  }
  if (dropped.kind === "docs") {
    return canAttachDocs(options)
      ? { status: "attach" }
      : { status: "invalid" };
  }
  if (dropped.kind === "images") {
    return canAttachImages(options)
      ? { status: "attach" }
      : { status: "invalid" };
  }
  if (dropped.kind === "audio") {
    return canAttachAudio(options)
      ? { status: "attach" }
      : { status: "invalid" };
  }
  if (dropped.kind === "video") {
    return canAttachVideo(options)
      ? { status: "attach" }
      : { status: "invalid" };
  }
  if (dropped.kind === "attach") {
    const docsSupported = dropped.docs.length === 0 || canAttachDocs(options);
    const imagesSupported =
      dropped.images.length === 0 || canAttachImages(options);
    const audioSupported =
      dropped.audio.length === 0 || canAttachAudio(options);
    const videoSupported =
      dropped.video.length === 0 || canAttachVideo(options);
    return docsSupported && imagesSupported && audioSupported && videoSupported
      ? { status: "attach" }
      : { status: "invalid" };
  }
  if (dropped.kind === "unsupported") return { status: "invalid" };
  if (!canAutoLoadModel(options)) {
    return { status: "valid", action: "chip" };
  }
  return {
    status: "valid",
    action: options.hasActiveModel ? "replace" : "load",
  };
}

interface RegisteredDrop {
  docs: NativeIntent[];
  images: NativeIntent[];
  audio: NativeIntent[];
  video: NativeIntent[];
  failures: string[];
}

// Per path, so one bad file keeps its siblings.
async function registerEach(paths: string[]) {
  const settled = await Promise.allSettled(
    paths.map(registerNativeAttachmentPath),
  );
  const intents: NativeIntent[] = [];
  const failures: string[] = [];
  settled.forEach((result, index) => {
    if (result.status === "fulfilled") {
      intents.push(result.value);
    } else {
      const reason =
        result.reason instanceof Error
          ? result.reason.message
          : String(result.reason);
      failures.push(`${nativeFileName(paths[index])}: ${reason}`);
    }
  });
  return { intents, failures };
}

async function registerDroppedAttachments(
  dropped: Extract<
    ReturnType<typeof classifyDropPaths>,
    { kind: "docs" | "images" | "audio" | "video" | "attach" }
  >,
): Promise<RegisteredDrop> {
  const docPaths =
    dropped.kind === "docs"
      ? dropped.paths
      : dropped.kind === "attach"
        ? dropped.docs
        : [];
  const imagePaths =
    dropped.kind === "images"
      ? dropped.paths
      : dropped.kind === "attach"
        ? dropped.images
        : [];
  const audioPaths =
    dropped.kind === "audio"
      ? dropped.paths
      : dropped.kind === "attach"
        ? dropped.audio
        : [];
  const videoPaths =
    dropped.kind === "video"
      ? dropped.paths
      : dropped.kind === "attach"
        ? dropped.video
        : [];
  const [docs, images, audio, video] = await Promise.all([
    registerEach(docPaths),
    registerEach(imagePaths),
    registerEach(audioPaths),
    registerEach(videoPaths),
  ]);
  const skipped = dropped.kind === "attach" ? dropped.skipped : [];
  return {
    docs: docs.intents,
    images: images.intents,
    audio: audio.intents,
    video: video.intents,
    failures: [
      ...skipped.map((name) => `${name}: Unsupported file type`),
      ...docs.failures,
      ...images.failures,
      ...audio.failures,
      ...video.failures,
    ],
  };
}

// None of these fire mid native drag, so they safely clear a stuck overlay.
const WINDOW_RESET_EVENTS = ["blur", "focus", "pointerdown"] as const;

function sameDropState(
  a: NativeModelDropState,
  b: NativeModelDropState,
): boolean {
  if (a.status !== b.status) return false;
  if (a.status === "valid" && b.status === "valid")
    return a.action === b.action;
  if (a.status === "invalid" && b.status === "invalid")
    return a.reason === b.reason;
  return true;
}

export function useNativeModelDrop(
  options: NativeModelDropOptions,
): NativeModelDropState {
  const { enabled = true } = options;
  const addIntent = useNativeIntentStore((state) => state.addIntent);
  const [dropState, setDropState] = useState<NativeModelDropState>({
    status: "idle",
  });
  const optionsRef = useRef(options);
  optionsRef.current = options;

  useEffect(() => {
    if (!isTauri || !enabled) {
      setDropState({ status: "idle" });
      return;
    }
    let disposed = false;
    let unlisten: (() => void) | undefined;
    // "over" carries no paths, so keep those from "enter".
    let draggedPaths: string[] = [];
    // Returning `prev` makes React bail out on each cursor move.
    const publish = (next: NativeModelDropState) =>
      setDropState((prev) => (sameDropState(prev, next) ? prev : next));
    // A missed "leave" left the overlay stuck (#19346).
    const clearOverlay = () => publish({ status: "idle" });
    for (const type of WINDOW_RESET_EVENTS) {
      globalThis.window?.addEventListener(type, clearOverlay);
    }
    globalThis.document?.addEventListener("visibilitychange", clearOverlay);

    void import("@tauri-apps/api/webview")
      .then(({ getCurrentWebview }) =>
        getCurrentWebview().onDragDropEvent(async (event) => {
          const currentOptions = optionsRef.current;
          if (event.payload.type === "leave") {
            draggedPaths = [];
            publish({ status: "idle" });
            return;
          }
          if (event.payload.type === "enter") {
            draggedPaths = event.payload.paths;
          }
          if (nativeDropTargetAt(event.payload.position)) {
            publish({ status: "idle" });
            return;
          }
          if (event.payload.type !== "drop") {
            publish(dropStateForPaths(draggedPaths, currentOptions));
            return;
          }
          draggedPaths = [];
          publish({ status: "idle" });
          const dropped = classifyDropPaths(event.payload.paths);
          if (dropped.kind === "none") return;
          const dropKey = currentOptions.attachmentTargetAt?.(event.payload.position);
          if (dropKey && dropped.kind === "model") {
            toast.error("Drop a model on the main chat");
            return;
          }
          if (dropped.kind === "unsupported") {
            toast.error(SUPPORTED_DROP_HINT);
            return;
          }
          // Must precede the model branch: this view must not replace the model with a GGUF.
          if (
            currentOptions.dropsUnsupportedReason &&
            isActionableKind(dropped)
          ) {
            toast.error(currentOptions.dropsUnsupportedReason);
            return;
          }
          if (
            dropped.kind === "docs" ||
            dropped.kind === "images" ||
            dropped.kind === "audio" ||
            dropped.kind === "video" ||
            dropped.kind === "attach"
          ) {
            const needsImages =
              dropped.kind === "images" ||
              (dropped.kind === "attach" && dropped.images.length > 0);
            const documentPaths =
              dropped.kind === "docs"
                ? dropped.paths
                : dropped.kind === "attach"
                  ? dropped.docs
                  : [];
            const needsDocuments = documentPaths.length > 0;
            const needsComposerAttachments = needsImages || needsDocuments;
            const needsAudio =
              dropped.kind === "audio" ||
              (dropped.kind === "attach" && dropped.audio.length > 0);
            const needsVideo =
              dropped.kind === "video" ||
              (dropped.kind === "attach" && dropped.video.length > 0);
            if (needsImages && !canAttachImages(currentOptions)) {
              toast.error("Attaching images is unavailable right now", {
                description: "Retry once this chat is ready for attachments.",
              });
              return;
            }
            if (needsDocuments && !canAttachDocs(currentOptions)) {
              toast.error("Attaching files is unavailable right now", {
                description: "Retry once this chat is ready for attachments.",
              });
              return;
            }
            if (needsAudio && !canAttachAudio(currentOptions)) {
              toast.error("Attaching audio is unavailable right now", {
                description: "Retry once this chat is ready for attachments.",
              });
              return;
            }
            if (needsVideo && !canAttachVideo(currentOptions)) {
              toast.error("Attaching video is unavailable right now", {
                description: "Retry once this chat is ready for attachments.",
              });
              return;
            }
            // Hold the send gate across registration, or Enter sends without the attachment.
            const store = useNativeIntentStore.getState();
            // Call before the finally releases the gates, so a parked send is cancelled.
            const failRegistration = (key?: string) => {
              if (!key) {
                return;
              }
              if (needsComposerAttachments) {
                store.failImageDropRegistration(key);
              }
              if (needsAudio) {
                store.failAudioDropRegistration(key);
              }
              if (needsVideo) {
                store.failVideoDropRegistration(key);
              }
            };
            currentOptions.onAttachmentDrop?.(dropKey);
            if (needsComposerAttachments) store.beginImageDropRegistration();
            if (needsAudio) store.beginAudioDropRegistration();
            if (needsVideo) store.beginVideoDropRegistration();
            try {
              const registered = await registerDroppedAttachments(dropped);
              const latestOptions = optionsRef.current;
              // Callbacks enqueue by target key, so a drop outliving this listener still lands.
              const attachOptions =
                !disposed &&
                latestOptions.attachmentScope === currentOptions.attachmentScope
                  ? latestOptions
                  : currentOptions;
              const composerAttachments = [
                ...registered.docs,
                ...registered.images,
              ];
              if (registered.docs.length > 0) {
                await attachOptions.onAttachDocuments?.(composerAttachments, dropKey);
              } else if (registered.images.length > 0) {
                await attachOptions.onAttachImages?.(registered.images, dropKey);
              }
              if (registered.audio.length > 0) {
                await attachOptions.onAttachAudio?.(registered.audio, dropKey);
              }
              if (registered.video.length > 0) {
                await attachOptions.onAttachVideo?.(registered.video, dropKey);
              }
              if (registered.failures.length > 0) {
                failRegistration(dropKey ?? attachOptions.attachmentTargetKey);
                toast.error("Could not attach these files", {
                  description: registered.failures.join("\n"),
                  classNames: { description: "max-h-[40vh] overflow-y-auto" },
                });
              }
            } catch (error) {
              failRegistration(dropKey ?? currentOptions.attachmentTargetKey);
              toast.error("Could not attach dropped files", {
                description:
                  error instanceof Error ? error.message : String(error),
              });
            } finally {
              if (needsComposerAttachments) store.endImageDropRegistration();
              if (needsAudio) store.endAudioDropRegistration();
              if (needsVideo) store.endVideoDropRegistration();
            }
            return;
          }
          try {
            const intent = await registerNativeModelPath(dropped.path);
            if (disposed) return;
            if (!canAutoLoadModel(currentOptions)) {
              addIntent(intent);
              return;
            }
            try {
              await currentOptions.onAutoLoad?.(intent);
            } catch (error) {
              addIntent(intent);
              toast.error("Could not load dropped model", {
                description:
                  error instanceof Error ? error.message : String(error),
              });
            }
          } catch (error) {
            toast.error("Could not use dropped model", {
              description:
                error instanceof Error ? error.message : String(error),
            });
          }
        }),
      )
      .then((cleanup) => {
        if (disposed) {
          cleanup();
        } else {
          unlisten = cleanup;
        }
      })
      .catch(() => undefined);

    return () => {
      disposed = true;
      unlisten?.();
      for (const type of WINDOW_RESET_EVENTS) {
        globalThis.window?.removeEventListener(type, clearOverlay);
      }
      globalThis.document?.removeEventListener(
        "visibilitychange",
        clearOverlay,
      );
    };
  }, [addIntent, enabled]);

  return dropState;
}
