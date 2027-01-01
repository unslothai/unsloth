// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { shouldUseCustomWindowTitlebar } from "@/components/tauri/window-titlebar";
import {
  ChatBackground,
  WindowMaterialMount,
} from "@/features/chat-background";
import { ImageViewer } from "@/components/image-viewer";
import { useAppShellReadySignal } from "@/components/app-readiness";
import {
  LazyImportBoundary,
  LazyImportFailure,
} from "@/components/lazy-import-boundary";
import { AppSidebar } from "@/components/app-sidebar";
import { CommandPalette } from "@/components/command-palette";
import { HolidaySnow } from "@/features/holiday";
import { useJoinClips } from "@/features/video/join-clips";
import { NowPlayingMount } from "@/features/library/now-playing-mount";
import { useEditDownload } from "@/features/images/edit-bar/edit-download";
import { hasUnfinishedEdits } from "@/features/images/edit-bar/edit-unfinished";
import { Navbar } from "@/components/navbar";
import { SidebarEdgeTrigger } from "@/components/sidebar-edge-trigger";
import { SidebarInset, SidebarProvider } from "@/components/ui/sidebar";
import { fetchDeviceType, usePlatformStore } from "@/config/env";
import { openFullInstall } from "@/lib/full-install-prompt";
import { noteHardwarePageOpened, routeLoadsTorch, routeNeedsHardware } from "@/config/hardware-verdict";
import { ApiMonitorOverlay } from "@/features/api-monitor/api-monitor-overlay";
import { DownloadApprovalDialog } from "@/features/browser/download-approval";
import {
  AUTH_SESSION_CLEARED_EVENT,
  AUTH_SESSION_STORED_EVENT,
  hasAuthToken,
  hasSettledAuthSession,
  useIsAccountOwner,
} from "@/features/auth";
import { type ChatSearch, queryParam } from "@/features/chat/chat-search";
import type { ChatSurface } from "@/features/claw";
// eslint-disable-next-line no-restricted-imports -- the index would load the whole Claw window at startup.
import {
  ClawBackground,
  type ClawSearch,
  validateClawSearch,
} from "@/features/claw/startup";
import { loadChatPage, loadedChatPage } from "@/features/chat/load-chat-page";
import {
  openFolderAsProject,
  useOpeningFolder,
} from "@/features/chat/utils/open-folder-as-project";
import { startLlamaCppAutoReload } from "@/features/chat/llama-cpp-auto-reload";
import { StopRunningChatsDialog } from "@/features/chat/components/stop-running-chats-dialog";
import { useChatRuntimeStore } from "@/features/chat/stores/chat-runtime-store";
import {
  applyTemporaryChatDefaultAtLaunch,
  newChatsStartTemporary,
} from "@/features/chat/utils/temporary-chat-default";
import { newChatAsDefaultAssistant } from "@/lib/default-assistant";
import { useDesktopFolderPick } from "@/features/chat/hooks/use-desktop-folder-pick";
import { useGpuMemoryNotice } from "@/features/chat/hooks/use-gpu-memory-notice";
import { useSidebarSectionsSync } from "@/features/chat/hooks/use-sidebar-sections-sync";
import { usePinnedChatsSync } from "@/features/chat/hooks/use-pinned-chats-sync";
import { useExportRuntimeLifecycle } from "@/features/export";
import { FIND_SCOPE_ATTRIBUTE, FindInPage } from "@/features/find-in-page";
import { OnboardingMount } from "@/features/onboarding";
import { HfTokenWarningDialog } from "@/features/hf-auth";
import { InterfaceZoom, zoomInterfaceFromMenu } from "@/features/interface-zoom";
import {
  bootstrapPersistedCredentials,
  takeStartupCredentialBootstrap,
} from "@/features/credentials/bootstrap";
import { ManagedEngineOfferDialog } from "@/features/model-picker/components/managed-engine-offer-dialog";
import { SharedRunConfigLinkHandler } from "@/features/model-picker/sharing/link-handler";
import { backfillModelOverrides } from "@/features/model-picker/api/migrate-model-overrides";
import { startPinsSync } from "@/lib/pins-mirror";
import { usePersonalizationSync } from "@/features/profile";
import { useDeviceSettingsSync } from "@/features/settings/hooks/use-device-settings-sync";
import { ScheduledTaskRunNotifier } from "@/features/scheduled-tasks/run-notifier";
import { RemoteCodeConsentDialog } from "@/features/security";
import {
  SETTINGS_TABS,
  useSettingsDialogStore,
} from "@/features/settings/stores/settings-dialog-store";
import { SettingsDialogMount } from "@/features/settings/settings-dialog-mount";
import { UsageDialogMount } from "@/features/usage/usage-dialog-mount";
import { useUsageDialogStore } from "@/features/usage/usage-dialog-store";
import { settingsTabVisible } from "@/features/settings/settings-tab-visibility";
import {
  triggerShortcut,
  useShortcut,
  useShortcutAvailable,
} from "@/features/settings/hooks/use-shortcut";
import { useHubSourceNotice } from "@/features/settings/hooks/use-hub-source-notice";
import { useVoiceSettingsStore } from "@/features/settings/stores/voice-settings-store";
import { reconcileSttDevicePreference } from "@/features/settings/api/stt-device";
import { useLowDiskNotice } from "@/features/settings/hooks/use-low-disk-notice";
import { useTrainingTaskbarProgress } from "@/features/training/hooks/use-training-taskbar-progress";
import { useTrainingUnloadGuard } from "@/features/training/hooks/use-training-unload-guard";
import { TransformersUpgradeDialog } from "@/features/transformers-upgrade";
import { LlmCompressorConsentDialog } from "@/features/export/components/llm-compressor-consent-dialog";
import { useIsMobileShell } from "@/hooks/use-mobile";
import { useSidebarPin } from "@/hooks/use-sidebar-pin";
import { useTypeToActivate } from "@/hooks/use-type-to-activate";
import { type TranslationKey, useT } from "@/i18n";
import { createNavigationNonce } from "@/lib/navigation-nonce";
import {
  Outlet,
  createRootRoute,
  redirect,
  useMatches,
  useNavigate,
  useRouter,
  useRouterState,
} from "@tanstack/react-router";
import { AnimatePresence, motion } from "motion/react";
import {
  type ComponentType,
  lazy,
  memo,
  type ReactNode,
  Suspense,
  useCallback,
  useEffect,
  useLayoutEffect,
  useMemo,
  useRef,

  useState,
} from "react";
import { FIND_SCOPE_SURFACE, useSurfaceRef } from "@/lib/surface-registry";
import { loadAudioPage, loadImagesPage, loadVideoPage } from "../media-page-loaders";
import { AppProvider } from "../provider";
import { useDesktopShellReady, useUpdatePopupOpen } from "../desktop-shell-ready";
import { BlockedOriginPrompt } from "@/features/settings/components/blocked-origin-prompt";
import { type HelpAction, helpActionAvailable, runHelpAction } from "@/components/help-actions";
import type { SettingsMenuAction } from "../app-menu-chords";
import { hasAppMenus, useAppMenuActions } from "../use-app-menu-actions";

declare module "@tanstack/react-router" {
  interface StaticDataRouteOption {
    titleKey?: TranslationKey;
    isAuthFlow?: boolean;
  }
}

function RouteFallback() {
  const t = useT();

  return (
    <div className="flex h-full min-h-0 flex-1 items-center justify-center text-muted-foreground text-sm">
      {t("common.loading")}
    </div>
  );
}

function InitialReadyPage({
  children,
}: {
  children: (signalReady: () => void) => ReactNode;
}) {
  return children(useAppShellReadySignal());
}

function ReloadSnapshotReady() {
  const signalReady = useAppShellReadySignal();
  useLayoutEffect(() => {
    signalReady();
  }, [signalReady]);
  return null;
}

applyTemporaryChatDefaultAtLaunch(window.location.search);

// reload-snapshot.js must never serialize Temporary Chat.
function ReloadSnapshotPrivacy() {
  const incognito = useChatRuntimeStore((state) => state.incognito);

  useLayoutEffect(() => {
    document.documentElement.toggleAttribute(
      "data-reload-snapshot-private",
      incognito,
    );
    return () => {
      document.documentElement.removeAttribute(
        "data-reload-snapshot-private",
      );
    };
  }, [incognito]);

  return null;
}

function RouteBoundary({
  children,
  readyWhenCommitted = true,
}: {
  children: ReactNode;
  readyWhenCommitted?: boolean;
}) {
  return (
    <Suspense fallback={<RouteFallback />}>
      {readyWhenCommitted && <ReloadSnapshotReady />}
      {children}
    </Suspense>
  );
}

type ChatPageProps = {
  search: ChatSearch;
  active: boolean;
  surface: ChatSurface;
  clawSearch: ClawSearch;
};
type ChatPageAttemptProps = ChatPageProps & { onRetry: () => void };

function ChatPageLoadFailure({
  active,
  onRetry,
}: {
  active: boolean;
  onRetry: () => void;
}) {
  const t = useT();
  const signalReady = useAppShellReadySignal();
  useLayoutEffect(() => {
    signalReady();
  }, [signalReady]);
  const wasActive = useRef(active);
  useEffect(() => {
    if (active && !wasActive.current) {
      onRetry();
    }
    wasActive.current = active;
  }, [active, onRetry]);
  return (
    <LazyImportFailure
      message={t("settings.dialog.panelFailed")}
      reloadLabel={t("settings.dialog.panelReload")}
      testId="chat-page-load-failure"
      className="flex h-full min-h-0 flex-1 flex-col items-center justify-center p-6 text-center text-muted-foreground"
    />
  );
}

// lazy() caches failed imports, so recreate it after failure.
function chatPageAttempt(): ComponentType<ChatPageAttemptProps> {
  return (
    loadedChatPage() ??
    lazy<ComponentType<ChatPageAttemptProps>>(() =>
      loadChatPage().then(
        (m) => ({ default: m.ChatPage }),
        () => ({ default: ChatPageLoadFailure }),
      ),
    )
  );
}

function ChatPage(props: ChatPageProps) {
  const [Page, setPage] = useState(chatPageAttempt);
  const retry = useCallback(() => setPage(() => chatPageAttempt()), []);
  return (
    <Suspense fallback={<RouteFallback />}>
      <Page {...props} onRetry={retry} />
    </Suspense>
  );
}

// Constant elements skip layout re-renders and add no fiber level, which would shift reload-snapshot useId paths.
const appSidebar = <AppSidebar />;
const navbar = <Navbar />;
const commandPalette = <CommandPalette />;
const hfTokenWarningDialog = <HfTokenWarningDialog />;
const remoteCodeConsentDialog = <RemoteCodeConsentDialog />;
const downloadApprovalDialog = <DownloadApprovalDialog />;
const transformersUpgradeDialog = <TransformersUpgradeDialog />;
const managedEngineOfferDialog = <ManagedEngineOfferDialog />;
const llmCompressorConsentDialog = <LlmCompressorConsentDialog />;
const stopRunningChatsDialog = <StopRunningChatsDialog />;
const imageViewer = <ImageViewer />;
const ChatPageSlot = memo(ChatPage);
// Above the per-thread composers, so a staged download and its auto-load survive a switch.
const CreateImageDownloads = lazy(() =>
  import("@/features/chat/create-image-download-dialog").then((m) => ({
    default: m.CreateImageDownloads,
  })),
);

const EditDownloadHost = lazy(() => import("@/features/images/edit-bar/edit-download-host"));

function EditDownloadMount() {
  const offer = useEditDownload((state) => state.now?.offer);
  return offer ? (
    <LazyImportBoundary fallback={null}>
      <Suspense fallback={null}>
        <EditDownloadHost offer={offer} />
      </Suspense>
    </LazyImportBoundary>
  ) : null;
}

const JoinClipsDialog = lazy(() => import("@/features/video/join-clips-dialog"));

function JoinClipsMount() {
  const asked = useJoinClips((state) => state.asked);
  return asked ? (
    <LazyImportBoundary fallback={null}>
      <Suspense fallback={null}>
        <JoinClipsDialog key={asked.clipIds.join()} asked={asked} />
      </Suspense>
    </LazyImportBoundary>
  ) : null;
}

const ImagesPage = lazy(() =>
  loadImagesPage().then((m) => ({ default: m.ImagesPage })),
);

const VideoPage = lazy(() =>
  loadVideoPage().then((m) => ({ default: m.VideoPage })),
);

const AudioPage = lazy(() =>
  loadAudioPage().then((m) => ({ default: m.AudioPage })),
);

// A read refused mid password change won't retry until reload, so wait for the session to settle.
function PersonalizationSyncMount() {
  useRouterState({ select: (s) => s.location.pathname });
  const settled = hasSettledAuthSession();
  usePersonalizationSync(settled);
  useDeviceSettingsSync(settled);
  return null;
}

// Wait for the Desktop port and sign-in before mirroring STT device preference (#15280).
function SttDeviceSyncMount() {
  useRouterState({ select: (s) => s.location.pathname });
  const settled = hasSettledAuthSession();
  useEffect(() => {
    if (!settled) return;
    void reconcileSttDevicePreference(
      useVoiceSettingsStore.getState().sttDevice,
      (sttDevice) => useVoiceSettingsStore.setState({ sttDevice }),
    );
  }, [settled]);
  return null;
}

function LowDiskNoticeMount() {
  useLowDiskNotice();
  return null;
}

function GpuMemoryNoticeMount() {
  useGpuMemoryNotice();
  return null;
}

function HubSourceNoticeMount() {
  useHubSourceNotice();
  return null;
}

function ChatSettingsHydrationMount() {
  usePinnedChatsSync();
  useSidebarSectionsSync();
  const hydratePersistedSettings = useChatRuntimeStore(
    (state) => state.hydratePersistedSettings,
  );
  useEffect(() => {
    void hydratePersistedSettings();
  }, [hydratePersistedSettings]);
  return null;
}


function CredentialBootstrapGate({
  active,
  children,
}: {
  active: boolean;
  children: ReactNode;
}) {
  const [ready, setReady] = useState(false);
  const runRevision = useRef(0);

  useEffect(() => {
    if (!active) {
      runRevision.current += 1;
      setReady(false);
      return;
    }
    let mounted = true;
    const reconcile = () => {
      const revision = ++runRevision.current;
      if (!hasAuthToken()) {
        setReady(false);
        return;
      }
      setReady(false);
      void (
        takeStartupCredentialBootstrap() ?? bootstrapPersistedCredentials()
      ).finally(() => {
        if (
          mounted &&
          revision === runRevision.current &&
          hasAuthToken()
        ) {
          setReady(true);
        }
      });
    };

    window.addEventListener(AUTH_SESSION_CLEARED_EVENT, reconcile);
    window.addEventListener(AUTH_SESSION_STORED_EVENT, reconcile);
    reconcile();
    return () => {
      mounted = false;
      runRevision.current += 1;
      window.removeEventListener(AUTH_SESSION_CLEARED_EVENT, reconcile);
      window.removeEventListener(AUTH_SESSION_STORED_EVENT, reconcile);
    };
  }, [active]);
  useEffect(() => {
    if (active && ready) return startLlamaCppAutoReload();
  }, [active, ready]);

  return (
    <>
      <SettingsDialogMount active={active && ready} />
      <UsageDialogMount active={active && ready} />
      {active && !ready ? <RouteFallback /> : children}
    </>
  );
}

const CHAT_ONLY_ALLOWED = new Set([
  "/",
  "/chat",
  "/agent",
  "/projects",
  "/library",
  "/tasks",
  "/translate",
  "/hub",
  "/login",
  "/signup",
  "/change-password",
  "/export",
  "/api-monitor",
  "/monitor",
  "/usage",
]);

// Redirecting these pages on an unmeasured guess strands healthy hosts on /chat.
const SELF_GATED_WHILE_UNKNOWN = ["/studio", "/video"];

function waitsOutUnknownVerdict(pathname: string): boolean {
  return SELF_GATED_WHILE_UNKNOWN.some(
    (base) => pathname === base || pathname.startsWith(`${base}/`),
  );
}

function isChatOnlyAllowed(pathname: string, trainAvailable: boolean): boolean {
  if (CHAT_ONLY_ALLOWED.has(pathname)) return true;
  if (trainAvailable && (pathname === "/studio" || pathname.startsWith("/studio/")))
    return true;
  if (pathname === "/data-recipes" || pathname.startsWith("/data-recipes/"))
    return true;
  if (pathname === "/characters" || pathname.startsWith("/characters/")) return true;
  if (pathname === "/assistants") return true;
  if (pathname === "/images" || pathname.startsWith("/images/")) return true;
  if (pathname === "/audio" || pathname.startsWith("/audio/")) return true;
  if (pathname === "/video" || pathname.startsWith("/video/")) return true;
  return false;
}

export const Route = createRootRoute({
  beforeLoad: async ({ location, preload }) => {
    if (!preload && routeNeedsHardware(location.pathname)) noteHardwarePageOpened();
    const verdictRead = fetchDeviceType({
      // Hover preloads must leave an idle session cold.
      detectHardware: !preload && routeNeedsHardware(location.pathname),
      confirmTorch: true,
      loadTorch: routeLoadsTorch(location.pathname),
    });
    // Cold checks take seconds, so these pages open at once and wait for the check themselves.
    const opensCold =
      !preload &&
      routeNeedsHardware(location.pathname) &&
      usePlatformStore.getState().detectionDeferred;
    if (opensCold) void verdictRead.catch(() => undefined);
    else await verdictRead;
    const { isChatOnly, isTrainUnavailable, capabilitiesUnknown, detectionDeferred } =
      usePlatformStore.getState();
    const unmeasured = capabilitiesUnknown();
    if (
      isChatOnly() &&
      !isChatOnlyAllowed(location.pathname, !isTrainUnavailable()) &&
      // A deferred chat_only verdict is provisional.
      !(unmeasured && (detectionDeferred || waitsOutUnknownVerdict(location.pathname)))
    ) {
      if (!preload && usePlatformStore.getState().chatOnlyReason === "no_torch") openFullInstall(location.pathname);
      throw redirect({ to: "/chat" });
    }
  },
  component: RootLayout,
});

const HIDDEN_NAVBAR_ROUTES = ["/login", "/change-password"];

const DEFAULT_DOCUMENT_TITLE = "Unsloth";

function RootLayout() {
  const t = useT();
  const findScopeRef = useSurfaceRef<HTMLDivElement>(FIND_SCOPE_SURFACE);
  const pathname = useRouterState({ select: (s) => s.location.pathname });
  const hideNavbar = HIDDEN_NAVBAR_ROUTES.includes(pathname);
  const routeOwnsReloadReadiness =
    pathname === "/hub" ||
    pathname === "/projects" ||
    pathname === "/export" ||
    pathname === "/studio" ||
    pathname === "/api-monitor" ||
    pathname === "/login" ||
    pathname === "/change-password" ||
    pathname === "/data-recipes" ||
    pathname.startsWith("/data-recipes/");
  const isAuthFlowRoute = useMatches({
    select: (matches) => matches.some((match) => match.staticData.isAuthFlow),
  });
  const trainBlocked = usePlatformStore(
    (s) => s.isTrainUnavailable() && !s.capabilitiesUnknown(),
  );
  const isClawRoute = pathname === "/agent";
  const isChatRoute = pathname === "/chat" || isClawRoute;
  const chatSurface: ChatSurface = isClawRoute ? "claw" : "chat";
  // The data-windows-* titlebar names also cover Linux.
  const windowsTitlebar = shouldUseCustomWindowTitlebar();
  const windowsWallpaperPage = !isChatRoute && windowsTitlebar;
  const { pinned, setPinned, togglePinned } = useSidebarPin();
  const navigate = useNavigate();
  const router = useRouter();

  const rawSearch = useRouterState({ select: (s) => s.location.search }) as
    | Record<string, unknown>
    | undefined;
  const rawThread =
    typeof rawSearch?.thread === "string" ? rawSearch.thread : undefined;
  const rawCompare =
    typeof rawSearch?.compare === "string" ? rawSearch.compare : undefined;
  const rawNew = typeof rawSearch?.new === "string" ? rawSearch.new : undefined;
  const rawProject =
    typeof rawSearch?.project === "string" ? rawSearch.project : undefined;
  const rawLive = rawSearch?.live === true ? true : undefined;
  const rawQuery = queryParam(rawSearch ?? {});
  const liveChatSearch = useMemo<ChatSearch>(
    () => ({
      thread: rawThread,
      compare: rawCompare,
      new: rawNew,
      project: rawProject,
      live: rawLive,
      q: rawQuery,
    }),
    [rawThread, rawCompare, rawNew, rawProject, rawLive, rawQuery],
  );
  // Seed only on /chat; another route's ?project= must not create a phantom chat.
  const [frozenChatSearch, setFrozenChatSearch] = useState<ChatSearch>({});
  const [chatMounted, setChatMounted] = useState(isChatRoute);
  const onChatSurface = pathname === "/chat";
  if (onChatSurface && frozenChatSearch !== liveChatSearch) {
    setFrozenChatSearch(liveChatSearch);
  }
  if (isChatRoute && !chatMounted) {
    setChatMounted(true);
  }
  const chatSearch = onChatSurface ? liveChatSearch : frozenChatSearch;
  const rawConversation =
    typeof rawSearch?.conversation === "string" ? rawSearch.conversation : undefined;
  const rawPane = typeof rawSearch?.pane === "string" ? rawSearch.pane : undefined;
  const liveClawSearch = useMemo<ClawSearch>(
    () => validateClawSearch({ conversation: rawConversation, pane: rawPane }),
    [rawConversation, rawPane],
  );
  const [frozenClawSearch, setFrozenClawSearch] = useState<ClawSearch>({});
  if (isClawRoute && frozenClawSearch !== liveClawSearch) {
    setFrozenClawSearch(liveClawSearch);
  }
  const clawSearch = isClawRoute ? liveClawSearch : frozenClawSearch;
  const shouldMountChat = isChatRoute || chatMounted;

  const isImagesRoute = pathname === "/images";
  const [imagesMounted, setImagesMounted] = useState(isImagesRoute);
  if (isImagesRoute && !imagesMounted) {
    setImagesMounted(true);
  }
  const shouldMountImages = isImagesRoute || imagesMounted;

  const isVideoRoute = pathname === "/video";
  const [videoMounted, setVideoMounted] = useState(isVideoRoute);
  if (isVideoRoute && !videoMounted) {
    setVideoMounted(true);
  }
  const shouldMountVideo = isVideoRoute || videoMounted;

  const isAudioRoute = pathname === "/audio";
  const isLibraryRoute = pathname === "/library";
  const [audioMounted, setAudioMounted] = useState(isAudioRoute);
  if (isAudioRoute && !audioMounted) {
    setAudioMounted(true);
  }
  const shouldMountAudio = isAudioRoute || audioMounted;
  const isChatLike = isChatRoute || isImagesRoute || isVideoRoute || isAudioRoute;
  const mobileShell = useIsMobileShell();
  const nonChatTopInset = mobileShell
    ? ""
    : "pt-[calc(var(--studio-non-chat-content-top-inset,var(--studio-content-top-inset,0px))-var(--studio-non-chat-scroller-top,0px))] [--studio-titlebar-height:var(--studio-non-chat-content-top-inset,var(--studio-content-top-inset,0px))]";

  useTrainingUnloadGuard();
  useTrainingTaskbarProgress();
  useTypeToActivate();
  useExportRuntimeLifecycle();

  const matchedTitle = useMatches({
    select: (matches) => {
      for (let i = matches.length - 1; i >= 0; i--) {
        const { titleKey } = matches[i].staticData;
        if (titleKey) return t(titleKey);
      }
      return null;
    },
  });

  const settingsDialogOpen = useSettingsDialogStore((s) => s.open);
  const usageDialogOpen = useUsageDialogStore((s) => s.open);
  const documentTitle =
    settingsDialogOpen && !isAuthFlowRoute ? t("settings.title") : matchedTitle;

  useLayoutEffect(() => {
    document.title = documentTitle
      ? `${documentTitle} - ${DEFAULT_DOCUMENT_TITLE}`
      : DEFAULT_DOCUMENT_TITLE;
  }, [documentTitle]);

  // Desktop mounts before the port exists, and authFetch retries keep the original URL.
  const desktopShellReady = useDesktopShellReady();
  const updatePopupOpen = useUpdatePopupOpen();

  useEffect(() => {
    if (isAuthFlowRoute || !desktopShellReady) {
      return;
    }
    void backfillModelOverrides();
    if (hasUnfinishedEdits()) void import("@/features/images/edit-bar/edit-finish").then((m) => m.finishEarlierEdits());
    return startPinsSync();
  }, [isAuthFlowRoute, desktopShellReady]);

  useEffect(() => {
    if (isAuthFlowRoute) {
      useSettingsDialogStore.getState().closeDialog();
    }
  }, [isAuthFlowRoute]);

  useShortcut(
    "openSettings",
    () => useSettingsDialogStore.getState().openDialog(),
    { enabled: !isAuthFlowRoute },
  );
  useShortcut(
    "openKeyboardShortcuts",
    () =>
      useSettingsDialogStore.getState().openDialog("keyboard-shortcuts"),
    { enabled: !isAuthFlowRoute },
  );
  const startNewChat = (options?: {
    incognito?: boolean;
    standalone?: boolean;
  }) => {
    const chatRuntime = useChatRuntimeStore.getState();
    // Off Chat, and in the Agent window, the runtime's hidden project must not become the new chat's project.
    const openProjectId = pathname === "/chat" ? chatRuntime.activeProjectId : null;
    const projectId = options?.standalone ? null : openProjectId;
    const incognito = options?.incognito ?? (!projectId && newChatsStartTemporary());
    chatRuntime.setActiveThreadId(null);
    chatRuntime.setActiveProjectId(projectId);
    chatRuntime.setIncognito(incognito);
    const plain = (ignoreBlocker = false) =>
      void navigate({
        to: "/chat",
        search: projectId ? { project: projectId } : { new: createNavigationNonce() },
        ignoreBlocker,
      });
    if (
      !projectId &&
      !incognito &&
      newChatAsDefaultAssistant(
        router.history,
        (thread) => void navigate({ to: "/chat", search: { thread }, ignoreBlocker: true }),
        () => plain(true),
      )
    ) {
      return;
    }
    plain();
  };

  const routeShortcutEnabled = !isAuthFlowRoute && !settingsDialogOpen && !usageDialogOpen;
  useShortcut("newChat", () => startNewChat(), {
    enabled: routeShortcutEnabled,
  });
  useShortcut(
    "newTemporaryChat",
    () => startNewChat({ incognito: true, standalone: true }),
    { enabled: routeShortcutEnabled },
  );
  useShortcut("newStandaloneChat", () => startNewChat({ standalone: true }), {
    enabled: routeShortcutEnabled,
  });

  const pickFolder = useDesktopFolderPick();
  const openingFolder = useOpeningFolder();
  const sidebarMounted = useShortcutAvailable("toggleSidebar", hasAppMenus);
  const findMounted = useShortcutAvailable("findInPage", hasAppMenus);
  const previousChatMounted = useShortcutAvailable("previousChat", hasAppMenus);
  const nextChatMounted = useShortcutAvailable("nextChat", hasAppMenus);
  const viaShortcut = (id: Parameters<typeof triggerShortcut>[0], mounted: boolean) =>
    mounted ? () => void triggerShortcut(id) : null;
  const isOwner = useIsAccountOwner();
  const helpAction = (action: HelpAction) =>
    isAuthFlowRoute || !helpActionAvailable(action, isOwner) ? null : () => runHelpAction(action);
  const goTo = (to: string) => () => void navigate({ to });
  const goAction = (enabled: boolean, go: () => void) => (enabled ? go : null);
  const settingsActions = Object.fromEntries(
    SETTINGS_TABS.map((tab) => [
      `settings-${tab}`,
      !isAuthFlowRoute && settingsTabVisible(tab, isOwner)
        ? () => useSettingsDialogStore.getState().openDialog(tab)
        : null,
    ]),
  ) as Record<SettingsMenuAction, (() => void) | null>;
  useAppMenuActions({
    "new-chat": routeShortcutEnabled ? () => startNewChat() : null,
    "new-temporary-chat": routeShortcutEnabled
      ? () => startNewChat({ incognito: true, standalone: true })
      : null,
    "open-folder":
      routeShortcutEnabled && pickFolder && !openingFolder
        ? () =>
            void openFolderAsProject(pickFolder).then((project) => {
              if (!project) return;
              const chatRuntime = useChatRuntimeStore.getState();
              chatRuntime.setActiveThreadId(null);
              chatRuntime.setActiveProjectId(project.id);
              void navigate({ to: "/chat", search: { project: project.id } });
            })
        : null,
    "toggle-sidebar": viaShortcut("toggleSidebar", sidebarMounted),
    "find": viaShortcut("findInPage", findMounted),
    "previous-chat": viaShortcut("previousChat", previousChatMounted),
    "next-chat": viaShortcut("nextChat", nextChatMounted),
    "back": routeShortcutEnabled ? () => window.history.back() : null,
    "forward": routeShortcutEnabled ? () => window.history.forward() : null,
    "zoom-in": () => zoomInterfaceFromMenu(1),
    "zoom-out": () => zoomInterfaceFromMenu(-1),
    "actual-size": () => zoomInterfaceFromMenu(0),
    "help-documentation": helpAction("help-documentation"),
    "help-keyboard-shortcuts": helpAction("help-keyboard-shortcuts"),
    "help-whats-new": helpAction("help-whats-new"),
    "help-troubleshooting": helpAction("help-troubleshooting"),
    "help-system-status": helpAction("help-system-status"),
    "help-send-feedback": helpAction("help-send-feedback"),
    "go-chat": goAction(
      routeShortcutEnabled,
      () => void navigate({ to: "/chat", search: chatSearch }),
    ),
    "go-projects": goAction(routeShortcutEnabled, goTo("/projects")),
    "go-library": goAction(routeShortcutEnabled, goTo("/library")),
    "go-hub": goAction(routeShortcutEnabled, goTo("/hub")),
    "go-train": goAction(routeShortcutEnabled && !trainBlocked, goTo("/studio")),
    "go-recipes": goAction(routeShortcutEnabled, goTo("/data-recipes")),
    "go-images": goAction(routeShortcutEnabled, goTo("/images")),
    "go-video": goAction(routeShortcutEnabled, goTo("/video")),
    "go-audio": goAction(routeShortcutEnabled, goTo("/audio")),
    "go-export": goAction(routeShortcutEnabled, goTo("/export")),
    ...settingsActions,
  }, desktopShellReady && !updatePopupOpen);

  useShortcut(
    "switchToChat",
    () => void navigate({ to: "/chat", search: chatSearch }),
    { enabled: routeShortcutEnabled },
  );
  useShortcut("switchToProjects", goTo("/projects"), {
    enabled: routeShortcutEnabled,
  });
  useShortcut("switchToHub", goTo("/hub"), {
    enabled: routeShortcutEnabled,
  });
  useShortcut("switchToTrain", goTo("/studio"), {
    enabled: routeShortcutEnabled && !trainBlocked,
  });
  useShortcut("switchToRecipes", goTo("/data-recipes"), {
    enabled: routeShortcutEnabled,
  });
  useShortcut("switchToImages", goTo("/images"), {
    enabled: routeShortcutEnabled,
  });
  useShortcut("switchToVideo", goTo("/video"), {
    enabled: routeShortcutEnabled,
  });
  useShortcut("switchToAudio", goTo("/audio"), {
    enabled: routeShortcutEnabled,
  });
  useShortcut("switchToExport", goTo("/export"), {
    enabled: routeShortcutEnabled,
  });

  useEffect(() => {
    if (isChatRoute) return;
    const chatRuntime = useChatRuntimeStore.getState();
    // Clearing the thread id mid-generation cancels the stream.
    const anyRunning = Object.values(chatRuntime.runningByThreadId).some(
      Boolean,
    );
    if (anyRunning) return;
    chatRuntime.setActiveProjectId(null);
    chatRuntime.setActiveThreadId(null);
    chatRuntime.setIncognito(newChatsStartTemporary());
  }, [isChatRoute]);

  const content = (
    <>
      <PersonalizationSyncMount />
      <SttDeviceSyncMount />
      <InterfaceZoom />
      <WindowMaterialMount route={hideNavbar ? undefined : isChatRoute ? "chat" : "page"} />
      <ReloadSnapshotPrivacy />
      {!isAuthFlowRoute && <ChatSettingsHydrationMount />}
      {!isAuthFlowRoute && <LowDiskNoticeMount />}
      {!isAuthFlowRoute && <GpuMemoryNoticeMount />}
      {!isAuthFlowRoute && <OnboardingMount />}
      {!isAuthFlowRoute && <ApiMonitorOverlay />}
      {hfTokenWarningDialog}
      {remoteCodeConsentDialog}
      {downloadApprovalDialog}
      {transformersUpgradeDialog}
      {managedEngineOfferDialog}
      {llmCompressorConsentDialog}
      {stopRunningChatsDialog}
      {imageViewer}
      {!hideNavbar && commandPalette}
      <HolidaySnow
        page={pathname === "/login" ? "login" : isChatRoute ? "chat" : null}
      />
      {hideNavbar ? (
        <main className="h-dvh flex-1 overflow-y-auto pt-[var(--studio-hidden-route-top-inset,0px)] [--studio-titlebar-height:var(--studio-hidden-route-top-inset,0px)]">
          <RouteBoundary readyWhenCommitted={!routeOwnsReloadReadiness}>
            <Outlet />
          </RouteBoundary>
        </main>
      ) : (
        <SidebarProvider
          pinned={pinned}
          setPinned={setPinned}
          togglePinned={togglePinned}
          data-wallpaper-workspace=""
          data-mobile-shell={mobileShell || undefined}
          data-windows-wallpaper-page={windowsWallpaperPage || undefined}
          data-wallpaper-route={isChatRoute ? "chat" : "page"}
          data-wallpaper-media={isImagesRoute || isVideoRoute || isAudioRoute || undefined}
          className="relative !min-h-0 h-[calc(100dvh-var(--studio-titlebar-height,0px))] overflow-hidden"
        >
          <ChatBackground route={isChatRoute ? "chat" : "page"} backdrop />
          {appSidebar}
          <SidebarEdgeTrigger />
          {windowsWallpaperPage && (
            <div
              data-slot="page-wallpaper-blur"
              // Matches AppSidebar's data-windows-glass-frame.
              data-sidebar-frame={(pinned && !mobileShell) || undefined}
              aria-hidden="true"
            />
          )}
          <SidebarInset
            className={
              isChatLike
                ? "overflow-hidden"
                :
                  isLibraryRoute
                  ? "mt-[var(--studio-non-chat-scroller-top,0px)] overflow-y-auto [scrollbar-gutter:stable]"
                  : "mt-[var(--studio-non-chat-scroller-top,0px)] overflow-y-auto"
            }
          >
            {navbar}
            <div
              ref={findScopeRef}
              {...{ [FIND_SCOPE_ATTRIBUTE]: "" }}
              className={`relative flex min-h-0 min-w-0 flex-1 basis-0 flex-col ${isChatLike ? "overflow-hidden" : "overflow-visible"} ${isChatLike ? "" : nonChatTopInset}`}
            >
              <FindInPage enabled={routeShortcutEnabled} />
              {/* Keep mounted across routes so generation survives. */}
              {shouldMountChat && (
                <div
                  className={
                    isChatRoute
                      ? "flex min-h-0 min-w-0 flex-1 basis-0 flex-col overflow-hidden"
                      : "hidden"
                  }
                  inert={!isChatRoute || undefined}
                >
                  <ChatPageSlot
                    search={chatSearch}
                    active={isChatRoute}
                    surface={chatSurface}
                    clawSearch={clawSearch}
                  />
                </div>
              )}
              {shouldMountImages && (
                <div
                  className={
                    isImagesRoute
                      ? "flex min-h-0 min-w-0 flex-1 basis-0 flex-col overflow-hidden"
                      : "hidden"
                  }
                  inert={!isImagesRoute || undefined}
                >
                  <Suspense fallback={<RouteFallback />}>
                    <InitialReadyPage>
                      {(signalReady) => (
                        <ImagesPage active={isImagesRoute} onInitialReady={signalReady} />
                      )}
                    </InitialReadyPage>
                  </Suspense>
                </div>
              )}
              {shouldMountVideo && (
                <div
                  className={
                    isVideoRoute
                      ? "flex min-h-0 min-w-0 flex-1 basis-0 flex-col overflow-hidden"
                      : "hidden"
                  }
                  inert={!isVideoRoute || undefined}
                >
                  <Suspense fallback={<RouteFallback />}>
                    <InitialReadyPage>
                      {(signalReady) => (
                        <VideoPage active={isVideoRoute} onInitialReady={signalReady} />
                      )}
                    </InitialReadyPage>
                  </Suspense>
                </div>
              )}
              {shouldMountAudio && (
                <div
                  className={
                    isAudioRoute
                      ? "flex min-h-0 min-w-0 flex-1 basis-0 flex-col overflow-hidden"
                      : "hidden"
                  }
                  inert={!isAudioRoute || undefined}
                >
                  <Suspense fallback={<RouteFallback />}>
                    <InitialReadyPage>
                      {(signalReady) => (
                        <AudioPage active={isAudioRoute} onInitialReady={signalReady} />
                      )}
                    </InitialReadyPage>
                  </Suspense>
                </div>
              )}
              {/* wait mode froze navigation behind slow page exits (#5850). */}
              {!isChatRoute && !isImagesRoute && !isVideoRoute && !isAudioRoute && (
                <AnimatePresence initial={false} mode="popLayout">
                  <motion.div
                    key={pathname}
                    initial={{ opacity: 0 }}
                    animate={{ opacity: 1 }}
                    exit={{ opacity: 0 }}
                    transition={{ duration: 0.06 }}
                    className="flex min-h-0 min-w-0 flex-1 basis-0 flex-col overflow-visible"
                  >
                    <RouteBoundary readyWhenCommitted={!routeOwnsReloadReadiness}>
                      <Outlet />
                    </RouteBoundary>
                  </motion.div>
                </AnimatePresence>
              )}
            </div>
          </SidebarInset>
          {/* Beside the scroller, or the wheel would scroll the page under a menu. */}
          {isLibraryRoute && (
            <div
              aria-hidden="true"
              className="modal-lock-cover"
              // A press on the page clears the selection, but not Firefox's right button.
              onPointerDown={({ button }) => {
                if (button !== 2 || !CSS.supports("-moz-appearance", "none")) getSelection()?.removeAllRanges();
              }}
            />
          )}
        </SidebarProvider>
      )}
      {/* Keep these mounts last so existing React useId paths do not shift. */}
      {!isAuthFlowRoute && <HubSourceNoticeMount />}
      {!isAuthFlowRoute && <ScheduledTaskRunNotifier />}
      {!isAuthFlowRoute && isOwner && (
        <LazyImportBoundary fallback={null}>
          <Suspense fallback={null}>
            <ClawBackground />
          </Suspense>
        </LazyImportBoundary>
      )}
      {!isAuthFlowRoute && <NowPlayingMount />}
      {!isAuthFlowRoute && <BlockedOriginPrompt />}
      {!isAuthFlowRoute && (
        <LazyImportBoundary fallback={null}>
          <Suspense fallback={null}>
            <CreateImageDownloads />
          </Suspense>
        </LazyImportBoundary>
      )}
      {!isAuthFlowRoute && <EditDownloadMount />}
      {!isAuthFlowRoute && <JoinClipsMount />}
    </>
  );

  return (
    <AppProvider>
      <CredentialBootstrapGate active={!isAuthFlowRoute}>
        <SharedRunConfigLinkHandler
          chatSearch={shouldMountChat ? chatSearch : null}
        />
        {content}
      </CredentialBootstrapGate>
    </AppProvider>
  );
}
