import type { LocalPick } from "./local-pick";

const DEFAULT_THREAD_ID = "__default";

type ResearchRequest = { text: string; planResearch: "files" | "web" };

type SendPicker = {
  localPick: LocalPick | null;
  activeThreadId: string | null;
  activeThreadEpoch: number;
};

type PreStreamRunReservation = {
  threadIds: Set<string>;
  usesLocalModel: boolean;
  picker?: SendPicker;
  researchRequest?: ResearchRequest;
  cancel?: (threadIds: string[]) => void;
  failed?: () => void;
  cancelled: boolean;
  claimed: boolean;
};

export interface LocalPreStreamRunReservation {
  token: symbol;
  threadIds: string[];
}

export interface PreStreamRunReservationOptions {
  usesLocalModel: boolean;
  picker?: SendPicker;
  researchRequest?: ResearchRequest;
  cancel?: (threadIds: string[]) => void;
  failed?: () => void;
}

const reservations = new Map<symbol, PreStreamRunReservation>();
const reservationByThreadId = new Map<string, symbol>();
const listeners = new Set<() => void>();

export function subscribePreStreamRunReservations(
  listener: () => void,
): () => void {
  listeners.add(listener);
  return () => {
    listeners.delete(listener);
  };
}

function notifyReservationsChanged(): void {
  for (const listener of [...listeners]) listener();
}

export function preStreamRunThreadIdsForAdapter(
  unstableThreadId: string | null | undefined,
  activeThreadId: string | null | undefined,
): string[] {
  return preStreamRunThreadIdsForRuntime([unstableThreadId], activeThreadId);
}

export function preStreamRunThreadIdsForRuntime(
  runtimeThreadIds: Iterable<string | null | undefined>,
  activeThreadId: string | null | undefined,
): string[] {
  const identifiedThreadIds = [
    ...new Set(Array.from(runtimeThreadIds).filter(Boolean)),
  ] as string[];
  if (identifiedThreadIds.length > 0) {
    return identifiedThreadIds;
  }
  return activeThreadId ? [activeThreadId] : [];
}

function normalizedThreadIds(
  threadIds: Iterable<string | null | undefined>,
): string[] {
  const ids = [...new Set(Array.from(threadIds).filter(Boolean))] as string[];
  return ids.length > 0 ? ids : [DEFAULT_THREAD_ID];
}

export function findPreStreamRunReservation(
  threadIds: Iterable<string | null | undefined>,
): symbol | null {
  for (const threadId of normalizedThreadIds(threadIds)) {
    const token = reservationByThreadId.get(threadId);
    if (token) {
      return token;
    }
  }
  return null;
}

export function pickerOfPreStreamRun(
  threadIds: Iterable<string | null | undefined>,
): SendPicker | undefined {
  const token = findPreStreamRunReservation(threadIds);
  return token ? reservations.get(token)?.picker : undefined;
}

// Attachment preparation can finish asynchronously. The same send reservation
// owns the choice until the message is appended or the send is cancelled.
export function takeResearchRequest(threadId: string, text: string): ResearchRequest | undefined {
  const token = findPreStreamRunReservation([threadId]);
  const reservation = token && reservations.get(token);
  if (!reservation || reservation.cancelled) return;
  const request = reservation.researchRequest;
  reservation.researchRequest = undefined;
  return request?.text === text ? request : undefined;
}

export function ownsLocalPick(
  pick: LocalPick,
  threadIds: readonly string[],
  activeThreadId: string | null,
): boolean {
  return pick.threadId === null
    ? activeThreadId === null || pickerOfPreStreamRun(threadIds)?.localPick?.at === pick.at
    : threadIds.includes(pick.threadId);
}

export function hasPreStreamRunReservation(
  threadIds: Iterable<string | null | undefined>,
): boolean {
  return findPreStreamRunReservation(threadIds) !== null;
}

export function reservePreStreamRun(
  threadIds: Iterable<string | null | undefined>,
  options: PreStreamRunReservationOptions = { usesLocalModel: true },
): symbol | null {
  const ids = normalizedThreadIds(threadIds);
  if (ids.some((threadId) => reservationByThreadId.has(threadId))) {
    return null;
  }
  const token = Symbol("pre-stream-run");
  reservations.set(token, {
    threadIds: new Set(ids),
    usesLocalModel: options.usesLocalModel,
    picker: options.picker,
    researchRequest: options.researchRequest,
    cancel: options.cancel,
    failed: options.failed,
    cancelled: false,
    claimed: false,
  });
  for (const threadId of ids) {
    reservationByThreadId.set(threadId, token);
  }
  notifyReservationsChanged();
  return token;
}

export function listLocalPreStreamRunReservations(): LocalPreStreamRunReservation[] {
  return Array.from(reservations.entries())
    .filter(
      ([, reservation]) => reservation.usesLocalModel && !reservation.cancelled,
    )
    .map(([token, reservation]) => ({
      token,
      threadIds: [...reservation.threadIds].filter(
        (threadId) => threadId !== DEFAULT_THREAD_ID,
      ),
    }));
}

function cancelPreStreamReservation(token: symbol): boolean {
  const reservation = reservations.get(token);
  if (!reservation || reservation.cancelled) return false;
  reservation.cancelled = true;
  try {
    reservation.cancel?.(
      [...reservation.threadIds].filter((id) => id !== DEFAULT_THREAD_ID),
    );
  } catch {
    // A response may have ended between the user's gesture and cancellation.
  }
  reservation.cancel = undefined;
  for (const id of reservation.threadIds) {
    if (reservationByThreadId.get(id) === token)
      reservationByThreadId.delete(id);
  }
  if (!reservation.claimed) reservations.delete(token);
  notifyReservationsChanged();
  return true;
}

export function cancelPreStreamRunReservations(
  tokens: Iterable<symbol>,
): number {
  let cancelled = 0;
  for (const token of new Set(tokens)) {
    if (
      reservations.get(token)?.usesLocalModel &&
      cancelPreStreamReservation(token)
    )
      cancelled += 1;
  }
  return cancelled;
}

export function cancelPreStreamRunForThreadIds(
  threadIds: readonly string[],
): boolean {
  // An unresolved composer must never target the shared default reservation.
  if (threadIds.length === 0) return false;
  const token = findPreStreamRunReservation(threadIds);
  return token ? cancelPreStreamReservation(token) : false;
}

export function claimPreStreamRunReservation(token: symbol): boolean {
  const reservation = reservations.get(token);
  if (!reservation || reservation.cancelled) {
    return false;
  }
  reservation.claimed = true;
  return true;
}

export function isPreStreamRunReservationCancelled(token: symbol): boolean {
  return reservations.get(token)?.cancelled ?? false;
}

export function adoptPreStreamRunReservation(
  token: symbol,
  threadIds: Iterable<string | null | undefined>,
): boolean {
  const reservation = reservations.get(token);
  if (!reservation || reservation.cancelled) {
    return false;
  }
  const ids = normalizedThreadIds(threadIds);
  if (
    ids.some((threadId) => {
      const existing = reservationByThreadId.get(threadId);
      return existing !== undefined && existing !== token;
    })
  ) {
    return false;
  }
  for (const threadId of ids) {
    reservation.threadIds.add(threadId);
    reservationByThreadId.set(threadId, token);
  }
  notifyReservationsChanged();
  return true;
}

export function releasePreStreamRunReservation(token: symbol): boolean {
  const reservation = reservations.get(token);
  if (!reservation) {
    return false;
  }
  reservations.delete(token);
  for (const threadId of reservation.threadIds) {
    if (reservationByThreadId.get(threadId) === token) {
      reservationByThreadId.delete(threadId);
    }
  }
  notifyReservationsChanged();
  return true;
}

export function failPreStreamRunReservation(token: symbol): boolean {
  const failed = reservations.get(token)?.failed;
  if (!releasePreStreamRunReservation(token)) return false;
  failed?.();
  return true;
}

export function releasePreStreamRunForThreadIds(
  threadIds: Iterable<string | null | undefined>,
): boolean {
  const token = findPreStreamRunReservation(threadIds);
  return token ? releasePreStreamRunReservation(token) : false;
}
