import { create } from "zustand";

interface ReleaseOffer {
  version: string;
  url?: string | null;
  since?: string;
}

export const useWhatsNew = create<{
  open: boolean;
  // False while the dialog is not mounted (auth routes, before credentials load).
  available: boolean;
  offer?: ReleaseOffer;
  show: (offer?: ReleaseOffer) => void;
  close: () => void;
  setAvailable: (available: boolean) => void;
}>((set) => ({
  open: false,
  available: false,
  show: (offer) => set((s) => (s.available ? { open: true, offer } : s)),
  close: () => set({ open: false, offer: undefined }),
  setAvailable: (available) =>
    set(
      available ? { available } : { available, open: false, offer: undefined },
    ),
}));
