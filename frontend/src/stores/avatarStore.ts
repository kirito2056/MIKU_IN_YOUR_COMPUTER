import { create } from 'zustand'

export type LipSyncShape = {
  aa: number
  ih: number
  ou: number
  ee: number
  oh: number
}

export const NEUTRAL_LIPS: LipSyncShape = {
  aa: 0,
  ih: 0,
  ou: 0,
  ee: 0,
  oh: 0,
}

export type Reaction = {
  id: number
  action: string
  emotion: string
}

type AvatarState = {
  isSpeaking: boolean
  lipSync: LipSyncShape
  motionBoost: number
  speakingMotion: string | null
  drowsy: boolean
  reaction: Reaction | null
  setSpeaking: (speaking: boolean) => void
  setLipSync: (lipSync: LipSyncShape) => void
  resetLipSync: () => void
  triggerSpeakingMotion: (motion?: string | null) => void
  setDrowsy: (drowsy: boolean) => void
  react: (action: string, emotion: string) => void
}

export const useAvatarStore = create<AvatarState>((set) => ({
  isSpeaking: false,
  lipSync: NEUTRAL_LIPS,
  motionBoost: 0,
  speakingMotion: null,
  drowsy: false,
  reaction: null,
  setSpeaking: (isSpeaking) => set({ isSpeaking }),
  setLipSync: (lipSync) => set({ lipSync }),
  resetLipSync: () => set({ lipSync: NEUTRAL_LIPS }),
  triggerSpeakingMotion: (motion = null) =>
    set((state) => ({ motionBoost: state.motionBoost + 1, speakingMotion: motion })),
  setDrowsy: (drowsy) => set({ drowsy }),
  react: (action, emotion) =>
    set((state) => ({ reaction: { id: (state.reaction?.id ?? 0) + 1, action, emotion } })),
}))
