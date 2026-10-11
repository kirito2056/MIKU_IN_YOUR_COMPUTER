/// <reference types="vite/client" />

interface ImportMetaEnv {
  readonly VITE_BACKEND_WS_URL?: string
}

interface ImportMeta {
  readonly env: ImportMetaEnv
}

interface PerchTarget {
  id: string
  left: number
  top: number
  right: number
}

interface MikuBridge {
  setClickThrough: (ignore: boolean) => void
  onPerchTarget?: (callback: (target: PerchTarget | null) => void) => () => void
}

interface Window {
  miku?: MikuBridge
}
