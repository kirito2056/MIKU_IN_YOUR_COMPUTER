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
  blocked?: 'minimized' | 'maximized' | 'covered'
}

interface PerchFeet {
  id: string
  from: number
  to: number
}

interface MikuBridge {
  setClickThrough: (ignore: boolean) => void
  onPerchTarget?: (callback: (target: PerchTarget | null) => void) => () => void
  setPerchFeet?: (feet: PerchFeet) => void
}

interface Window {
  miku?: MikuBridge
}
