const DEFAULT_WS = 'ws://localhost:8000/ws/chat'

/** 백엔드 WebSocket URL (Vite: VITE_BACKEND_WS_URL) */
export const BACKEND_WS_URL =
  import.meta.env.VITE_BACKEND_WS_URL?.trim() || DEFAULT_WS

export const WS_RECONNECT_BASE_MS = 1000
export const WS_RECONNECT_MAX_MS = 30000
export const WS_KEEPALIVE_MS = 25000
export const WS_REQUEST_IDLE_TIMEOUT_MS = 310000
