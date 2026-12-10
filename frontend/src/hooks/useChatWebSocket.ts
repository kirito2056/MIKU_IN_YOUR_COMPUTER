import { useCallback, useEffect, useRef, useState } from 'react'
import {
  BACKEND_WS_URL,
  WS_KEEPALIVE_MS,
  WS_RECONNECT_BASE_MS,
  WS_RECONNECT_MAX_MS,
  WS_REQUEST_IDLE_TIMEOUT_MS,
} from '../config'
import { useAvatarStore } from '../stores/avatarStore'
import { playOggFromBase64Chunks, stopCurrentPlayback } from '../utils/playAudio'

export type ConnectionStatus =
  | 'connecting'
  | 'connected'
  | 'disconnected'
  | 'error'

type ServerMessage = { request_id?: number } & (
  | { type: 'request_start' | 'request_end'; request_id: number }
  | { type: 'response'; message: string }
  | { type: 'stream_start' }
  | { type: 'stream_chunk'; text: string }
  | { type: 'stream_end'; message: string }
  | { type: 'error'; message: string }
  | { type: 'pong' }
  | { type: 'audio_start'; format: string }
  | { type: 'audio_chunk'; data: string }
  | { type: 'audio_end' }
  | { type: 'tts_error'; message: string }
  | { type: 'expression'; motion: string | null; action?: string; emotion: string; audio?: boolean }
  | { type: 'proactive_start'; trigger: string }
  | { type: 'proactive_end' }
  | { type: 'activity'; state: 'active' | 'focused' | 'away' | 'unknown' }
)

type ChatWebSocketOptions = {
  onProactiveMessage?: (message: string, trigger: string) => void
}

export type StreamCallbacks = {
  onStart?: () => void
  onChunk?: (text: string) => void
  onEnd?: (message: string) => void
}

type SendOptions = {
  withTts?: boolean
  stream?: boolean
  streamCallbacks?: StreamCallbacks
}

type Turn = {
  requestId: number
  resolve: (text: string) => void
  reject: (err: Error) => void
  callbacks?: StreamCallbacks
  withTts: boolean
  text: string | null
  timer: ReturnType<typeof setTimeout> | null
}

export function useChatWebSocket(options?: ChatWebSocketOptions) {
  const onProactiveRef = useRef(options?.onProactiveMessage)
  onProactiveRef.current = options?.onProactiveMessage
  const proactiveRef = useRef<string | null>(null)
  const wsRef = useRef<WebSocket | null>(null)
  const reconnectAttempts = useRef(0)
  const reconnectTimer = useRef<ReturnType<typeof setTimeout> | null>(null)
  const keepaliveTimer = useRef<ReturnType<typeof setInterval> | null>(null)
  const turnRef = useRef<Turn | null>(null)
  const nextRequestId = useRef(0)
  const responseRequestId = useRef<number | null>(null)
  const completedRequestId = useRef<number | null>(null)
  const requestMarkersObserved = useRef(false)
  const audioChunksRef = useRef<string[]>([])
  const pendingMotion = useRef<string | null>(null)
  const pendingReaction = useRef<{ action: string; emotion: string } | null>(null)
  const playbackId = useRef(0)
  const lastServerError = useRef<string | null>(null)
  const settingsRef = useRef<{ withTts: boolean } | null>(null)
  const unmounted = useRef(false)

  const [status, setStatus] = useState<ConnectionStatus>('connecting')
  const [statusMessage, setStatusMessage] = useState('연결 중…')
  const [ttsError, setTtsError] = useState<string | null>(null)

  const endTurn = useCallback((err?: Error) => {
    const turn = turnRef.current
    if (!turn) return
    turnRef.current = null
    completedRequestId.current = err ? null : turn.requestId
    if (turn.timer) clearTimeout(turn.timer)
    if (err) {
      turn.reject(err)
    } else {
      turn.resolve(turn.text ?? '')
    }
  }, [])

  const stopAudio = useCallback(() => {
    playbackId.current += 1
    audioChunksRef.current = []
    stopCurrentPlayback()
  }, [])

  const armTurnTimeout = useCallback(() => {
    const turn = turnRef.current
    if (!turn) return
    if (turn.timer) clearTimeout(turn.timer)
    turn.timer = setTimeout(() => {
      if (turnRef.current !== turn) return
      if (proactiveRef.current === null) {
        audioChunksRef.current = []
        pendingMotion.current = null
        pendingReaction.current = null
      }
      endTurn(new Error('응답 시간이 초과되었습니다.'))
      if (!requestMarkersObserved.current) wsRef.current?.close()
    }, WS_REQUEST_IDLE_TIMEOUT_MS)
  }, [endTurn])

  const finishAudio = useCallback(async () => {
    const id = ++playbackId.current
    const chunks = audioChunksRef.current
    audioChunksRef.current = []
    try {
      await playOggFromBase64Chunks(chunks)
    } catch (err) {
      if (id === playbackId.current) {
        const msg =
          err instanceof Error ? err.message : '오디오 재생에 실패했습니다.'
        setTtsError(msg)
      }
    }
  }, [])

  const connect = useCallback(() => {
    if (unmounted.current) return

    const current = wsRef.current?.readyState
    if (current === WebSocket.OPEN || current === WebSocket.CONNECTING) return

    setStatus('connecting')
    setStatusMessage('연결 중…')

    const ws = new WebSocket(BACKEND_WS_URL)
    wsRef.current = ws

    ws.onopen = () => {
      if (unmounted.current || wsRef.current !== ws) return
      lastServerError.current = null
      responseRequestId.current = null
      requestMarkersObserved.current = false
      setStatus('connected')
      setStatusMessage('연결됨')
      if (settingsRef.current) {
        ws.send(JSON.stringify({ type: 'settings', with_tts: settingsRef.current.withTts }))
      }
      if (keepaliveTimer.current) clearInterval(keepaliveTimer.current)
      keepaliveTimer.current = setInterval(() => {
        if (wsRef.current === ws && ws.readyState === WebSocket.OPEN) {
          ws.send(JSON.stringify({ type: 'ping' }))
        }
      }, WS_KEEPALIVE_MS)
    }

    ws.onmessage = (event) => {
      if (unmounted.current || wsRef.current !== ws || ws.readyState !== WebSocket.OPEN) return
      let data: ServerMessage
      try {
        data = JSON.parse(event.data)
      } catch {
        return
      }

      if (data.type !== 'error') reconnectAttempts.current = 0
      if (data.type === 'pong') return
      if (data.type === 'activity') {
        useAvatarStore.getState().setDrowsy(data.state === 'away')
        return
      }

      if (data.type === 'request_start') {
        requestMarkersObserved.current = true
        responseRequestId.current = data.request_id
        return
      }
      if (data.type === 'request_end') {
        if (responseRequestId.current === data.request_id) responseRequestId.current = null
        return
      }

      if (data.type === 'proactive_start') {
        proactiveRef.current = data.trigger
        return
      }
      if (data.type === 'proactive_end') {
        proactiveRef.current = null
        return
      }
      const proactiveTrigger = proactiveRef.current
      if (proactiveTrigger !== null) {
        switch (data.type) {
          case 'stream_start':
          case 'stream_chunk':
            return
          case 'stream_end':
          case 'response':
            if (data.message) onProactiveRef.current?.(data.message, proactiveTrigger)
            return
          case 'audio_end':
            void finishAudio()
            return
          case 'tts_error':
            setTtsError(data.message)
            return
        }
      }

      const turn = turnRef.current
      const requestId = data.request_id ?? responseRequestId.current
      if (data.type === 'error' && requestId !== null && requestId !== turn?.requestId) {
        console.warn('[채팅 후처리]', data.message)
        return
      }
      if (
        proactiveTrigger === null &&
        requestId !== null &&
        requestId !== (turn?.requestId ?? completedRequestId.current)
      ) return
      if (turn) armTurnTimeout()

      switch (data.type) {
        case 'stream_start':
          turn?.callbacks?.onStart?.()
          return
        case 'stream_chunk':
          turn?.callbacks?.onChunk?.(data.text)
          return
        case 'stream_end':
        case 'response':
          if (!turn || turn.text !== null) return
          turn.text = data.message
          turn.callbacks?.onEnd?.(data.message)
          if (!turn.withTts) endTurn()
          return
        case 'expression':
          if (data.audio === false) {
            const avatar = useAvatarStore.getState()
            avatar.triggerSpeakingMotion(data.motion)
            avatar.react(data.action ?? '없음', data.emotion)
            return
          }
          pendingMotion.current = data.motion
          pendingReaction.current = { action: data.action ?? '없음', emotion: data.emotion }
          return
        case 'audio_start': {
          stopAudio()
          setTtsError(null)
          const avatar = useAvatarStore.getState()
          avatar.triggerSpeakingMotion(pendingMotion.current)
          if (pendingReaction.current) avatar.react(pendingReaction.current.action, pendingReaction.current.emotion)
          pendingMotion.current = null
          pendingReaction.current = null
          return
        }
        case 'audio_chunk':
          audioChunksRef.current.push(data.data)
          return
        case 'audio_end':
          if (turn?.timer) {
            clearTimeout(turn.timer)
            turn.timer = null
          }
          void finishAudio().finally(() => {
            if (turnRef.current === turn) endTurn()
          })
          return
        case 'tts_error':
          setTtsError(data.message)
          endTurn()
          return
        case 'error':
          if (turn && turn.text !== null) {
            setTtsError(data.message)
            endTurn()
          } else if (turn) {
            endTurn(new Error(data.message))
          } else {
            lastServerError.current = data.message
            setStatus('error')
            setStatusMessage(data.message)
          }
          return
      }
    }

    ws.onclose = () => {
      if (unmounted.current || wsRef.current !== ws) return
      wsRef.current = null
      responseRequestId.current = null
      proactiveRef.current = null
      if (keepaliveTimer.current) {
        clearInterval(keepaliveTimer.current)
        keepaliveTimer.current = null
      }
      endTurn(new Error(lastServerError.current ?? '연결이 끊어졌습니다.'))
      stopAudio()
      useAvatarStore.getState().setDrowsy(false)

      const delay = Math.min(
        WS_RECONNECT_BASE_MS * 2 ** reconnectAttempts.current,
        WS_RECONNECT_MAX_MS,
      )
      reconnectAttempts.current += 1
      const reason = lastServerError.current
      setStatus(reason ? 'error' : 'disconnected')
      setStatusMessage(
        `${reason ? `${reason} · ` : ''}재연결 중… (${reconnectAttempts.current}번째, ${Math.round(delay / 1000)}초 후)`,
      )

      reconnectTimer.current = setTimeout(() => {
        reconnectTimer.current = null
        connect()
      }, delay)
    }

    ws.onerror = () => {
      if (unmounted.current || wsRef.current !== ws) return
      setStatus('error')
      setStatusMessage(lastServerError.current ?? '연결 오류')
    }
  }, [armTurnTimeout, endTurn, finishAudio, stopAudio])

  useEffect(() => {
    unmounted.current = false
    connect()

    return () => {
      unmounted.current = true
      if (reconnectTimer.current) {
        clearTimeout(reconnectTimer.current)
        reconnectTimer.current = null
      }
      if (keepaliveTimer.current) {
        clearInterval(keepaliveTimer.current)
        keepaliveTimer.current = null
      }
      endTurn(new Error('연결 종료'))
      stopAudio()
      const ws = wsRef.current
      wsRef.current = null
      ws?.close()
    }
  }, [connect, endTurn, stopAudio])

  const sendMessage = useCallback(
    (message: string, options?: SendOptions): Promise<string> => {
      const ws = wsRef.current
      if (!ws || ws.readyState !== WebSocket.OPEN) {
        return Promise.reject(new Error('백엔드에 연결되어 있지 않습니다.'))
      }

      if (turnRef.current) {
        return Promise.reject(new Error('이전 메시지 처리 중입니다.'))
      }

      setTtsError(null)
      pendingMotion.current = null
      pendingReaction.current = null
      const withTts = options?.withTts ?? false
      const requestId = ++nextRequestId.current

      return new Promise((resolve, reject) => {
        turnRef.current = {
          requestId,
          resolve,
          reject,
          callbacks: options?.streamCallbacks,
          withTts,
          text: null,
          timer: null,
        }
        armTurnTimeout()
        ws.send(
          JSON.stringify({
            type: 'chat',
            request_id: requestId,
            message,
            stream: options?.stream ?? true,
            with_tts: withTts,
          }),
        )
      })
    },
    [armTurnTimeout],
  )

  const updateSettings = useCallback((settings: { withTts: boolean }) => {
    settingsRef.current = settings
    const ws = wsRef.current
    if (ws && ws.readyState === WebSocket.OPEN) {
      ws.send(JSON.stringify({ type: 'settings', with_tts: settings.withTts }))
    }
  }, [])

  return { status, statusMessage, sendMessage, ttsError, updateSettings }
}
