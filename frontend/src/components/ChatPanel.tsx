import {
  memo,
  useCallback,
  useEffect,
  useLayoutEffect,
  useRef,
  useState,
  type FormEvent,
  type KeyboardEvent,
} from 'react'
import { useChatWebSocket } from '../hooks/useChatWebSocket'
import { useAvatarStore } from '../stores/avatarStore'
import { setClickThrough } from '../utils/clickThrough'

export type ChatMessage = {
  id: string
  role: 'user' | 'assistant' | 'error'
  content: string
}

type ChatPanelProps = {
  currentMotion?: string | null
}

const MAX_MESSAGE_LENGTH = 2000
const MAX_HISTORY_MESSAGES = 200

const STATUS_COLOR: Record<string, string> = {
  connected: '#4ade80',
  connecting: '#facc15',
  disconnected: '#fb923c',
  error: '#f87171',
}

function nextId() {
  return `${Date.now()}-${Math.random().toString(36).slice(2, 8)}`
}

function ChatBubble({ role, content }: Pick<ChatMessage, 'role' | 'content'>) {
  return (
    <div
      style={{
        marginBottom: '10px',
        textAlign: role === 'user' ? 'right' : 'left',
      }}
    >
      <span
        style={{
          display: 'inline-block',
          maxWidth: '92%',
          padding: '8px 12px',
          borderRadius: '12px',
          fontSize: role === 'user' ? '18px' : '19px',
          lineHeight: 1.45,
          whiteSpace: 'pre-wrap',
          wordBreak: 'break-word',
          backgroundColor:
            role === 'user'
              ? 'rgba(0, 255, 255, 0.15)'
              : role === 'error'
                ? 'rgba(248, 113, 113, 0.2)'
                : 'rgba(255, 255, 255, 0.08)',
          color:
            role === 'error' ? '#fca5a5' : role === 'user' ? '#e0ffff' : 'white',
        }}
      >
        {content}
      </span>
    </div>
  )
}

const MessageLog = memo(function MessageLog({ messages }: { messages: ChatMessage[] }) {
  return (
    <div role="log" aria-label="대화 기록" aria-live="polite" aria-relevant="additions">
      {messages.map((message) => (
        <ChatBubble key={message.id} role={message.role} content={message.content} />
      ))}
    </div>
  )
})

export function ChatPanel({ currentMotion }: ChatPanelProps) {
  const isSpeaking = useAvatarStore((s) => s.isSpeaking)
  const [messages, setMessages] = useState<ChatMessage[]>([
    {
      id: 'welcome',
      role: 'assistant',
      content: '마스터, 뭐 하고 있어? 말 걸어 봐.',
    },
  ])
  const appendMessage = useCallback((role: ChatMessage['role'], content: string) => {
    const message = { id: nextId(), role, content }
    setMessages((prev) => [...prev, message].slice(-MAX_HISTORY_MESSAGES))
  }, [])
  const { status, statusMessage, sendMessage, ttsError, updateSettings } = useChatWebSocket({
    onProactiveMessage: (message) => appendMessage('assistant', message),
  })
  const [input, setInput] = useState('')
  const [withTts, setWithTts] = useState(true)

  useEffect(() => {
    updateSettings({ withTts })
  }, [updateSettings, withTts])
  const [isSending, setIsSending] = useState(false)
  const [streamingText, setStreamingText] = useState<string | null>(null)
  const historyRef = useRef<HTMLDivElement>(null)
  const followHistoryRef = useRef(true)
  const inputRef = useRef<HTMLTextAreaElement>(null)
  const restoreFocusRef = useRef(false)

  const text = input.trim()
  const isTooLong = Array.from(text).length > MAX_MESSAGE_LENGTH
  const inputDisabled = status !== 'connected' || isSending || isSpeaking
  const canSend = !inputDisabled && text.length > 0 && !isTooLong

  useLayoutEffect(() => {
    const el = historyRef.current
    if (el && followHistoryRef.current) {
      el.scrollTop = el.scrollHeight
    }
  }, [messages, streamingText, isSpeaking, ttsError])

  useEffect(() => {
    if (!inputDisabled && restoreFocusRef.current) {
      restoreFocusRef.current = false
      inputRef.current?.focus()
    }
  }, [inputDisabled])

  useEffect(() => () => setClickThrough(true), [])

  const handleSend = useCallback(async () => {
    if (!canSend) return

    restoreFocusRef.current = true
    setInput('')
    setIsSending(true)
    setStreamingText('')
    appendMessage('user', text)

    let partialReply = ''
    try {
      await sendMessage(text, {
        withTts,
        streamCallbacks: {
          onChunk: (chunk) => {
            partialReply += chunk
            setStreamingText(partialReply)
          },
          onEnd: (message) => {
            partialReply = ''
            setStreamingText(null)
            if (message.trim()) {
              appendMessage('assistant', message)
            } else {
              appendMessage('error', '미쿠가 빈 답변을 보냈습니다.')
            }
          },
        },
      })
    } catch (err) {
      const msg =
        err instanceof Error ? err.message : '응답을 받지 못했습니다.'
      if (partialReply) appendMessage('assistant', partialReply)
      appendMessage('error', msg)
    } finally {
      setStreamingText(null)
      setIsSending(false)
    }
  }, [appendMessage, canSend, sendMessage, text, withTts])

  const onSubmit = (e: FormEvent) => {
    e.preventDefault()
    void handleSend()
  }

  const onKeyDown = (e: KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === 'Enter' && !e.shiftKey && !e.nativeEvent.isComposing) {
      e.preventDefault()
      void handleSend()
    }
  }

  return (
    <div
      onPointerEnter={() => setClickThrough(false)}
      onPointerLeave={() => setClickThrough(true)}
      style={{
        position: 'absolute',
        bottom: '40px',
        right: '40px',
        backgroundColor: 'rgba(0, 0, 0, 0.75)',
        color: 'white',
        padding: '20px',
        borderRadius: '15px',
        width: '400px',
        maxHeight: '520px',
        display: 'flex',
        flexDirection: 'column',
        fontFamily: 'sans-serif',
        pointerEvents: 'auto',
        zIndex: 10,
        boxSizing: 'border-box',
      }}
    >
      <div
        style={{
          display: 'flex',
          justifyContent: 'space-between',
          alignItems: 'center',
          marginBottom: '12px',
          gap: '8px',
        }}
      >
        <p
          style={{
            margin: 0,
            fontSize: '24px',
            color: '#00ffff',
            fontWeight: 'bold',
          }}
        >
          Miku
        </p>
        <div
          style={{
            display: 'flex',
            alignItems: 'center',
            gap: '8px',
            flexShrink: 0,
          }}
        >
          {currentMotion && (
            <span
              style={{
                fontSize: '11px',
                color: '#aaa',
                backgroundColor: '#333',
                padding: '3px 6px',
                borderRadius: '4px',
              }}
            >
              {currentMotion}
            </span>
          )}
          <span
            title={statusMessage}
            style={{
              display: 'inline-flex',
              alignItems: 'center',
              gap: '5px',
              fontSize: '11px',
              color: '#bbb',
            }}
          >
            <span
              style={{
                width: '8px',
                height: '8px',
                borderRadius: '50%',
                backgroundColor: STATUS_COLOR[status] ?? '#888',
                flexShrink: 0,
              }}
            />
            {statusMessage}
          </span>
        </div>
      </div>

      <div
        ref={historyRef}
        onScroll={(e) => {
          const el = e.currentTarget
          followHistoryRef.current = el.scrollHeight - el.clientHeight - el.scrollTop <= 2
        }}
        style={{
          flex: 1,
          overflowY: 'auto',
          marginBottom: '12px',
          paddingRight: '4px',
          minHeight: '120px',
          maxHeight: '320px',
        }}
      >
        <MessageLog messages={messages} />
        {streamingText && <ChatBubble role="assistant" content={streamingText} />}
        {streamingText === '' && (
          <p style={{ margin: 0, fontSize: '16px', color: '#888' }}>
            미쿠가 생각 중…
          </p>
        )}
        {isSpeaking && (
          <p style={{ margin: 0, fontSize: '16px', color: '#7dd3fc' }}>
            미쿠가 말하는 중…
          </p>
        )}
        {ttsError && (
          <p style={{ margin: '6px 0 0', fontSize: '13px', color: '#fca5a5' }}>
            TTS: {ttsError}
          </p>
        )}
      </div>

      <div
        style={{
          display: 'flex',
          alignItems: 'center',
          gap: '8px',
          marginBottom: '8px',
          fontSize: '13px',
          color: '#aaa',
        }}
      >
        <label style={{ display: 'flex', alignItems: 'center', gap: '6px', cursor: 'pointer' }}>
          <input
            type="checkbox"
            checked={withTts}
            onChange={(e) => setWithTts(e.target.checked)}
            disabled={isSending || isSpeaking}
          />
          음성(TTS)
        </label>
      </div>

      {isTooLong && (
        <p id="chat-length-error" style={{ margin: '0 0 8px', color: '#fca5a5' }}>
          메시지는 2,000자까지 보낼 수 있습니다.
        </p>
      )}
      <form onSubmit={onSubmit} style={{ display: 'flex', gap: '8px' }}>
        <textarea
          ref={inputRef}
          value={input}
          onChange={(e) => setInput(e.target.value)}
          onKeyDown={onKeyDown}
          placeholder={
            status === 'connected'
              ? '메시지 입력 (Enter 전송)'
              : '백엔드 연결 대기 중…'
          }
          disabled={inputDisabled}
          aria-invalid={isTooLong}
          aria-describedby={isTooLong ? 'chat-length-error' : undefined}
          rows={2}
          style={{
            flex: 1,
            resize: 'none',
            borderRadius: '10px',
            border: '1px solid rgba(0, 255, 255, 0.3)',
            backgroundColor: 'rgba(0, 0, 0, 0.5)',
            color: 'white',
            padding: '10px 12px',
            fontSize: '16px',
            fontFamily: 'inherit',
          }}
        />
        <button
          type="submit"
          disabled={!canSend}
          style={{
            alignSelf: 'flex-end',
            padding: '10px 16px',
            borderRadius: '10px',
            border: 'none',
            backgroundColor: canSend ? '#00bcd4' : '#444',
            color: canSend ? '#000' : '#888',
            fontWeight: 'bold',
            fontSize: '15px',
            cursor: canSend ? 'pointer' : 'not-allowed',
          }}
        >
          전송
        </button>
      </form>
    </div>
  )
}
