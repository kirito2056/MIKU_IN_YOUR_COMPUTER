import { Suspense, useEffect, useMemo, useRef, useState, type CSSProperties } from 'react'
import { FEET_FROM_BOTTOM, HEAD_FROM_BOTTOM, SEAT_FROM_BOTTOM, Scene3D } from './components/Scene3D'
import { ChatPanel } from './components/ChatPanel'
import { ErrorBoundary } from './components/ErrorBoundary'
import { usePerchTarget } from './hooks/usePerchTarget'
import { useAvatarStore } from './stores/avatarStore'
import { setClickThrough } from './utils/clickThrough'

const HOME_RIGHT = 440
const PERCH_SCALE = 0.5
const PERCH_ANCHOR = 0.8
const PERCH_EDGE_MARGIN = 60
const PERCH_FOLLOW_MS = 150
const PERCH_FADE_MS = 180
const PERCH_RETURN_MS = 1200
const FEET_HALF_WIDTH = 0.2
const FALL_GRAVITY = 4000
const FALL_MIN_MS = 250
const FALL_MAX_MS = 800
const FALL_EASING = 'cubic-bezier(0.333, 0, 0.667, 0.333)'
const CORNER_ACTION = '구석으로'
const CORNER_HOLD_MS = 5000
const CORNER_SLIDE_MS = 900
const CORNER_HIDDEN = 0.3

type Viewport = { width: number; height: number; zoomFactor: number }
type Box = { left: number; top: number; width: number; height: number }
type CornerPhase = 'away' | 'returning' | null

function ModelLoadingFallback() {
  return (
    <div style={{
      width: '100%',
      height: '100%',
      display: 'flex',
      alignItems: 'center',
      justifyContent: 'center',
      color: '#00ffff',
      fontSize: '18px',
      backgroundColor: 'rgba(0, 0, 0, 0.3)',
    }}>
      Miku 로딩 중...
    </div>
  )
}

function ModelErrorFallback({ error }: { error: Error }) {
  return (
    <div style={{
      width: '100%',
      height: '100%',
      display: 'flex',
      alignItems: 'flex-end',
      justifyContent: 'center',
      paddingBottom: '40px',
      boxSizing: 'border-box',
      color: '#fca5a5',
      fontSize: '14px',
    }}>
      Miku 모델을 불러오지 못했어요: {error.message}
    </div>
  )
}

function readViewport(): Viewport {
  const width = window.innerWidth
  const zoomFactor = width > 0 && window.outerWidth > 0 ? window.outerWidth / width : 1
  return { width, height: window.innerHeight, zoomFactor }
}

function useViewport(): Viewport {
  const [viewport, setViewport] = useState(readViewport)
  useEffect(() => {
    const onResize = () => setViewport(readViewport())
    window.addEventListener('resize', onResize)
    return () => window.removeEventListener('resize', onResize)
  }, [])
  return viewport
}

function homeBox(viewport: Viewport): Box {
  const height = Math.min(1440, viewport.height)
  const width = height * 2 / 3
  const spareWidth = viewport.width - width
  const left = spareWidth < 0 ? spareWidth / 2 : Math.max(0, spareWidth - HOME_RIGHT)
  return { left, top: viewport.height - height, width, height }
}

function cornerBox(viewport: Viewport): Box {
  const home = homeBox(viewport)
  return { ...home, left: -home.width * CORNER_HIDDEN }
}

function perchBox(target: PerchTarget, viewport: Viewport): Box {
  const height = Math.min(1440, viewport.height) * PERCH_SCALE
  const width = height * 2 / 3
  const left = Math.max(0, target.left)
  const right = Math.min(viewport.width, target.right)
  const span = right - left
  const margin = Math.min(PERCH_EDGE_MARGIN, span / 2)
  const anchor = left + span * PERCH_ANCHOR
  const centerX = Math.min(Math.max(anchor, left + margin), right - margin)
  return { left: centerX - width / 2, top: target.top + height * SEAT_FROM_BOTTOM - height, width, height }
}

function perchSpot(target: PerchTarget | null, viewportHeight: number): PerchTarget | null {
  const perchHeight = Math.min(1440, viewportHeight) * PERCH_SCALE
  const headroom = perchHeight * (HEAD_FROM_BOTTOM - SEAT_FROM_BOTTOM)
  return target && !target.blocked && target.top >= headroom ? target : null
}

function fallDuration(from: PerchTarget, viewport: Viewport): number {
  const home = homeBox(viewport)
  const distance = Math.max(0, home.top + home.height * (1 - FEET_FROM_BOTTOM) - from.top)
  return Math.min(FALL_MAX_MS, Math.max(FALL_MIN_MS, Math.sqrt((2 * distance) / FALL_GRAVITY) * 1000))
}

function useLandingPerchSpot(target: PerchTarget | null, viewport: Viewport, grounded: boolean) {
  const spot = grounded ? null : perchSpot(target, viewport.height)
  const spotId = spot?.id ?? null
  const targetId = target?.id ?? null
  const [fallen, setFallen] = useState(false)
  const [fallMs, setFallMs] = useState(0)
  const live = fallen ? null : spot
  const liveId = live?.id ?? null
  const [shown, setShown] = useState<PerchTarget | null>(null)
  const [visible, setVisible] = useState(true)
  const shownId = useRef<string | null>(null)
  const latestLive = useRef(live)
  latestLive.current = live
  const latestShown = useRef(shown)
  latestShown.current = shown
  const latestViewport = useRef(viewport)
  latestViewport.current = viewport

  useEffect(() => {
    if (liveId === shownId.current) {
      setVisible(true)
      return
    }
    const from = latestShown.current
    if (liveId === null && from && targetId === shownId.current) {
      shownId.current = null
      setShown(null)
      setVisible(true)
      setFallen(true)
      setFallMs(fallDuration(from, latestViewport.current))
      return
    }
    setVisible(false)
    const timer = setTimeout(() => {
      shownId.current = liveId
      setShown(latestLive.current)
      setVisible(true)
    }, PERCH_FADE_MS)
    return () => clearTimeout(timer)
  }, [liveId, targetId])

  useEffect(() => {
    if (liveId === shownId.current) setShown(live)
  }, [live, liveId])

  useEffect(() => {
    if (!fallMs) return
    const timer = setTimeout(() => setFallMs(0), fallMs)
    return () => clearTimeout(timer)
  }, [fallMs])

  useEffect(() => {
    if (!fallen || fallMs || !spotId) return
    const timer = setTimeout(() => setFallen(false), PERCH_RETURN_MS)
    return () => clearTimeout(timer)
  }, [fallen, fallMs, spotId])

  return { spot: shown, visible, fallMs }
}

function useCornerRetreat(target: PerchTarget | null, viewport: Viewport) {
  const retreatId = useAvatarStore((s) => s.reaction?.action === CORNER_ACTION ? s.reaction.id : null)
  const [corner, setCorner] = useState<CornerPhase>(null)
  const landing = useLandingPerchSpot(target, viewport, corner !== null)
  const onGround = landing.spot === null && landing.fallMs === 0

  useEffect(() => {
    if (retreatId !== null) setCorner('away')
    else setCorner((phase) => phase === null ? null : 'returning')
  }, [retreatId])

  useEffect(() => {
    if (!corner || !onGround) return
    const timer = corner === 'away'
      ? setTimeout(() => setCorner('returning'), CORNER_SLIDE_MS + CORNER_HOLD_MS)
      : setTimeout(() => setCorner(null), CORNER_SLIDE_MS)
    return () => clearTimeout(timer)
  }, [corner, onGround, retreatId])

  return { ...landing, corner }
}

function useReportPerchFeet(target: PerchTarget | null, viewport: Viewport) {
  useEffect(() => {
    if (!target) return
    const box = perchBox(target, viewport)
    const center = box.left + box.width / 2
    const half = box.width * FEET_HALF_WIDTH
    window.miku?.setPerchFeet?.({
      id: target.id,
      from: (center - half - target.left) * viewport.zoomFactor,
      to: (center + half - target.left) * viewport.zoomFactor,
    })
  }, [target, viewport])
}

function modelBoxStyle(
  target: PerchTarget | null,
  follow: boolean,
  visible: boolean,
  fallMs: number,
  corner: CornerPhase,
  viewport: Viewport,
): CSSProperties {
  const fade = `opacity ${PERCH_FADE_MS}ms ease`
  const opacity = visible ? 1 : 0
  if (!target) {
    if (fallMs) {
      const fall = `left ${fallMs}ms linear, ${['top', 'width', 'height'].map((p) => `${p} ${fallMs}ms ${FALL_EASING}`).join(', ')}`
      return { ...homeBox(viewport), opacity, transition: `${fall}, ${fade}` }
    }
    if (corner) {
      const slide = `left ${CORNER_SLIDE_MS}ms ease-in-out, ${fade}`
      return { ...(corner === 'returning' ? homeBox(viewport) : cornerBox(viewport)), opacity, transition: slide }
    }
    return { ...homeBox(viewport), opacity, transition: fade }
  }
  return {
    ...perchBox(target, viewport),
    opacity,
    transition: follow ? `left ${PERCH_FOLLOW_MS}ms linear, top ${PERCH_FOLLOW_MS}ms linear, ${fade}` : fade,
  }
}

const MODEL_ONLY = /\/test\/?$/.test(window.location.pathname)

function App() {
  const [currentMotion, setCurrentMotion] = useState<string | null>(null)
  const targetDip = usePerchTarget()
  const viewport = useViewport()
  const { width, zoomFactor } = viewport
  const target = useMemo(() => {
    if (!targetDip) return null
    const left = targetDip.left / zoomFactor
    const right = targetDip.right / zoomFactor
    if (right <= 0 || left >= width) return null
    return { ...targetDip, left, right, top: targetDip.top / zoomFactor }
  }, [targetDip, width, zoomFactor])
  const { spot, visible, fallMs, corner } = useCornerRetreat(target, viewport)
  useReportPerchFeet(target, viewport)
  const prevSpotId = useRef<string | null>(null)
  const followSameSpot = spot !== null && spot.id === prevSpotId.current
  useEffect(() => {
    prevSpotId.current = spot?.id ?? null
  }, [spot])

  return (
    <div style={{
      position: 'relative',
      width: '100vw',
      height: '100vh',
      overflow: 'hidden',
    }}>
      <div
        onPointerEnter={() => setClickThrough(false)}
        onPointerLeave={() => setClickThrough(true)}
        style={{
          position: 'absolute',
          ...modelBoxStyle(spot, followSameSpot, visible, fallMs, corner, viewport),
          boxSizing: 'border-box',
          pointerEvents: 'auto',
        }}
      >
        <ErrorBoundary fallback={(error) => <ModelErrorFallback error={error} />}>
          <Suspense fallback={<ModelLoadingFallback />}>
            <Scene3D onMotionSelect={setCurrentMotion} perched={spot !== null} />
          </Suspense>
        </ErrorBoundary>
      </div>

      {!MODEL_ONLY && <ErrorBoundary fallback={(error) => (
        <div role="alert" style={{
          position: 'absolute',
          right: '40px',
          bottom: '40px',
          maxWidth: '400px',
          color: '#fca5a5',
          backgroundColor: 'rgba(0, 0, 0, 0.75)',
          overflowWrap: 'anywhere',
          pointerEvents: 'none',
        }}>
          채팅을 시작하지 못했어요: {error.message}
        </div>
      )}>
        <ChatPanel currentMotion={currentMotion} />
      </ErrorBoundary>}
    </div>
  )
}

export default App
