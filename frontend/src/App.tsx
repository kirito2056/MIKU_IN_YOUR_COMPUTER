import { Suspense, useEffect, useRef, useState, type CSSProperties } from 'react'
import { FEET_FROM_BOTTOM, HEAD_FROM_BOTTOM, Scene3D } from './components/Scene3D'
import { ChatPanel } from './components/ChatPanel'
import { ErrorBoundary } from './components/ErrorBoundary'
import { usePerchTarget } from './hooks/usePerchTarget'

const PERCH_SCALE = 0.5
const PERCH_ANCHOR = 0.8
const PERCH_EDGE_MARGIN = 60
const PERCH_FOLLOW_MS = 150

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

function useViewportHeight() {
  const [height, setHeight] = useState(window.innerHeight)
  useEffect(() => {
    const onResize = () => setHeight(window.innerHeight)
    window.addEventListener('resize', onResize)
    return () => window.removeEventListener('resize', onResize)
  }, [])
  return height
}

function modelBoxStyle(target: PerchTarget | null, follow: boolean, viewportHeight: number): CSSProperties {
  const homeHeight = Math.min(1440, viewportHeight)
  const perchHeight = homeHeight * PERCH_SCALE
  if (!target || target.top < perchHeight * HEAD_FROM_BOTTOM) {
    return {
      right: '440px',
      bottom: 0,
      width: homeHeight * 2 / 3,
      height: homeHeight,
    }
  }
  const span = target.right - target.left
  const anchor = target.left + span * PERCH_ANCHOR
  const centerX = Math.min(Math.max(anchor, target.left + PERCH_EDGE_MARGIN), target.right - PERCH_EDGE_MARGIN)
  const width = perchHeight * 2 / 3
  return {
    left: centerX - width / 2,
    top: target.top + perchHeight * FEET_FROM_BOTTOM - perchHeight,
    width,
    height: perchHeight,
    transition: follow ? `left ${PERCH_FOLLOW_MS}ms linear, top ${PERCH_FOLLOW_MS}ms linear` : undefined,
  }
}

function App() {
  const [currentMotion, setCurrentMotion] = useState<string | null>(null)
  const perchTarget = usePerchTarget()
  const viewportHeight = useViewportHeight()
  const prevPerchId = useRef<string | null>(null)
  const followSameTarget = perchTarget !== null && perchTarget.id === prevPerchId.current
  useEffect(() => {
    prevPerchId.current = perchTarget?.id ?? null
  }, [perchTarget])

  return (
    <div style={{
      position: 'relative',
      width: '100vw',
      height: '100vh',
      overflow: 'hidden',
    }}>
      <div style={{
        position: 'absolute',
        ...modelBoxStyle(perchTarget, followSameTarget, viewportHeight),
        boxSizing: 'border-box',
        pointerEvents: 'auto',
      }}>
        <ErrorBoundary fallback={(error) => <ModelErrorFallback error={error} />}>
          <Suspense fallback={<ModelLoadingFallback />}>
            <Scene3D onMotionSelect={setCurrentMotion} />
          </Suspense>
        </ErrorBoundary>
      </div>

      <ChatPanel currentMotion={currentMotion} />
    </div>
  )
}

export default App
