import { Suspense, useState } from 'react'
import { Scene3D } from './components/Scene3D'
import { ChatPanel } from './components/ChatPanel'
import { ErrorBoundary } from './components/ErrorBoundary'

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

function App() {
  const [currentMotion, setCurrentMotion] = useState<string | null>(null)

  return (
    <div style={{
      position: 'relative',
      width: '100vw',
      height: '100vh',
      overflow: 'hidden',
    }}>
      <div style={{
        position: 'absolute',
        left: 0,
        bottom: 0,
        width: 'calc(min(1440px, 100vh) * 2 / 3)',
        height: 'min(1440px, 100vh)',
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
