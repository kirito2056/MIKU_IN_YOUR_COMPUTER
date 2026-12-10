import { Component, type ErrorInfo, type ReactNode } from 'react'
import { setClickThrough } from '../utils/clickThrough'

type ErrorBoundaryProps = {
  fallback: (error: Error) => ReactNode
  children: ReactNode
}

type ErrorBoundaryState = {
  error: Error | null
}

export class ErrorBoundary extends Component<ErrorBoundaryProps, ErrorBoundaryState> {
  state: ErrorBoundaryState = { error: null }

  static getDerivedStateFromError(error: Error): ErrorBoundaryState {
    return { error }
  }

  componentDidCatch(error: Error, info: ErrorInfo) {
    console.error('[ErrorBoundary]', error, info.componentStack)
  }

  render() {
    if (this.state.error) {
      return (
        <div style={{ position: 'relative', width: '100%', height: '100%', pointerEvents: 'none' }}>
          {this.props.fallback(this.state.error)}
          <button
            type="button"
            onPointerEnter={() => setClickThrough(false)}
            onPointerLeave={() => setClickThrough(true)}
            onClick={() => {
              setClickThrough(true)
              this.setState({ error: null })
            }}
            style={{
              position: 'absolute',
              bottom: '8px',
              left: '50%',
              transform: 'translateX(-50%)',
              cursor: 'pointer',
              pointerEvents: 'auto',
            }}
          >
            다시 시도
          </button>
        </div>
      )
    }
    return this.props.children
  }
}
