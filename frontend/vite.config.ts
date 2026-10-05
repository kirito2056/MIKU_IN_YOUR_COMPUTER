import { defineConfig, loadEnv, type Plugin } from 'vite'
import react from '@vitejs/plugin-react'

const BACKEND_SOURCES = ['ws://localhost:8000', 'http://localhost:8000']
const DEV_SOURCES = ['ws://localhost:5173', 'http://localhost:5173']

function originOf(raw: string | undefined): string | null {
  if (!raw?.trim()) return null
  try {
    return new URL(raw.trim()).origin
  } catch {
    return null
  }
}

function contentSecurityPolicy(isDev: boolean, env: Record<string, string>): Plugin {
  const backendWs = originOf(env.VITE_BACKEND_WS_URL)
  const connect = [
    "'self'",
    ...BACKEND_SOURCES,
    ...(backendWs ? [backendWs] : []),
    ...(isDev ? DEV_SOURCES : []),
    'blob:',
    'data:',
  ]
  const policy = [
    "default-src 'self'",
    `script-src 'self'${isDev ? " 'unsafe-inline'" : ''}`,
    "style-src 'self' 'unsafe-inline'",
    "img-src 'self' data: blob:",
    "media-src 'self' data: blob:",
    `connect-src ${Array.from(new Set(connect)).join(' ')}`,
    "object-src 'none'",
    "base-uri 'none'",
    "form-action 'none'",
  ].join('; ')
  return {
    name: 'miku-csp',
    transformIndexHtml: (html) => html.replace('%MIKU_CSP%', policy),
  }
}

export default defineConfig(({ command, mode }) => {
  const env = loadEnv(mode, process.cwd(), 'VITE_')
  return {
    plugins: [react(), contentSecurityPolicy(command === 'serve', env)],
    server: {
      port: 5173,
      strictPort: true,
    },
    base: './',
  }
})
