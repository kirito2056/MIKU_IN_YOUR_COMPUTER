import shutil
import subprocess
import unittest
from pathlib import Path


FRONTEND = Path(__file__).resolve().parents[2] / "frontend"


@unittest.skipUnless(shutil.which("node"), "requires Node.js")
class AudioTest(unittest.TestCase):
    def run_node(self, script):
        loader = """
            import { createRequire } from 'node:module'
            import { fileURLToPath } from 'node:url'

            const require = createRequire(import.meta.url)
            const { registerHooks } = require('node:module')
            if (!registerHooks) process.exit(77)
            if (!process.features.typescript) {
              let babel, preset
              try {
                babel = require('@babel/core')
                preset = require.resolve('@babel/preset-typescript')
              } catch {
                process.exit(77)
              }
              registerHooks({
                load(url, context, next) {
                  if (!url.endsWith('.ts')) return next(url, context)
                  const { code } = babel.transformFileSync(fileURLToPath(url), { presets: [preset] })
                  return { format: 'module', source: code, shortCircuit: true }
                },
              })
            }
        """
        result = subprocess.run(
            ["node", "--input-type=module"],
            cwd=FRONTEND, input=loader + script, capture_output=True, text=True, timeout=10,
        )
        if result.returncode == 77:
            self.skipTest("requires Node.js module hooks and native or Babel TypeScript support")
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_lip_shape_for_8khz_at_different_sample_rates(self):
        self.run_node("""
            import assert from 'node:assert/strict'
            const { computeLipSync } = await import('./src/utils/lipSync.ts')

            for (const sampleRate of [48000, 96000]) {
              const fftSize = 2048
              const shape = computeLipSync({
                context: { sampleRate },
                fftSize,
                frequencyBinCount: fftSize / 2,
                getByteTimeDomainData: data => data.fill(160),
                getByteFrequencyData(data) {
                  data.fill(0)
                  data[Math.round(8000 * fftSize / sampleRate)] = 255
                },
              })
              assert.deepEqual(shape, { aa: 1, ih: 0, ou: 0, ee: 0, oh: 0 })
            }
        """)

    def test_cancel_before_and_during_decode(self):
        self.run_node("""
            import assert from 'node:assert/strict'
            registerHooks({
              resolve(name, context, next) {
                if (name === '../stores/avatarStore') {
                  return { url: 'data:text/javascript,export const useAvatarStore = globalThis.store', shortCircuit: true }
                }
                return next(name === './lipSync' ? './lipSync.ts' : name, context)
              },
            })
            globalThis.store = { getState: () => ({ resetLipSync() {}, setSpeaking() {} }) }
            globalThis.Blob = class {
              constructor() { assert.fail('Audio playback created an intermediate Blob') }
            }
            const { playOggFromBase64Chunks, stopCurrentPlayback } = await import('./src/utils/playAudio.ts')
            const started = Promise.withResolvers()
            let decodeCount = 0
            let openContexts = 0
            globalThis.AudioContext = class {
              constructor() { openContexts += 1 }
              decodeAudioData(buffer) {
                decodeCount += 1
                assert.deepEqual([...new Uint8Array(buffer)], [1, 2, 3, 4])
                started.resolve()
                return new Promise(() => {})
              }
              close() { openContexts -= 1 }
            }
            const chunks = ['AQI=', 'AwQ=']
            const first = playOggFromBase64Chunks(chunks)
            stopCurrentPlayback()
            await first
            assert.equal(decodeCount, 0)
            assert.equal(openContexts, 0)

            const second = playOggFromBase64Chunks(chunks)
            await started.promise
            stopCurrentPlayback()
            await second
            assert.equal(decodeCount, 1)
            assert.equal(openContexts, 0)
        """)
