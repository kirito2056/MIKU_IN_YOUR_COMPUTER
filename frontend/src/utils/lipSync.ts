import type { LipSyncShape } from '../stores/avatarStore'

let timeData = new Uint8Array(0)
let freqData = new Uint8Array(0)

export function computeLipSync(analyser: AnalyserNode): LipSyncShape {
  if (timeData.length !== analyser.fftSize) timeData = new Uint8Array(analyser.fftSize)
  if (freqData.length !== analyser.frequencyBinCount) {
    freqData = new Uint8Array(analyser.frequencyBinCount)
  }

  analyser.getByteTimeDomainData(timeData)
  let sumSq = 0
  for (let i = 0; i < timeData.length; i += 1) {
    const sample = (timeData[i] - 128) / 128
    sumSq += sample * sample
  }
  const rms = Math.sqrt(sumSq / timeData.length)
  const volume = Math.min(1, rms * 6)

  if (volume < 0.03) {
    return { aa: 0, ih: 0, ou: 0, ee: 0, oh: 0 }
  }

  analyser.getByteFrequencyData(freqData)
  let weighted = 0
  let total = 0
  for (let i = 0; i < freqData.length; i += 1) {
    weighted += i * freqData[i]
    total += freqData[i]
  }
  const centroidHz = total > 0
    ? (weighted / total) * analyser.context.sampleRate / analyser.fftSize
    : 8400

  const shape: LipSyncShape = { aa: 0, ih: 0, ou: 0, ee: 0, oh: 0 }

  if (centroidHz < 6720) {
    shape.oh = volume * 0.85
    shape.ou = volume * 0.45
  } else if (centroidHz < 11520) {
    shape.aa = volume
  } else if (centroidHz < 14880) {
    shape.ee = volume * 0.75
    shape.ih = volume * 0.35
  } else {
    shape.ih = volume * 0.9
    shape.ee = volume * 0.4
  }

  return shape
}
