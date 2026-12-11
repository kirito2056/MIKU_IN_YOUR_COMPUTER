import { VRMHumanBoneName } from '@pixiv/three-vrm'
import type { ClipMotion } from '../build'

const DURATION = 4.8
const LOOK_AWAY = [0.1, 0.7] as const
const LOOK_BACK = [1.3, 1.6] as const
const RISE = [1.6, 2.1] as const
const FALL = [3.9, 4.5] as const
const WAVE_START = 2.0
const WAVE_PERIOD = 0.45
const WAVE_COUNT = 3
const WAVE_SWAY = 0.22
const AWAY_YAW = 0.45
const AWAY_PITCH = -0.08
const HEAD_TILT = 0.12
const PALM_TWIST = Math.PI / 2

function smoothstep(from: number, to: number, t: number): number {
  const x = Math.min(1, Math.max(0, (t - from) / (to - from)))
  return x * x * (3 - 2 * x)
}

const motion: ClipMotion = {
  duration: DURATION,
  pose: (t) => {
    const away = smoothstep(LOOK_AWAY[0], LOOK_AWAY[1], t) * (1 - smoothstep(LOOK_BACK[0], LOOK_BACK[1], t))
    const hand = smoothstep(RISE[0], RISE[1], t) * (1 - smoothstep(FALL[0], FALL[1], t))
    const wavePhase = (t - WAVE_START) / WAVE_PERIOD
    const waving = wavePhase > 0 && wavePhase < WAVE_COUNT ? Math.sin((Math.PI * wavePhase) / WAVE_COUNT) : 0
    const sway = WAVE_SWAY * waving * Math.sin(2 * Math.PI * wavePhase)
    return {
      bones: {
        [VRMHumanBoneName.Neck]: [0.5 * AWAY_PITCH * away, 0.4 * AWAY_YAW * away, 0],
        [VRMHumanBoneName.Head]: [AWAY_PITCH * away, 0.6 * AWAY_YAW * away, -HEAD_TILT * hand],
        [VRMHumanBoneName.Spine]: [0, 0.08 * away + 0.03 * hand, 0.02 * hand],
        [VRMHumanBoneName.RightShoulder]: [0, 0, -0.05 * hand],
      },
      right: {
        upper: [-0.55, -0.7, 0.35],
        lower: [-0.2 + sway, 0.9, 0.3],
        twist: PALM_TWIST,
        fingers: 0,
        weight: hand,
      },
    }
  },
}

export default motion
