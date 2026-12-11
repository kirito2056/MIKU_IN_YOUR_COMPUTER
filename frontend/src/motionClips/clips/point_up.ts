import { VRMHumanBoneName } from '@pixiv/three-vrm'
import type { ClipMotion } from '../build'

const DURATION = 3.4
const RISE_START = 0.2
const RISE_END = 0.9
const FALL_START = 2.75
const FALL_END = 3.35
const WAG_START = 1.0
const WAG_PERIOD = 0.5
const WAG_COUNT = 3
const WAG_FORWARD = 0.14
const WAG_SIDE = 0.14
const THUMB_TUCK = 1.6
const PALM_TWIST = Math.PI / 2
const HEAD_TILT = 0.09
const HEAD_NOD = 0.05

function smoothstep(from: number, to: number, t: number): number {
  const x = Math.min(1, Math.max(0, (t - from) / (to - from)))
  return x * x * (3 - 2 * x)
}

const motion: ClipMotion = {
  duration: DURATION,
  pose: (t) => {
    const up = smoothstep(RISE_START, RISE_END, t) * (1 - smoothstep(FALL_START, FALL_END, t))
    const hip = smoothstep(RISE_START + 0.1, RISE_END + 0.15, t) * (1 - smoothstep(FALL_START - 0.1, FALL_END, t))
    const wagPhase = (t - WAG_START) / WAG_PERIOD
    const wagging = wagPhase > 0 && wagPhase < WAG_COUNT ? 1 : 0
    const tap = wagging * Math.pow(Math.sin(Math.PI * wagPhase), 2)
    const forward = WAG_FORWARD * tap
    const side = WAG_SIDE * wagging * Math.sin(2 * Math.PI * wagPhase) * Math.sin((Math.PI * wagPhase) / WAG_COUNT)
    return {
      bones: {
        [VRMHumanBoneName.Head]: [HEAD_NOD * tap * up, 0.06 * up, -HEAD_TILT * up],
        [VRMHumanBoneName.Spine]: [0, 0.04 * up, 0.02 * up],
        [VRMHumanBoneName.UpperChest]: [0.02 * tap, 0, 0],
        [VRMHumanBoneName.RightShoulder]: [0, 0, -0.08 * up],
      },
      right: {
        upper: [-0.5, -0.55, 0.6],
        lower: [-0.02 + side, 1, 0.12 + forward],
        twist: PALM_TWIST,
        fingers: { thumb: THUMB_TUCK, index: 0, middle: 1, ring: 1, little: 1 },
        weight: up,
      },
      left: {
        upper: [0.6, -0.75, -0.25],
        lower: [-0.7, -0.55, 0.45],
        twist: 0,
        fingers: 0.5,
        weight: hip,
      },
    }
  },
}

export default motion
