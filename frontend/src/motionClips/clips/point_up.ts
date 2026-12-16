import { VRMHumanBoneName } from '@pixiv/three-vrm'
import type { ClipMotion } from '../build'

const DURATION = 3.9
const HIP_START = 0.1
const HIP_END = 0.75
const HIP_LEAVE = 3.2
const RISE_START = 0.55
const RISE_END = 1.25
const FALL_START = 3.05
const FALL_END = 3.65
const WAG_START = 1.35
const WAG_PERIOD = 0.5
const WAG_COUNT = 3
const WAG_FORWARD = 0.14
const WAG_SIDE = 0.14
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
    const hip = smoothstep(HIP_START, HIP_END, t) * (1 - smoothstep(HIP_LEAVE, DURATION, t))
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
        fingers: { thumbFold: 1, index: 0, middle: 1, ring: 1, little: 1 },
        weight: up,
      },
      left: {
        upper: [0.8, -0.62, -0.06],
        lower: [-0.62, -0.5, 0.72],
        palm: [-0.6, 0.1, -0.8],
        fingers: 0.25,
        weight: hip,
      },
    }
  },
}

export default motion
