import { VRMHumanBoneName } from '@pixiv/three-vrm'
import type { ClipMotion } from '../build'

const DURATION = 3.2
const RISE_START = 0.25
const RISE_END = 0.95
const FALL_START = 2.2
const FALL_END = 3.1
const LEFT_LAG = 0.07
const PALM_UP_TWIST = 2.5
const WRIST_TWIST = -0.55
const SHOULDER_LIFT = 0.34
const HEAD_TILT = 0.3
const HEAD_TURN = 0.08
const SPINE_LEAN = 0.04
const SETTLE_AMOUNT = 0.05
const SETTLE_PERIOD = 1.3

function smoothstep(from: number, to: number, t: number): number {
  const x = Math.min(1, Math.max(0, (t - from) / (to - from)))
  return x * x * (3 - 2 * x)
}

function envelope(t: number, lag: number): number {
  return smoothstep(RISE_START + lag, RISE_END + lag, t) * (1 - smoothstep(FALL_START + lag, FALL_END + lag, t))
}

const motion: ClipMotion = {
  duration: DURATION,
  pose: (t) => {
    const right = envelope(t, 0)
    const left = envelope(t, LEFT_LAG)
    const body = envelope(t, LEFT_LAG / 2)
    const overshoot = Math.sin(Math.PI * smoothstep(RISE_START, RISE_END + 0.35, t))
    const settle = SETTLE_AMOUNT * Math.sin((2 * Math.PI * (t - RISE_END)) / SETTLE_PERIOD) * body
    const lift = SHOULDER_LIFT * body + 0.08 * overshoot * body
    const forearmUp = -0.12 + 0.08 * overshoot + settle
    return {
      bones: {
        [VRMHumanBoneName.LeftShoulder]: [0, 0, lift],
        [VRMHumanBoneName.RightShoulder]: [0, 0, -lift * 0.9],
        [VRMHumanBoneName.Head]: [0.04 * body, HEAD_TURN * body, HEAD_TILT * body],
        [VRMHumanBoneName.Neck]: [0, 0, 0.1 * body],
        [VRMHumanBoneName.Spine]: [0, 0, -SPINE_LEAN * body],
        [VRMHumanBoneName.UpperChest]: [-0.03 * body, 0, 0],
      },
      left: {
        upper: [-0.06, -1, 0.12],
        lower: [0.78, forearmUp, 0.6],
        twist: -PALM_UP_TWIST,
        wrist: [WRIST_TWIST, 0, 0],
        fingers: { thumb: 0, index: 0.05, middle: 0.12, ring: 0.2, little: 0.28 },
        weight: left,
      },
      right: {
        upper: [0.06, -1, 0.12],
        lower: [-0.78, forearmUp + 0.04, 0.6],
        twist: PALM_UP_TWIST,
        wrist: [WRIST_TWIST, 0, 0],
        fingers: { thumb: 0, index: 0.05, middle: 0.12, ring: 0.2, little: 0.28 },
        weight: right,
      },
    }
  },
}

export default motion
