import { VRMHumanBoneName } from '@pixiv/three-vrm'
import type { ClipMotion, Vec } from '../build'

const DURATION = 4.2
const SUPPORT_START = 0.05
const SUPPORT_END = 0.85
const RAISE_START = 0.2
const RAISE_END = 1.1
const RELAX_START = 3.5
const SWAY_PERIOD = 2.2
const TAP_PERIOD = 0.9
const RETURN_SEC = 0.6

const CHIN_UPPER: Vec = [-0.05, -0.85, 0.5]
const CHIN_LOWER: Vec = [0.4, 0.9, 0.05]
const SUPPORT_UPPER: Vec = [0.1, -0.9, 0.3]
const SUPPORT_LOWER: Vec = [-1, 0.08, 0.2]

function smooth(from: number, to: number, t: number): number {
  const x = Math.min(1, Math.max(0, (t - from) / (to - from)))
  return x * x * (3 - 2 * x)
}

const motion: ClipMotion = {
  duration: DURATION,
  pose: (t) => {
    const relax = (1 - 0.45 * smooth(RELAX_START, DURATION, t)) * (1 - smooth(DURATION - RETURN_SEC, DURATION, t))
    const support = smooth(SUPPORT_START, SUPPORT_END, t) * relax
    const raise = smooth(RAISE_START, RAISE_END, t) * relax
    const settle = smooth(0.5, 1.5, t) * relax
    const sway = Math.sin((2 * Math.PI * (t - 1)) / SWAY_PERIOD) * settle
    const tap = Math.max(0, Math.sin((2 * Math.PI * (t - 1.3)) / TAP_PERIOD)) * smooth(1.2, 1.6, t)
    return {
      bones: {
        [VRMHumanBoneName.Head]: [-0.14 * settle + 0.02 * sway, 0.16 * settle + 0.04 * sway, 0.12 * settle + 0.03 * sway],
        [VRMHumanBoneName.Neck]: [-0.05 * settle, 0.06 * settle, 0.04 * settle],
        [VRMHumanBoneName.UpperChest]: [0, 0.04 * settle, 0.02 * sway],
        [VRMHumanBoneName.Spine]: [0.02 * settle, 0.03 * settle, 0.025 * sway],
        [VRMHumanBoneName.Hips]: [0, 0, -0.012 * sway],
        [VRMHumanBoneName.RightShoulder]: [0, 0, -0.06 * raise],
      },
      right: {
        upper: CHIN_UPPER,
        lower: [CHIN_LOWER[0], CHIN_LOWER[1] + 0.03 * tap, CHIN_LOWER[2] - 0.04 * tap],
        twist: 0,
        fingers: { thumb: 0.5, index: 0.05, middle: 0.9, ring: 1, little: 1 },
        weight: raise,
      },
      left: {
        upper: SUPPORT_UPPER,
        lower: SUPPORT_LOWER,
        twist: 0,
        fingers: 0.6,
        weight: support,
      },
    }
  },
}

export default motion
