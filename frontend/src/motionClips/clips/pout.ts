import { VRMHumanBoneName } from '@pixiv/three-vrm'
import type { ClipMotion, Vec } from '../build'

const DURATION = 3.6
const CROSS_START = 0.1
const CROSS_END = 0.9
const SNAP_START = 0.75
const SNAP_END = 1.05
const BOB_PERIOD = 0.55
const RETURN_SEC = 0.6

const ANGER = 0.85
const EYES_LOWERED = 0.35
const UNDER_UPPER: Vec = [-0.2, -0.95, 0.3]
const UNDER_LOWER: Vec = [1, 0.08, 0.2]
const OVER_UPPER: Vec = [0.2, -0.72, 0.72]
const OVER_LOWER: Vec = [-1, 0.02, 0.12]

function smooth(from: number, to: number, t: number): number {
  const x = Math.min(1, Math.max(0, (t - from) / (to - from)))
  return x * x * (3 - 2 * x)
}

const motion: ClipMotion = {
  duration: DURATION,
  face: (t) => {
    const sulk = smooth(SNAP_START - 0.2, SNAP_END, t) * (1 - smooth(DURATION - RETURN_SEC, DURATION, t))
    return { anger: ANGER * sulk, eyes: EYES_LOWERED * sulk }
  },
  pose: (t) => {
    const back = 1 - smooth(DURATION - RETURN_SEC, DURATION, t)
    const cross = smooth(CROSS_START, CROSS_END, t) * back
    const snap = smooth(SNAP_START, SNAP_END, t) * back
    const overshoot = Math.exp(-6 * Math.max(0, t - SNAP_END)) * Math.sin(14 * Math.max(0, t - SNAP_END)) * 0.25 * back
    const turn = snap + overshoot
    const huff = Math.exp(-3.5 * Math.max(0, t - 1.5)) * Math.sin((2 * Math.PI * Math.max(0, t - 1.5)) / BOB_PERIOD) * back
    const breath = Math.sin((2 * Math.PI * t) / 1.8) * snap
    return {
      bones: {
        [VRMHumanBoneName.Head]: [-0.16 * turn - 0.05 * huff, 0.5 * turn, 0.06 * turn],
        [VRMHumanBoneName.Neck]: [-0.05 * turn, 0.18 * turn, 0],
        [VRMHumanBoneName.UpperChest]: [-0.03 * snap - 0.02 * huff, 0.1 * turn, 0],
        [VRMHumanBoneName.Chest]: [-0.015 * huff, 0.06 * turn, 0],
        [VRMHumanBoneName.Spine]: [-0.02 * snap, 0.05 * turn, 0.02 * snap],
        [VRMHumanBoneName.LeftShoulder]: [0, 0, 0.07 * cross + 0.03 * huff + 0.01 * breath],
        [VRMHumanBoneName.RightShoulder]: [0, 0, -0.07 * cross - 0.03 * huff - 0.01 * breath],
      },
      right: {
        upper: UNDER_UPPER,
        lower: [UNDER_LOWER[0], UNDER_LOWER[1] + 0.03 * huff, UNDER_LOWER[2]],
        twist: 0,
        fingers: 0.8,
        weight: cross,
      },
      left: {
        upper: OVER_UPPER,
        lower: [OVER_LOWER[0], OVER_LOWER[1] + 0.03 * huff, OVER_LOWER[2]],
        twist: 0,
        fingers: 0.8,
        weight: smooth(CROSS_START + 0.08, CROSS_END + 0.08, t) * back,
      },
    }
  },
}

export default motion
