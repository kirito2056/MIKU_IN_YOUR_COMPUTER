import { VRMHumanBoneName } from '@pixiv/three-vrm'
import type { ClipMotion, Vec } from '../build'

const DURATION = 4.2
const RAISE_START = 0.2
const RAISE_END = 1.2
const LOWER_START = 2.9
const LOWER_END = 3.9
const FADE_IN_END = 0.6
const FADE_OUT_START = 3.6
const MOUTH_OPEN = 1
const EYES_CLOSED = 0.85
const HEAD_BACK_RAD = -0.22
const HEAD_TILT_RAD = 0.06
const CHEST_BACK_RAD = -0.07
const SHOULDER_LIFT_RAD = 0.12
const COVER_UPPER: Vec = [-0.14, -0.64, 0.72]
const COVER_LOWER: Vec = [0.5, 0.86, 0.13]
const DOWN_UPPER: Vec = [-0.3, -0.95, 0.05]
const DOWN_LOWER: Vec = [-0.15, -0.9, 0.4]
const RAISE_VIA_LOWER: Vec = [-0.2, 0, 1]
const DOWN_PALM: Vec = [0.95, -0.3, 0]
const COVER_PALM: Vec = [0.2, -0.1, -1]
const STRETCH_UPPER: Vec = [0.45, -0.85, -0.2]
const STRETCH_LOWER: Vec = [0.55, -0.8, 0.1]

const smooth = (a: number, b: number, t: number) => {
  const x = Math.min(1, Math.max(0, (t - a) / (b - a)))
  return x * x * (3 - 2 * x)
}
const mix = (a: Vec, b: Vec, k: number): Vec => [a[0] + (b[0] - a[0]) * k, a[1] + (b[1] - a[1]) * k, a[2] + (b[2] - a[2]) * k]

const motion: ClipMotion = {
  duration: DURATION,
  face: (t) => ({
    mouth: MOUTH_OPEN * smooth(0.15, 0.75, t) * (1 - smooth(3.1, 3.8, t)),
    eyes: EYES_CLOSED * smooth(0.5, 1.2, t) * (1 - smooth(3.1, 3.8, t)),
  }),
  pose: (t) => {
    const raise = smooth(RAISE_START, RAISE_END, t) * (1 - smooth(LOWER_START, LOWER_END, t))
    const weight = smooth(0, FADE_IN_END, t) * (1 - smooth(FADE_OUT_START, DURATION, t))
    const breath = smooth(RAISE_START + 0.4, RAISE_END + 0.5, t) * (1 - smooth(LOWER_START - 0.3, LOWER_END - 0.2, t))
    const sway = Math.sin((2 * Math.PI * t) / 2.8) * 0.015
    return {
      bones: {
        [VRMHumanBoneName.Head]: [HEAD_BACK_RAD * breath, 0, HEAD_TILT_RAD * breath + sway],
        [VRMHumanBoneName.Neck]: [HEAD_BACK_RAD * 0.4 * breath, 0, 0],
        [VRMHumanBoneName.UpperChest]: [CHEST_BACK_RAD * breath, 0, 0],
        [VRMHumanBoneName.Chest]: [CHEST_BACK_RAD * 0.6 * breath, 0, sway],
        [VRMHumanBoneName.LeftShoulder]: [0, 0, SHOULDER_LIFT_RAD * breath],
        [VRMHumanBoneName.RightShoulder]: [0, 0, -SHOULDER_LIFT_RAD * breath],
      },
      right: {
        upper: mix(DOWN_UPPER, COVER_UPPER, raise),
        lower: mix(mix(DOWN_LOWER, RAISE_VIA_LOWER, raise), mix(RAISE_VIA_LOWER, COVER_LOWER, raise), raise),
        palm: mix(DOWN_PALM, COVER_PALM, raise),
        fingers: 0.12,
        weight,
      },
      left: { upper: STRETCH_UPPER, lower: STRETCH_LOWER, fingers: 0.75, weight: breath * 0.9 },
    }
  },
}

export default motion
