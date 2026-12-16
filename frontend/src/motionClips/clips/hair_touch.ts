import { VRMHumanBoneName } from '@pixiv/three-vrm'
import type { ClipMotion, Vec } from '../build'

const DURATION = 4.8
const REACH_START = 0.2
const REACH_END = 1.2
const STROKE_ONE_END = 2.2
const RETURN_END = 2.8
const STROKE_TWO_END = 3.8
const LOWER_END = 4.6
const FADE_IN_END = 0.6
const FADE_OUT_START = 4.1
const RETURN_DEPTH = 0.85
const HEAD_TILT_RAD = 0.14
const HEAD_TURN_RAD = 0.12
const HEAD_NOD_RAD = 0.07
const DOWN_UPPER: Vec = [0.3, -0.95, 0.05]
const DOWN_LOWER: Vec = [0.15, -0.9, 0.4]
const VIA_LOWER: Vec = [0.8, 0, 0.35]
const TOP_UPPER: Vec = [0.2, -0.06, 0.12]
const TOP_LOWER: Vec = [-0.08, 0.22, -0.08]
const BOTTOM_UPPER: Vec = [0.1, -0.23, 0.05]
const BOTTOM_LOWER: Vec = [0.08, 0.14, -0.05]
const TOP_TWIST_RAD = 1.6
const BOTTOM_TWIST_RAD = 1.6
const GRIP = { thumb: 0.35, index: 0.2, middle: 0.28, ring: 0.34, little: 0.4 }

const smooth = (a: number, b: number, t: number) => {
  const x = Math.min(1, Math.max(0, (t - a) / (b - a)))
  return x * x * (3 - 2 * x)
}
const unit = (v: Vec): Vec => {
  const length = Math.hypot(v[0], v[1], v[2])
  return [v[0] / length, v[1] / length, v[2] / length]
}
const mix = (a: Vec, b: Vec, k: number): Vec => [a[0] + (b[0] - a[0]) * k, a[1] + (b[1] - a[1]) * k, a[2] + (b[2] - a[2]) * k]
const arc = (a: Vec, via: Vec, b: Vec, k: number): Vec => mix(mix(a, via, k), mix(via, b, k), k)

const motion: ClipMotion = {
  duration: DURATION,
  hairPull: (t) => smooth(REACH_END - 0.3, REACH_END + 0.1, t) * (1 - smooth(STROKE_TWO_END - 0.1, STROKE_TWO_END + 0.3, t)),
  pose: (t) => {
    const reach = smooth(REACH_START, REACH_END, t)
    const lowering = smooth(STROKE_TWO_END, LOWER_END, t)
    const engaged = reach * (1 - lowering)
    const weight = smooth(0, FADE_IN_END, t) * (1 - smooth(FADE_OUT_START, DURATION, t))
    const stroke =
      smooth(REACH_END, STROKE_ONE_END, t) -
      RETURN_DEPTH * smooth(STROKE_ONE_END, RETURN_END, t) +
      RETURN_DEPTH * smooth(RETURN_END, STROKE_TWO_END, t)
    const upper = mix(unit(TOP_UPPER), unit(BOTTOM_UPPER), stroke)
    const lower = mix(unit(TOP_LOWER), unit(BOTTOM_LOWER), stroke)
    const down = 0.4 + 0.6 * stroke
    return {
      bones: {
        [VRMHumanBoneName.Head]: [HEAD_NOD_RAD * engaged * down, HEAD_TURN_RAD * engaged, HEAD_TILT_RAD * engaged * down],
        [VRMHumanBoneName.Neck]: [0, HEAD_TURN_RAD * 0.4 * engaged, HEAD_TILT_RAD * 0.4 * engaged],
        [VRMHumanBoneName.Chest]: [0, 0.04 * engaged, 0.03 * engaged],
        [VRMHumanBoneName.LeftShoulder]: [0, 0, 0.1 * engaged * (1 - stroke)],
      },
      left: {
        upper: mix(mix(unit(DOWN_UPPER), upper, reach), unit(DOWN_UPPER), lowering),
        lower: lowering > 0 ? arc(lower, VIA_LOWER, unit(DOWN_LOWER), lowering) : arc(unit(DOWN_LOWER), VIA_LOWER, lower, reach),
        twist: (TOP_TWIST_RAD + (BOTTOM_TWIST_RAD - TOP_TWIST_RAD) * stroke) * engaged,
        fingers: GRIP,
        weight,
      },
    }
  },
}

export default motion
