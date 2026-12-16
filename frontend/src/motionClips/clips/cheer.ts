import { VRMHumanBoneName } from '@pixiv/three-vrm'
import type { ClipMotion, Vec } from '../build'

const DURATION = 2.6
const LAUNCH_START = 0.3
const LAUNCH_END = 0.62
const BOUNCE_START = 0.62
const BOUNCE_PERIOD = 0.46
const BOUNCE_COUNT = 3
const BOUNCE_END = BOUNCE_START + BOUNCE_PERIOD * BOUNCE_COUNT
const SETTLE_END = DURATION
const END_WEIGHT = 0.45
const SHRUG_RAD = 0.2
const RETURN_SEC = 0.6

const PALM_TWIST = 1.4
const DOWN_UPPER: Vec = [0.75, -0.6, 0.25]
const DOWN_LOWER: Vec = [0.55, 0.45, 0.7]

const TUCK_UPPER: Vec = [0.45, -0.75, 0.3]
const TUCK_LOWER: Vec = [0.15, 0.75, 0.6]
const V_UPPER: Vec = [0.6, 0.8, 0.06]
const V_LOWER: Vec = [0.5, 0.86, 0.1]
const PUMP_UPPER: Vec = [0.8, 0.55, 0.12]
const PUMP_LOWER: Vec = [0.2, 0.95, 0.2]

function smooth(a: number, b: number, t: number): number {
  const x = Math.min(1, Math.max(0, (t - a) / (b - a)))
  return x * x * (3 - 2 * x)
}

function mix(a: Vec, b: Vec, k: number): Vec {
  return [a[0] + (b[0] - a[0]) * k, a[1] + (b[1] - a[1]) * k, a[2] + (b[2] - a[2]) * k]
}

function mirror(v: Vec): Vec {
  return [-v[0], v[1], v[2]]
}

function dip(t: number): number {
  if (t < BOUNCE_START || t > BOUNCE_END) return 0
  const phase = ((t - BOUNCE_START) / BOUNCE_PERIOD) % 1
  const fade = 1 - 0.25 * Math.floor((t - BOUNCE_START) / BOUNCE_PERIOD)
  return Math.pow(Math.sin(Math.PI * phase), 2) * fade
}

function arm(t: number): { upper: Vec; lower: Vec } {
  const launch = smooth(LAUNCH_START, LAUNCH_END, t)
  const d = dip(t)
  const down = smooth(BOUNCE_END, SETTLE_END - 0.15, t)
  return {
    upper: mix(mix(mix(TUCK_UPPER, V_UPPER, launch), PUMP_UPPER, d * 0.85), DOWN_UPPER, down),
    lower: mix(mix(mix(TUCK_LOWER, V_LOWER, launch), PUMP_LOWER, d * 0.85), DOWN_LOWER, down),
  }
}

const motion: ClipMotion = {
  duration: DURATION,
  pose: (t) => {
    const crouch = smooth(0, LAUNCH_START, t) * (1 - smooth(LAUNCH_START, LAUNCH_END - 0.08, t))
    const launch = smooth(LAUNCH_START, LAUNCH_END, t)
    const d = dip(t)
    const dLate = dip(t - 0.05)
    const settle = smooth(BOUNCE_END + 0.1, SETTLE_END, t)
    const sway = Math.sin(((t - BOUNCE_START) / (BOUNCE_PERIOD * 2)) * 2 * Math.PI) * launch * (1 - settle)
    const weight = (1 - (1 - END_WEIGHT) * settle) * smooth(0, LAUNCH_START, t) * (1 - smooth(DURATION - RETURN_SEC, DURATION, t))
    const fold = crouch * 0.12 + d * 0.1 - launch * (1 - d) * 0.07 * (1 - settle)
    const shrug = (launch * (1 - d * 0.8) - crouch * 0.3) * SHRUG_RAD * (1 - settle)
    const fingers = 0.6 * (1 - launch) + 0.05 * launch
    const l = arm(t)
    const r = arm(t - 0.03)
    return {
      bones: {
        [VRMHumanBoneName.Spine]: [fold * 0.6, 0, sway * 0.03],
        [VRMHumanBoneName.Chest]: [fold * 0.7, 0, sway * 0.03],
        [VRMHumanBoneName.UpperChest]: [fold * 0.5, 0, 0],
        [VRMHumanBoneName.Neck]: [crouch * 0.1 - launch * 0.06 * (1 - settle), 0, sway * 0.03],
        [VRMHumanBoneName.Head]: [crouch * 0.15 + dLate * 0.14 - launch * 0.12 * (1 - settle), 0, sway * 0.07],
        [VRMHumanBoneName.LeftShoulder]: [0, 0, shrug],
        [VRMHumanBoneName.RightShoulder]: [0, 0, -shrug],
      },
      left: { upper: l.upper, lower: l.lower, twist: PALM_TWIST * launch, fingers, weight },
      right: { upper: mirror(r.upper), lower: mirror(r.lower), twist: -PALM_TWIST * launch, fingers, weight },
    }
  },
}

export default motion
