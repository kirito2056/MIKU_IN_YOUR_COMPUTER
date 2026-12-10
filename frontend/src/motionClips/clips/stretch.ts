import { VRMHumanBoneName } from '@pixiv/three-vrm'
import type { ClipMotion, Vec } from '../build'

type Key = [number, Vec]

const DURATION = 4.8
const RAISE_START = 0.2
const RAISE_MID = 0.85
const RAISE_END = 1.5
const DROP_START = 3.7
const DROP_MID = 4.25
const DROP_END = 4.8
const LEAN_RAD = 0.17
const ARCH_RAD = 0.1
const SHRUG_RAD = 0.22
const OPEN_HAND = 0.12
const REST_HAND = 0.35

const UPPER_KEYS: Key[] = [
  [RAISE_START, [0.3, -0.92, 0.12]],
  [RAISE_MID, [0.92, 0.1, 0.4]],
  [RAISE_END, [0.52, 1, 0.2]],
  [DROP_START, [0.52, 1, 0.12]],
  [DROP_MID, [0.98, 0.15, 0.05]],
  [DROP_END, [0.4, -0.9, 0.1]],
]
const LOWER_KEYS: Key[] = [
  [RAISE_START, [0.2, -0.9, 0.35]],
  [RAISE_MID, [0.55, 0.6, 0.55]],
  [RAISE_END, [-0.68, 0.76, 0.1]],
  [DROP_START, [-0.68, 0.76, 0.02]],
  [DROP_MID, [0.85, -0.3, 0.25]],
  [DROP_END, [0.3, -0.92, 0.2]],
]

function smooth(a: number, b: number, t: number): number {
  const x = Math.min(1, Math.max(0, (t - a) / (b - a)))
  return x * x * (3 - 2 * x)
}

function track(keys: Key[], t: number): Vec {
  if (t <= keys[0][0]) return keys[0][1]
  for (let i = 1; i < keys.length; i++) {
    const [t1, b] = keys[i]
    if (t > t1) continue
    const [t0, a] = keys[i - 1]
    const k = smooth(t0, t1, t)
    return [a[0] + (b[0] - a[0]) * k, a[1] + (b[1] - a[1]) * k, a[2] + (b[2] - a[2]) * k]
  }
  return keys[keys.length - 1][1]
}

function mirror(v: Vec): Vec {
  return [-v[0], v[1], v[2]]
}

const motion: ClipMotion = {
  duration: DURATION,
  pose: (t) => {
    const up = smooth(RAISE_MID, RAISE_END, t) * (1 - smooth(DROP_START, DROP_MID, t))
    const lean = Math.sin(((t - 1.5) / 2.2) * 2 * Math.PI) * smooth(1.4, 1.9, t) * (1 - smooth(3.3, 3.8, t))
    const arch = up * (0.45 + 0.55 * smooth(2.9, 3.6, t)) * (1 - smooth(3.7, 4.3, t))
    const reach = up * (0.8 + 0.2 * Math.sin(t * 2.4))
    const sigh = smooth(DROP_MID, DROP_END, t)
    const fingers = REST_HAND + (OPEN_HAND - REST_HAND) * up
    const upperL = track(UPPER_KEYS, t)
    const lowerL = track(LOWER_KEYS, t)
    const upperR = mirror(track(UPPER_KEYS, t - 0.07))
    const lowerR = mirror(track(LOWER_KEYS, t - 0.07))
    const z = lean * LEAN_RAD
    return {
      bones: {
        [VRMHumanBoneName.Spine]: [-arch * ARCH_RAD * 0.5 + sigh * 0.04, 0, z * 0.5],
        [VRMHumanBoneName.Chest]: [-arch * ARCH_RAD * 0.6, 0, z * 0.6],
        [VRMHumanBoneName.UpperChest]: [-arch * ARCH_RAD * 0.5, 0, z * 0.4],
        [VRMHumanBoneName.Neck]: [-arch * 0.12 + sigh * 0.05, 0, z * 0.3],
        [VRMHumanBoneName.Head]: [-arch * 0.18 + sigh * 0.08, z * 0.6, z * 0.5],
        [VRMHumanBoneName.LeftShoulder]: [0, 0, reach * SHRUG_RAD],
        [VRMHumanBoneName.RightShoulder]: [0, 0, -reach * SHRUG_RAD],
      },
      left: { upper: upperL, lower: [lowerL[0], lowerL[1], lowerL[2] + 0.06 * up], twist: 0, fingers },
      right: { upper: upperR, lower: [lowerR[0], lowerR[1], lowerR[2] - 0.06 * up], twist: 0, fingers },
    }
  },
}

export default motion
