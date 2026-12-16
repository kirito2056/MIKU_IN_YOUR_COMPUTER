import { VRMHumanBoneName } from '@pixiv/three-vrm'
import type { ClipMotion } from '../build'

const DURATION = 5
const SWAY_PERIOD = 2.6
const SWAY_START = 0.5
const LEAN_FORWARD = 0.17
const SWAY_ROLL = 0.12
const SWAY_YAW = 0.06
const HIPS_ROLL = -0.03
const HEAD_TILT = 0.2
const RETURN_SEC = 0.6

function smooth(x: number): number {
  const c = Math.min(1, Math.max(0, x))
  return c * c * (3 - 2 * c)
}

const motion: ClipMotion = {
  duration: DURATION,
  pose: (t) => {
    const back = 1 - smooth((t - (DURATION - RETURN_SEC)) / RETURN_SEC)
    const settle = smooth(t / 0.9) * back
    const fadeOut = 1 - 0.5 * smooth((t - (DURATION - 0.7)) / 0.7)
    const amount = smooth((t - SWAY_START) / 0.8) * fadeOut * back
    const phase = (2 * Math.PI * (t - SWAY_START)) / SWAY_PERIOD
    const sway = Math.sin(phase) * amount
    const headSway = Math.sin(phase - 0.6) * amount
    const bob = Math.cos(2 * phase) * amount
    const lean = LEAN_FORWARD * settle
    return {
      bones: {
        [VRMHumanBoneName.Hips]: [0, 0, HIPS_ROLL * sway],
        [VRMHumanBoneName.LeftUpperLeg]: [0, 0, -HIPS_ROLL * sway],
        [VRMHumanBoneName.RightUpperLeg]: [0, 0, -HIPS_ROLL * sway],
        [VRMHumanBoneName.Spine]: [0.5 * lean, SWAY_YAW * sway, 0.5 * SWAY_ROLL * sway],
        [VRMHumanBoneName.Chest]: [0.3 * lean + 0.01 * bob, 0.5 * SWAY_YAW * sway, 0.5 * SWAY_ROLL * sway],
        [VRMHumanBoneName.UpperChest]: [0.2 * lean, 0, 0.3 * SWAY_ROLL * sway],
        [VRMHumanBoneName.Neck]: [-0.3 * lean, 0, 0.3 * HEAD_TILT * headSway],
        [VRMHumanBoneName.Head]: [-0.5 * lean + 0.02 * bob, -0.08 * headSway, HEAD_TILT * (0.35 * settle + 0.65 * headSway)],
        [VRMHumanBoneName.LeftShoulder]: [0, 0.12 * settle, 0],
        [VRMHumanBoneName.RightShoulder]: [0, -0.12 * settle, 0],
      },
      left: {
        upper: [0.14, -0.9, -0.38],
        lower: [-0.9, -0.38 + 0.03 * sway, -0.2],
        twist: 0,
        fingers: 0.45,
        weight: settle,
      },
      right: {
        upper: [-0.14, -0.9, -0.38],
        lower: [0.9, -0.34 - 0.03 * sway, -0.2],
        twist: 0,
        fingers: 0.45,
        weight: settle,
      },
    }
  },
}

export default motion
