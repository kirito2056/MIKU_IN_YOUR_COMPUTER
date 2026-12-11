import { VRMHumanBoneName } from '@pixiv/three-vrm'
import type { ClipMotion } from '../build'

const DURATION = 3.6
const SHIFT_IN = [0.2, 1.0] as const
const SHIFT_OUT = [2.6, 3.4] as const
const HIPS_ROLL = 0.07
const SPINE_ROLL = -0.05
const CHEST_ROLL = -0.03
const HEAD_ROLL = 0.06
const KNEE_BEND = 0.24
const THIGH_FORWARD = 0.12
const FOOT_FLAT = 0.1

function smoothstep(from: number, to: number, t: number): number {
  const x = Math.min(1, Math.max(0, (t - from) / (to - from)))
  return x * x * (3 - 2 * x)
}

const motion: ClipMotion = {
  duration: DURATION,
  pose: (t) => {
    const w = smoothstep(SHIFT_IN[0], SHIFT_IN[1], t) * (1 - smoothstep(SHIFT_OUT[0], SHIFT_OUT[1], t))
    const settle = 0.015 * Math.sin((2 * Math.PI * t) / 1.8) * w
    return {
      bones: {
        [VRMHumanBoneName.Hips]: [0, 0, HIPS_ROLL * w],
        [VRMHumanBoneName.LeftUpperLeg]: [0, 0, -HIPS_ROLL * w],
        [VRMHumanBoneName.RightUpperLeg]: [-THIGH_FORWARD * w, 0, -HIPS_ROLL * w],
        [VRMHumanBoneName.RightLowerLeg]: [KNEE_BEND * w, 0, 0],
        [VRMHumanBoneName.RightFoot]: [-FOOT_FLAT * w, 0, 0],
        [VRMHumanBoneName.Spine]: [0, 0, SPINE_ROLL * w],
        [VRMHumanBoneName.Chest]: [settle, 0, CHEST_ROLL * w],
        [VRMHumanBoneName.Head]: [0, 0.04 * w, HEAD_ROLL * w],
      },
    }
  },
}

export default motion
