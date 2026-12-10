import { VRMHumanBoneName } from '@pixiv/three-vrm'
import type { ClipMotion } from '../build'

const DURATION = 5
const FIRST_SIDE = 1
const SECOND_SIDE = -0.85
const HEAD_YAW = 0.5
const NECK_YAW = 0.2
const CHEST_YAW = 0.14
const SPINE_YAW = 0.1
const HIPS_YAW = 0.04
const HEAD_LAG = 0.12
const BODY_LAG = 0.1
const TURN_KEYS: [number, number][] = [
  [0.25, 0],
  [1.3, FIRST_SIDE],
  [1.85, FIRST_SIDE * 0.94],
  [3.3, SECOND_SIDE],
  [3.8, SECOND_SIDE * 0.94],
  [4.85, 0],
]

function smooth(x: number): number {
  const c = Math.min(1, Math.max(0, x))
  return c * c * (3 - 2 * c)
}

function turn(t: number): number {
  if (t <= TURN_KEYS[0][0]) return TURN_KEYS[0][1]
  for (let i = 1; i < TURN_KEYS.length; i++) {
    const [t0, v0] = TURN_KEYS[i - 1]
    const [t1, v1] = TURN_KEYS[i]
    if (t <= t1) return v0 + (v1 - v0) * smooth((t - t0) / (t1 - t0))
  }
  return TURN_KEYS[TURN_KEYS.length - 1][1]
}

const motion: ClipMotion = {
  duration: DURATION,
  pose: (t) => {
    const head = turn(t + HEAD_LAG)
    const mid = turn(t)
    const body = turn(t - BODY_LAG)
    const lift = Math.abs(head)
    const breathe = Math.sin((2 * Math.PI * t) / DURATION)
    return {
      bones: {
        [VRMHumanBoneName.Head]: [-0.07 * lift, HEAD_YAW * head, -0.06 * head],
        [VRMHumanBoneName.Neck]: [-0.03 * lift, NECK_YAW * mid, -0.03 * mid],
        [VRMHumanBoneName.UpperChest]: [0, CHEST_YAW * mid, 0.015 * mid],
        [VRMHumanBoneName.Chest]: [-0.02 * lift, CHEST_YAW * body, 0.02 * body],
        [VRMHumanBoneName.Spine]: [0.01 * breathe, SPINE_YAW * body, 0.02 * body],
        [VRMHumanBoneName.Hips]: [0, HIPS_YAW * body, 0],
        [VRMHumanBoneName.LeftUpperLeg]: [0, -HIPS_YAW * body, 0],
        [VRMHumanBoneName.RightUpperLeg]: [0, -HIPS_YAW * body, 0],
        [VRMHumanBoneName.LeftShoulder]: [0, 0.05 * body, 0.03 * Math.max(0, -body)],
        [VRMHumanBoneName.RightShoulder]: [0, 0.05 * body, -0.03 * Math.max(0, body)],
      },
    }
  },
}

export default motion
