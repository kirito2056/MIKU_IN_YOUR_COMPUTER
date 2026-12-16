import { VRMHumanBoneName, type VRM } from '@pixiv/three-vrm'
import * as THREE from 'three'
import { ARM_DOWN_RAD, ARM_FORWARD_RAD, ELBOW_BEND_RAD, FINGERS, FINGER_JOINTS, THUMB_REST_CURL } from './rest'

export type Vec = [number, number, number]
export type Side = 'left' | 'right'
export type FingerCurl = { thumb?: number; thumbFold?: number; index?: number; middle?: number; ring?: number; little?: number }
export type ArmPose = {
  upper: Vec
  lower: Vec
  twist?: number
  palm?: Vec
  wrist?: Vec
  fingers?: number | FingerCurl
  weight?: number
}
export type ClipPose = {
  bones?: Partial<Record<VRMHumanBoneName, Vec>>
  left?: ArmPose
  right?: ArmPose
}
export type ClipMotion = {
  duration: number
  pose: (t: number) => ClipPose
  hairPull?: (t: number) => number
  face?: (t: number) => { mouth?: number; eyes?: number; anger?: number }
}

const SAMPLE_FPS = 30
const FIST_CURL = 1.35
const THUMB_FIST_CURL = 0.7
const THUMB_FOLD = [
  { name: 'Metacarpal', x: 0.8, y: -0.5 },
  { name: 'Proximal', x: 0, y: -0.8 },
  { name: 'Distal', x: 0, y: -0.8 },
] as const
const SIDES: Side[] = ['left', 'right']
const BODY_BONES = [
  VRMHumanBoneName.Hips,
  VRMHumanBoneName.Spine,
  VRMHumanBoneName.Chest,
  VRMHumanBoneName.UpperChest,
  VRMHumanBoneName.Neck,
  VRMHumanBoneName.Head,
  VRMHumanBoneName.LeftShoulder,
  VRMHumanBoneName.RightShoulder,
  VRMHumanBoneName.LeftUpperLeg,
  VRMHumanBoneName.RightUpperLeg,
  VRMHumanBoneName.LeftLowerLeg,
  VRMHumanBoneName.RightLowerLeg,
  VRMHumanBoneName.LeftFoot,
  VRMHumanBoneName.RightFoot,
]
const REST_DIR: Record<Side, THREE.Vector3> = {
  left: new THREE.Vector3(1, 0, 0),
  right: new THREE.Vector3(-1, 0, 0),
}

const modules = import.meta.glob<{ default: ClipMotion }>('./clips/*.ts', { eager: true })
export const CLIP_MOTIONS: Record<string, ClipMotion> = Object.fromEntries(
  Object.entries(modules).map(([path, module]) => [path.replace(/^.*\/([^/]+)\.ts$/, '$1'), module.default]),
)

function armBones(side: Side) {
  const cap = side === 'left' ? 'Left' : 'Right'
  return {
    upper: `${side}UpperArm` as VRMHumanBoneName,
    lower: `${side}LowerArm` as VRMHumanBoneName,
    hand: `${side}Hand` as VRMHumanBoneName,
    cap,
  }
}

function fingerCurl(fingers: ArmPose['fingers'], name: keyof FingerCurl): number | undefined {
  return typeof fingers === 'number' ? (name === 'thumbFold' ? undefined : fingers) : fingers?.[name]
}

function palmQuaternion(side: Side, forearm: THREE.Vector3, palm: Vec): THREE.Quaternion {
  const out = forearm.clone().multiplyScalar(side === 'left' ? 1 : -1)
  const up = new THREE.Vector3(...palm).negate().addScaledVector(forearm, new THREE.Vector3(...palm).dot(forearm)).normalize()
  return new THREE.Quaternion().setFromRotationMatrix(
    new THREE.Matrix4().makeBasis(out, up, new THREE.Vector3().crossVectors(out, up)),
  )
}

function poseQuaternions(pose: ClipPose): Map<VRMHumanBoneName, THREE.Quaternion> {
  const out = new Map<VRMHumanBoneName, THREE.Quaternion>()
  const euler = new THREE.Euler()
  const fromEuler = (v: Vec, order: THREE.EulerOrder = 'XYZ') =>
    new THREE.Quaternion().setFromEuler(euler.set(v[0], v[1], v[2], order))

  for (const name of BODY_BONES) {
    const order = name === VRMHumanBoneName.Neck || name === VRMHumanBoneName.Head ? 'YXZ' : 'XYZ'
    out.set(name, fromEuler(pose.bones?.[name] ?? [0, 0, 0], order))
  }

  for (const side of SIDES) {
    const sign = side === 'left' ? -1 : 1
    const bones = armBones(side)
    const arm = pose[side]
    const weight = arm ? THREE.MathUtils.clamp(arm.weight ?? 1, 0, 1) : 0
    const upper = fromEuler([-ARM_FORWARD_RAD, 0, sign * ARM_DOWN_RAD])
    const lower = fromEuler([0, sign * ELBOW_BEND_RAD, 0])
    const hand = new THREE.Quaternion()
    if (arm && weight > 0) {
      const rest = REST_DIR[side]
      const upperGoal = new THREE.Quaternion().setFromUnitVectors(rest, new THREE.Vector3(...arm.upper).normalize())
      const forearm = new THREE.Vector3(...arm.lower).normalize()
      const lowerGoal = arm.palm
        ? palmQuaternion(side, forearm, arm.palm)
        : new THREE.Quaternion()
            .setFromUnitVectors(rest, forearm)
            .multiply(new THREE.Quaternion().setFromAxisAngle(rest, arm.twist ?? 0))
      lower.slerp(upperGoal.clone().invert().multiply(lowerGoal), weight)
      upper.slerp(upperGoal, weight)
      hand.slerp(fromEuler(arm.wrist ?? [0, 0, 0]), weight)
    }
    out.set(bones.upper, upper)
    out.set(bones.lower, lower)
    out.set(bones.hand, hand)

    for (const finger of FINGERS) {
      const goal = fingerCurl(arm?.fingers, finger.name.toLowerCase() as keyof FingerCurl)
      for (const joint of FINGER_JOINTS) {
        const rest = finger.curl * joint.scale
        const curl = goal === undefined ? rest : THREE.MathUtils.lerp(rest, goal * FIST_CURL * joint.scale, weight)
        out.set(`${side}${finger.name}${joint.name}` as VRMHumanBoneName, fromEuler([0, 0, sign * curl]))
      }
    }
    const thumbGoal = fingerCurl(arm?.fingers, 'thumb')
    const thumb =
      thumbGoal === undefined ? THUMB_REST_CURL : THREE.MathUtils.lerp(THUMB_REST_CURL, thumbGoal * THUMB_FIST_CURL, weight)
    for (const joint of ['Proximal', 'Distal'] as const) {
      out.set(`${side}Thumb${joint}` as VRMHumanBoneName, fromEuler([0, 0, sign * thumb]))
    }
    const thumbFold = fingerCurl(arm?.fingers, 'thumbFold')
    if (thumbFold !== undefined) {
      for (const joint of THUMB_FOLD) {
        const name = `${side}Thumb${joint.name}` as VRMHumanBoneName
        const folded = fromEuler([joint.x, sign * joint.y, 0])
        out.set(name, (out.get(name) ?? new THREE.Quaternion()).slerp(folded, thumbFold * weight))
      }
    }
  }
  return out
}

export function buildMotionClip(name: string, motion: ClipMotion, vrm: VRM): THREE.AnimationClip {
  const vrm0 = vrm.meta.metaVersion === '0'
  const frames = Math.max(2, Math.ceil(motion.duration * SAMPLE_FPS) + 1)
  const times = Array.from({ length: frames }, (_, i) => (motion.duration * i) / (frames - 1))
  const values = new Map<VRMHumanBoneName, number[]>()

  for (const time of times) {
    for (const [bone, q] of poseQuaternions(motion.pose(time))) {
      const list = values.get(bone) ?? []
      if (!values.has(bone)) values.set(bone, list)
      list.push(vrm0 ? -q.x : q.x, q.y, vrm0 ? -q.z : q.z, q.w)
    }
  }

  const tracks: THREE.KeyframeTrack[] = []
  for (const [bone, list] of values) {
    const node = vrm.humanoid.getNormalizedBoneNode(bone)
    if (node) tracks.push(new THREE.QuaternionKeyframeTrack(`${node.name}.quaternion`, times, list))
  }
  return new THREE.AnimationClip(name, motion.duration, tracks)
}
