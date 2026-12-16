import { useRef, type MutableRefObject } from 'react'
import { useFrame } from '@react-three/fiber'
import { VRMExpressionPresetName, VRMHumanBoneName, type VRM } from '@pixiv/three-vrm'
import * as THREE from 'three'
import { useAvatarStore } from '../stores/avatarStore'

export type GazeAvert = { weight: number; side: number; down: number }

type BoneEuler = [number, number, number]
type Vec = [number, number, number]
type Side = 'left' | 'right'
type ArmPose = { upper: Vec; lower: Vec; twist: number; fist: boolean }

type Frame = {
  head?: Partial<Record<VRMHumanBoneName, BoneEuler>>
  arms?: Partial<Record<Side, ArmPose>>
  gaze?: GazeAvert
  wink?: number
}

const ACTION_SEC: Record<string, number> = {
  끄덕: 1.3,
  갸웃: 2.2,
  고개숙임: 2.8,
  시선피하기: 2.6,
  손흔들기: 2.2,
  박수: 1.9,
  주먹: 1.7,
  윙크: 0.7,
  팔벌리기: 2.6,
}
const ATTACK_SEC = 0.3
const RELEASE_SEC = 0.45
const NOD_SEC = 0.55
const NOD_PITCH = 0.17
const TILT_ROLL = 0.22
const BOW_PITCH = 0.3
const AVERT_YAW = 0.22
const AVERT_SIDE = 1.1
const AVERT_DOWN = 0.45
const WAVE_SEC = 0.42
const WAVE_SWAY = 0.35
const CLAP_SEC = 0.36
const PUMP_SEC = 0.42
const HUG_SEC = 1.3
const HUG_SWAY = 0.12
const WINK_IN_SEC = 0.1
const WINK_OUT_SEC = 0.2
const FIST_CURL = 1.35
const THUMB_CURL = 0.7

const SURPRISED_EXPRESSION = 'Surprised'
const FACES: Record<string, { name: string; weight: number }> = {
  기쁨: { name: VRMExpressionPresetName.Relaxed, weight: 0.8 },
  화남: { name: VRMExpressionPresetName.Angry, weight: 0.5 },
  시무룩: { name: VRMExpressionPresetName.Sad, weight: 0.5 },
  놀람: { name: SURPRISED_EXPRESSION, weight: 0.45 },
  수줍음: { name: VRMExpressionPresetName.Relaxed, weight: 0.4 },
  다정: { name: VRMExpressionPresetName.Relaxed, weight: 0.4 },
}
const FACE_IN_SEC = 0.3
const FACE_OUT_SEC = 0.8
const FACE_START_GRACE_SEC = 3
const MOUTH_YIELD = 0.5
const MOUTH_RATE = 12

const FINGERS = ['Index', 'Middle', 'Ring', 'Little'] as const
const FINGER_JOINTS = [
  { name: 'Proximal', scale: 1 },
  { name: 'Intermediate', scale: 1.15 },
  { name: 'Distal', scale: 0.75 },
] as const

function envelope(t: number, duration: number) {
  const fadeIn = THREE.MathUtils.smoothstep(t / ATTACK_SEC, 0, 1)
  const fadeOut = THREE.MathUtils.smoothstep((duration - t) / RELEASE_SEC, 0, 1)
  return Math.min(fadeIn, fadeOut)
}

function mirror(v: Vec, side: Side): Vec {
  return side === 'left' ? v : [-v[0], v[1], v[2]]
}

function lerpVec(a: Vec, b: Vec, s: number): Vec {
  return [a[0] + (b[0] - a[0]) * s, a[1] + (b[1] - a[1]) * s, a[2] + (b[2] - a[2]) * s]
}

function actionFrame(action: string, t: number, sign: number): Frame {
  const duration = ACTION_SEC[action] ?? 0
  const w = envelope(t, duration)
  switch (action) {
    case '끄덕': {
      const nod = Math.sin((Math.PI * Math.min(t, 2 * NOD_SEC)) / NOD_SEC) ** 2
      return { head: { [VRMHumanBoneName.Head]: [NOD_PITCH * nod, 0, 0], [VRMHumanBoneName.Neck]: [0.35 * NOD_PITCH * nod, 0, 0] } }
    }
    case '갸웃':
      return {
        head: {
          [VRMHumanBoneName.Head]: [0, 0.06 * sign * w, TILT_ROLL * sign * w],
          [VRMHumanBoneName.Neck]: [0, 0, 0.35 * TILT_ROLL * sign * w],
        },
      }
    case '고개숙임':
      return {
        head: {
          [VRMHumanBoneName.Head]: [BOW_PITCH * w, 0, 0],
          [VRMHumanBoneName.Neck]: [0.4 * BOW_PITCH * w, 0, 0],
          [VRMHumanBoneName.Spine]: [0.15 * BOW_PITCH * w, 0, 0],
        },
        gaze: { weight: w, side: 0, down: AVERT_DOWN * 1.4 },
      }
    case '시선피하기':
      return {
        head: { [VRMHumanBoneName.Head]: [0.06 * w, AVERT_YAW * sign * w, 0.04 * sign * w] },
        gaze: { weight: w, side: sign * AVERT_SIDE, down: AVERT_DOWN },
      }
    case '손흔들기': {
      const sway = WAVE_SWAY * Math.sin((2 * Math.PI * t) / WAVE_SEC)
      return {
        arms: { right: { upper: [-0.8, -0.45, 0.25], lower: [-0.25 + sway, 1, 0.15], twist: Math.PI / 2, fist: false } },
        head: { [VRMHumanBoneName.Head]: [0, 0, 0.05 * w] },
      }
    }
    case '박수': {
      const open = 0.5 + 0.5 * Math.cos((2 * Math.PI * t) / CLAP_SEC)
      const pose = (side: Side): ArmPose => ({
        upper: mirror([0.1, -0.85, 0.5], side),
        lower: mirror(lerpVec([-0.74, 0.1, 0.66], [-0.3, 0.15, 0.95], open), side),
        twist: side === 'left' ? -Math.PI / 2 : Math.PI / 2,
        fist: false,
      })
      return { arms: { left: pose('left'), right: pose('right') } }
    }
    case '주먹': {
      const pump = 0.5 + 0.5 * Math.cos((2 * Math.PI * t) / PUMP_SEC)
      return {
        arms: {
          right: { upper: [-0.25, -0.9, 0.3], lower: lerpVec([-0.1, 0.55, 0.83], [-0.1, 0.92, 0.38], pump), twist: 0, fist: true },
        },
      }
    }
    case '팔벌리기': {
      const sway = HUG_SWAY * Math.sin((2 * Math.PI * t) / HUG_SEC)
      const pose = (side: Side): ArmPose => ({
        upper: mirror([0.75, -0.3 + sway, 0.6], side),
        lower: mirror([0.55 - sway, 0.05, 0.83], side),
        twist: side === 'left' ? -Math.PI / 3 : Math.PI / 3,
        fist: false,
      })
      return {
        arms: { left: pose('left'), right: pose('right') },
        head: { [VRMHumanBoneName.Head]: [-0.05 * w, 0, 0.06 * sign * w] },
      }
    }
    case '윙크': {
      const close = Math.min(
        THREE.MathUtils.smoothstep(t / WINK_IN_SEC, 0, 1),
        THREE.MathUtils.smoothstep((duration - t) / WINK_OUT_SEC, 0, 1),
      )
      return { wink: close }
    }
    default:
      return {}
  }
}

const REST_DIR: Record<Side, THREE.Vector3> = {
  left: new THREE.Vector3(1, 0, 0),
  right: new THREE.Vector3(-1, 0, 0),
}

const BONES: Record<Side, { upper: VRMHumanBoneName; lower: VRMHumanBoneName; hand: VRMHumanBoneName }> = {
  left: { upper: VRMHumanBoneName.LeftUpperArm, lower: VRMHumanBoneName.LeftLowerArm, hand: VRMHumanBoneName.LeftHand },
  right: { upper: VRMHumanBoneName.RightUpperArm, lower: VRMHumanBoneName.RightLowerArm, hand: VRMHumanBoneName.RightHand },
}

function toModel(q: THREE.Quaternion, vrm0: boolean) {
  if (vrm0) {
    q.x = -q.x
    q.z = -q.z
  }
  return q
}

const LEG_BONES = [
  VRMHumanBoneName.Hips,
  VRMHumanBoneName.LeftUpperLeg,
  VRMHumanBoneName.LeftLowerLeg,
  VRMHumanBoneName.LeftFoot,
  VRMHumanBoneName.RightUpperLeg,
  VRMHumanBoneName.RightLowerLeg,
  VRMHumanBoneName.RightFoot,
]

export function useReaction(
  vrm: VRM | null,
  gaze: MutableRefObject<GazeAvert>,
  seated: MutableRefObject<boolean>,
) {
  const seenId = useRef(0)
  const action = useRef<{ name: string; started: number; sign: number } | null>(null)
  const clock = useRef(0)
  const face = useRef<{ emotion: string; started: number; spoke: boolean } | null>(null)
  const faceWeight = useRef(0)
  const facePreset = useRef<string | null>(null)
  const fadingFaces = useRef(new Map<string, { value: number; rate: number }>())
  const mouth = useRef(0)
  const temp = useRef({
    euler: new THREE.Euler(),
    delta: new THREE.Quaternion(),
    target: new THREE.Quaternion(),
    upper: new THREE.Quaternion(),
    lower: new THREE.Quaternion(),
    twist: new THREE.Quaternion(),
    dir: new THREE.Vector3(),
  })

  useFrame((_, delta) => {
    clock.current += delta
    const now = clock.current
    const { reaction, isSpeaking, lipSync } = useAvatarStore.getState()
    if (reaction && reaction.id !== seenId.current) {
      seenId.current = reaction.id
      const name = reaction.action === '없음' && reaction.emotion === '수줍음' ? '시선피하기' : reaction.action
      action.current = name in ACTION_SEC ? { name, started: now, sign: Math.random() < 0.5 ? -1 : 1 } : null
      face.current = { emotion: reaction.emotion, started: now, spoke: false }
    }

    let frame: Frame = {}
    let t = 0
    let w = 0
    const running = action.current
    if (running) {
      t = now - running.started
      if (t >= ACTION_SEC[running.name]) action.current = null
      else {
        frame = actionFrame(running.name, t, running.sign)
        w = envelope(t, ACTION_SEC[running.name])
      }
    }
    gaze.current = frame.gaze ?? { weight: 0, side: 0, down: 0 }

    const em = vrm?.expressionManager
    if (em) {
      const current = face.current
      if (current && isSpeaking) current.spoke = true
      const active =
        current !== null &&
        (isSpeaking || (!current.spoke && now - current.started < FACE_START_GRACE_SEC))
      const target = active && current ? FACES[current.emotion] : undefined
      if (target && facePreset.current !== target.name) {
        if (facePreset.current && faceWeight.current > 0) {
          fadingFaces.current.set(facePreset.current, {
            value: faceWeight.current,
            rate: faceWeight.current / FACE_IN_SEC,
          })
        }
        facePreset.current = target.name
        faceWeight.current = fadingFaces.current.get(target.name)?.value ?? 0
        fadingFaces.current.delete(target.name)
      }
      const goal = target ? target.weight : 0
      const step = delta * (goal > faceWeight.current ? goal / FACE_IN_SEC : 1 / FACE_OUT_SEC)
      faceWeight.current = goal > faceWeight.current
        ? Math.min(goal, faceWeight.current + step)
        : Math.max(goal, faceWeight.current - step)
      const open = isSpeaking ? Math.max(lipSync.aa, lipSync.ih, lipSync.ou, lipSync.ee, lipSync.oh) : 0
      mouth.current += (open - mouth.current) * (1 - Math.exp(-delta * MOUTH_RATE))
      for (const [name, fading] of fadingFaces.current) {
        fading.value = Math.max(0, fading.value - fading.rate * delta)
        em.setValue(name, fading.value * (1 - MOUTH_YIELD * mouth.current))
        if (fading.value === 0) fadingFaces.current.delete(name)
      }
      if (facePreset.current) {
        em.setValue(facePreset.current, faceWeight.current * (1 - MOUTH_YIELD * mouth.current))
        if (faceWeight.current === 0 && !target) facePreset.current = null
      }
      const wink = frame.wink ?? 0
      em.setValue(VRMExpressionPresetName.BlinkLeft, running && running.sign < 0 ? wink : 0)
      em.setValue(VRMExpressionPresetName.BlinkRight, running && running.sign > 0 ? wink : 0)
    }

    const humanoid = vrm?.humanoid
    if (!humanoid || !running) return
    const vrm0 = vrm.meta.metaVersion === '0'
    const { euler, delta: deltaQuat, target, upper, lower, twist, dir } = temp.current

    if (frame.arms && !seated.current) {
      for (const name of LEG_BONES) humanoid.getNormalizedBoneNode(name)?.quaternion.slerp(deltaQuat.identity(), w)
    }

    for (const [name, e] of Object.entries(frame.head ?? {}) as [VRMHumanBoneName, BoneEuler][]) {
      const node = humanoid.getNormalizedBoneNode(name)
      if (!node) continue
      node.quaternion.multiply(toModel(deltaQuat.setFromEuler(euler.set(e[0], e[1], e[2])), vrm0))
    }

    for (const [side, pose] of Object.entries(frame.arms ?? {}) as [Side, ArmPose][]) {
      const bones = BONES[side]
      const rest = REST_DIR[side]
      upper.setFromUnitVectors(rest, dir.set(...pose.upper).normalize())
      lower.setFromUnitVectors(rest, dir.set(...pose.lower).normalize())
      lower.multiply(twist.setFromAxisAngle(rest, pose.twist))
      const lowerLocal = target.copy(upper).invert().multiply(lower)
      const upperNode = humanoid.getNormalizedBoneNode(bones.upper)
      const lowerNode = humanoid.getNormalizedBoneNode(bones.lower)
      const handNode = humanoid.getNormalizedBoneNode(bones.hand)
      lowerNode?.quaternion.slerp(toModel(lowerLocal, vrm0), w)
      upperNode?.quaternion.slerp(toModel(upper, vrm0), w)
      handNode?.quaternion.slerp(deltaQuat.identity(), w)
      const sign = side === 'left' ? -1 : 1
      for (const finger of FINGERS) {
        for (const joint of FINGER_JOINTS) {
          const node = humanoid.getNormalizedBoneNode(`${side}${finger}${joint.name}` as VRMHumanBoneName)
          if (!node) continue
          const curl = pose.fist ? sign * FIST_CURL * joint.scale : 0
          node.quaternion.slerp(toModel(deltaQuat.setFromEuler(euler.set(0, 0, curl)), vrm0), w)
        }
      }
      for (const joint of ['Proximal', 'Distal'] as const) {
        const node = humanoid.getNormalizedBoneNode(`${side}Thumb${joint}` as VRMHumanBoneName)
        if (!node) continue
        const curl = pose.fist ? sign * THUMB_CURL : 0
        node.quaternion.slerp(toModel(deltaQuat.setFromEuler(euler.set(0, 0, curl)), vrm0), w)
      }
    }
  })
}
