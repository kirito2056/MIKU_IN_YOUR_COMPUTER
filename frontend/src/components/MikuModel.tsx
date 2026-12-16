import { useRef, useEffect, useState } from 'react'
import { useFrame, useLoader, useThree } from '@react-three/fiber'
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js'
import {
  VRMLoaderPlugin,
  VRMExpressionPresetName,
  VRMHumanBoneList,
  VRMHumanBoneName,
  VRMLookAtBoneApplier,
} from '@pixiv/three-vrm'
import {
  VRMAnimationLoaderPlugin,
  VRMLookAtQuaternionProxy,
  createVRMAnimationClip,
  type VRMAnimation,
} from '@pixiv/three-vrm-animation'
import type { VRM } from '@pixiv/three-vrm'
import * as THREE from 'three'
import { useAvatarStore } from '../stores/avatarStore'
import { MOTIONS, pickMotion, type MotionGroup } from '../motions'
import { CLIP_MOTIONS, buildMotionClip } from '../motionClips/build'
import { ARM_DOWN_RAD, ARM_FORWARD_RAD, ELBOW_BEND_RAD, FINGERS, FINGER_JOINTS, THUMB_REST_CURL } from '../motionClips/rest'
import { useHairPull } from './hairPull'
import { useTailBehindWindow } from './tailBehindWindow'
import { useMotionFace } from './motionFace'
import { useReaction, type GazeAvert } from './reactionLayer'

const ASSET_BASE = import.meta.env.BASE_URL
const VRM_PATH = `${ASSET_BASE}models/miku_v1.vrm`
const VRMA_ENABLED = true
const CROSSFADE_SEC = 0.5
const BLEND_SEC = 0.8
const REST_MIN_SEC = 8
const REST_MAX_SEC = 20
const TALK_SWAY_RATE = 3
const GREETING_ACTION = '손흔들기'
const GREETING_EMOTION = '기쁨'
const LOOK_AT_PROXY_NAME = 'lookAtQuaternionProxy'
const LOOK_PLANE_Z = 0.6
const CURSOR_HOLD_SEC = 2
const LOOK_FOLLOW_RATE = 8
const HEAD_FOLLOW_RATIO = 0.3
const HEAD_FOLLOW_RATE = 3
const HEAD_MAX_YAW_RAD = THREE.MathUtils.degToRad(15)
const HEAD_MAX_PITCH_RAD = THREE.MathUtils.degToRad(10)
const LID_DOWN_START_DEG = 5
const LID_DOWN_FULL_DEG = 45
const LID_DOWN_MAX = 0.3
const SACCADE_MIN_SEC = 1
const SACCADE_MAX_SEC = 3
const SACCADE_MIN_DEG = 2
const SACCADE_MAX_DEG = 3
const SACCADE_RATE = 40
const GLANCE_MIN_SEC = 1.5
const GLANCE_MAX_SEC = 2.5
const GLANCE_GAP_MIN_SEC = 10
const GLANCE_GAP_MAX_SEC = 25
const GLANCE_FRONT_Z = 0.25
const GLANCE_SPREAD_X = 0.15
const MAX_MOTION_LOAD_FAILURES = 3
const DOZE_IN_SEC = 2.5
const DOZE_OUT_SEC = 0.6
const DOZE_LID = 0.85
const DOZE_HEAD_PITCH = 0.2
const DOZE_NOD_PITCH = 0.14
const DOZE_NOD_SEC = 5
const DOZE_NOD_DROP = 0.85
const DOZE_NECK_PITCH = 0.12
const DOZE_SPINE_PITCH = 0.05
const SIT_BLEND_SEC = 0.4
const SIT_THIGH_RAD = THREE.MathUtils.degToRad(88)
const SIT_KNEE_RAD = THREE.MathUtils.degToRad(86)
const SIT_SWING_RAD = 0.3
const SIT_SWING_SEC = 1.8
const SIT_YAW_RAD = THREE.MathUtils.degToRad(-56)
const SIT_TWIST_BACK = 0.3
const SKIRT_ROOT = /_(L|R)_Skirt(Front|Back|Side)0/
type ThighVec = { out: number; knee: number; lap: number }
const SKIRT_SEAT: Record<string, { root: ThighVec; directions: ThighVec[] }> = {
  Front: {
    root: { out: 0, knee: 0.025, lap: 0.1 },
    directions: [
      { out: 0.1, knee: 1, lap: -0.1 },
      { out: 0.1, knee: 1, lap: -0.32 },
    ],
  },
  Side: {
    root: { out: 0.125, knee: 0.02, lap: 0.066 },
    directions: [
      { out: 0.05, knee: 1, lap: -1.35 },
      { out: 0.05, knee: 1, lap: -1.1 },
    ],
  },
  Back: {
    root: { out: 0.05, knee: 0.04, lap: -0.092 },
    directions: [
      { out: 0.33, knee: 1, lap: 0.05 },
      { out: 0.3, knee: 1, lap: 0.1 },
    ],
  },
}
const SIT_HIP_DROP = 0.37
const UP = new THREE.Vector3(0, 1, 0)
const LOWER_BODY = new Set<VRMHumanBoneName>([
  VRMHumanBoneName.Hips,
  VRMHumanBoneName.LeftUpperLeg,
  VRMHumanBoneName.RightUpperLeg,
  VRMHumanBoneName.LeftLowerLeg,
  VRMHumanBoneName.RightLowerLeg,
  VRMHumanBoneName.LeftFoot,
  VRMHumanBoneName.RightFoot,
  VRMHumanBoneName.LeftToes,
  VRMHumanBoneName.RightToes,
])

type MotionRequest = { index: number; group: MotionGroup }

type BoneEuler = [number, number, number]

function fingerEulers(wave: (period: number, phase?: number) => number) {
  const eulers: Partial<Record<VRMHumanBoneName, BoneEuler>> = {}
  for (const [side, sign, phase] of [['left', -1, 0], ['right', 1, 1.7]] as const) {
    FINGERS.forEach((finger, i) => {
      const curl = finger.curl + 0.07 * wave(3.5, phase + i * 0.6)
      for (const joint of FINGER_JOINTS) {
        eulers[`${side}${finger.name}${joint.name}` as VRMHumanBoneName] = [0, 0, sign * curl * joint.scale]
      }
    })
    const thumb = THUMB_REST_CURL + 0.04 * wave(4, phase + 0.3)
    eulers[`${side}ThumbProximal` as VRMHumanBoneName] = [0, 0, sign * thumb]
    eulers[`${side}ThumbDistal` as VRMHumanBoneName] = [0, 0, sign * thumb]
  }
  return eulers
}

function dozeDroop(t: number) {
  const p = (t % DOZE_NOD_SEC) / DOZE_NOD_SEC
  return p < DOZE_NOD_DROP
    ? THREE.MathUtils.smoothstep(p / DOZE_NOD_DROP, 0, 1)
    : 1 - THREE.MathUtils.smoothstep((p - DOZE_NOD_DROP) / (1 - DOZE_NOD_DROP), 0, 1)
}

function idleEulers(
  t: number,
  doze: number,
  talk: number,
  sit: number,
): Partial<Record<VRMHumanBoneName, BoneEuler>> {
  const wave = (period: number, phase = 0) => Math.sin((2 * Math.PI * t) / period + phase)
  const breath = wave(4)
  const sway = wave(7)
  const drift = wave(11, 1.3)
  const nod = wave(9, 0.7)
  const headDoze = doze > 0 ? doze * (DOZE_HEAD_PITCH + DOZE_NOD_PITCH * dozeDroop(t)) : 0

  return {
    ...fingerEulers(wave),
    [VRMHumanBoneName.Hips]: [0, SIT_YAW_RAD * sit, 0],
    [VRMHumanBoneName.Spine]: [
      0.01 * breath + DOZE_SPINE_PITCH * doze,
      0.02 * drift + 0.02 * talk * wave(3.1, 0.5),
      0.03 * sway + 0.025 * talk * wave(2.6),
    ],
    [VRMHumanBoneName.Chest]: [-0.02 * breath, 0.01 * drift, 0.02 * sway],
    [VRMHumanBoneName.UpperChest]: [-0.015 * breath, 0, 0],
    [VRMHumanBoneName.Neck]: [0.01 * nod + DOZE_NECK_PITCH * doze, 0.02 * drift, -0.025 * sway],
    [VRMHumanBoneName.Head]: [
      0.02 * nod + headDoze + 0.03 * talk * wave(1.7),
      0.03 * drift,
      0.03 * wave(13, 2) + 0.02 * talk * wave(2.3, 1.1),
    ],
    [VRMHumanBoneName.LeftShoulder]: [0, 0, 0.03 * breath],
    [VRMHumanBoneName.RightShoulder]: [0, 0, -0.03 * breath],
    [VRMHumanBoneName.LeftUpperArm]: [-ARM_FORWARD_RAD + 0.05 * wave(6, 0.4), 0, -ARM_DOWN_RAD + 0.03 * breath],
    [VRMHumanBoneName.RightUpperArm]: [-ARM_FORWARD_RAD + 0.05 * wave(6, 2.2), 0, ARM_DOWN_RAD - 0.03 * breath],
    [VRMHumanBoneName.LeftLowerArm]: [0, -ELBOW_BEND_RAD - 0.1 * wave(5, 0.9), 0],
    [VRMHumanBoneName.RightLowerArm]: [0, ELBOW_BEND_RAD + 0.1 * wave(5, 2.6), 0],
    [VRMHumanBoneName.LeftHand]: [0.06 * wave(4.5, 1.5), 0, 0.08 * wave(5.5, 0.3)],
    [VRMHumanBoneName.RightHand]: [0.06 * wave(4.5, 3.1), 0, -0.08 * wave(5.5, 1.9)],
    [VRMHumanBoneName.LeftUpperLeg]: [-SIT_THIGH_RAD * sit, 0, 0],
    [VRMHumanBoneName.RightUpperLeg]: [-SIT_THIGH_RAD * sit, 0, 0],
    [VRMHumanBoneName.LeftLowerLeg]: [(SIT_KNEE_RAD + SIT_SWING_RAD * wave(SIT_SWING_SEC)) * sit, 0, 0],
    [VRMHumanBoneName.RightLowerLeg]: [(SIT_KNEE_RAD + SIT_SWING_RAD * wave(SIT_SWING_SEC, Math.PI)) * sit, 0, 0],
  }
}

type SkirtChain = {
  root: THREE.Object3D
  restPosition: THREE.Vector3
  seatPosition: THREE.Vector3
  leg: THREE.Object3D | null
  joints: { bone: THREE.Object3D; seat: THREE.Quaternion }[]
}

function inThighFrame(v: ThighVec, outward: number) {
  return new THREE.Vector3(outward * v.out, -v.knee, -v.lap)
}

function findSkirtChains(vrm: VRM): SkirtChain[] {
  const chains: SkirtChain[] = []
  vrm.scene.traverse((root) => {
    const match = SKIRT_ROOT.exec(root.name)
    if (!match) return
    const [, side, kind] = match
    const seat = SKIRT_SEAT[kind]
    const outward = side === 'L' ? -1 : 1
    const leg = vrm.humanoid.getRawBoneNode(
      side === 'L' ? VRMHumanBoneName.LeftUpperLeg : VRMHumanBoneName.RightUpperLeg,
    )
    const joints: SkirtChain['joints'] = []
    const reached = new THREE.Quaternion()
    let bone: THREE.Object3D | undefined = root.children[0]
    for (const direction of seat.directions) {
      const child: THREE.Object3D | undefined = bone?.children[0]
      if (!bone || !child) break
      const goal = inThighFrame(direction, outward).normalize().applyQuaternion(reached.clone().invert())
      const turn = new THREE.Quaternion().setFromUnitVectors(child.position.clone().normalize(), goal)
      joints.push({ bone, seat: turn })
      reached.multiply(turn)
      bone = child
    }
    chains.push({
      root,
      restPosition: root.position.clone(),
      seatPosition: inThighFrame(seat.root, outward),
      leg: root.parent === leg ? null : leg,
      joints,
    })
  })
  return chains
}

function useSeatedSkirt(vrm: VRM | null, perchedRef: React.MutableRefObject<boolean>) {
  const weight = useRef(0)
  const chains = useRef<SkirtChain[]>([])
  const temp = useRef({ position: new THREE.Vector3() })

  useEffect(() => {
    chains.current = vrm ? findSkirtChains(vrm) : []
    weight.current = 0
    return () => {
      for (const { root, restPosition } of chains.current) {
        root.position.copy(restPosition)
        root.quaternion.identity()
      }
      chains.current = []
    }
  }, [vrm])

  useFrame((_, delta) => {
    const step = delta / SIT_BLEND_SEC
    const next = perchedRef.current ? Math.min(1, weight.current + step) : Math.max(0, weight.current - step)
    if (next === 0 && weight.current === 0) return
    weight.current = next
    const eased = THREE.MathUtils.smoothstep(next, 0, 1)
    const { position } = temp.current
    for (const { root, restPosition, seatPosition, leg, joints } of chains.current) {
      if (leg) {
        position.copy(seatPosition).applyQuaternion(leg.quaternion).add(leg.position)
        root.position.lerpVectors(restPosition, position, eased)
        root.quaternion.identity().slerp(leg.quaternion, eased)
      } else {
        root.position.lerpVectors(restPosition, seatPosition, eased)
      }
      for (const { bone, seat } of joints) {
        bone.quaternion.slerp(seat, eased)
        bone.updateMatrix()
      }
    }
  })
}

function useDoze() {
  const doze = useRef(0)

  useFrame((_, delta) => {
    const target = useAvatarStore.getState().drowsy ? 1 : 0
    const step = delta / (target > doze.current ? DOZE_IN_SEC : DOZE_OUT_SEC)
    doze.current = target > doze.current
      ? Math.min(target, doze.current + step)
      : Math.max(target, doze.current - step)
  })

  return doze
}

function disposeAction(mixer: THREE.AnimationMixer, action: THREE.AnimationAction) {
  const clip = action.getClip()
  action.stop()
  mixer.uncacheAction(clip)
  mixer.uncacheClip(clip)
}

function collectTracks(action: THREE.AnimationAction | null, tracks: Set<string>) {
  if (action) for (const track of action.getClip().tracks) tracks.add(track.name)
}

function eulerOrder(name: VRMHumanBoneName): THREE.EulerOrder {
  return name === VRMHumanBoneName.Neck || name === VRMHumanBoneName.Head ? 'YXZ' : 'XYZ'
}

type BonePose = { node: THREE.Object3D; pure: THREE.Quaternion; idle: THREE.Quaternion }

function useIdleBlend(
  vrm: VRM | null,
  mixerRef: React.MutableRefObject<THREE.AnimationMixer | null>,
  currentActionRef: React.MutableRefObject<THREE.AnimationAction | null>,
  dozeRef: React.MutableRefObject<number>,
  perchedRef: React.MutableRefObject<boolean>,
) {
  const time = useRef(0)
  const sit = useRef(0)
  const thighLength = useRef(0)
  const blend = useRef(0)
  const blendTarget = useRef(0)
  const hipsRest = useRef<THREE.Vector3 | null>(null)
  const pureHips = useRef(new THREE.Vector3())
  const bones = useRef(new Map<VRMHumanBoneName, BonePose>())
  const retiring = useRef(new Set<THREE.AnimationAction>())
  const headYaw = useRef(0)
  const headPitch = useRef(0)
  const talk = useRef(0)
  const temp = useRef({
    euler: new THREE.Euler(),
    follow: new THREE.Quaternion(),
    seat: new THREE.Vector3(),
    twist: new THREE.Quaternion(),
    tracks: new Set<string>(),
  })

  useEffect(() => {
    bones.current.clear()
    hipsRest.current = null
  }, [vrm])

  const restorePurePose = () => {
    for (const { node, pure } of bones.current.values()) node.quaternion.copy(pure)
    const hips = vrm?.humanoid?.getNormalizedBoneNode(VRMHumanBoneName.Hips)
    if (hips && hipsRest.current) hips.position.copy(pureHips.current)
  }

  useFrame((_, delta) => {
    const humanoid = vrm?.humanoid
    if (!humanoid) return
    const hips = humanoid.getNormalizedBoneNode(VRMHumanBoneName.Hips)
    if (hips && !hipsRest.current) {
      hipsRest.current = hips.position.clone()
      pureHips.current.copy(hips.position)
      thighLength.current = humanoid.getNormalizedBoneNode(VRMHumanBoneName.LeftLowerLeg)?.position.length() ?? 0
    }

    const mixer = mixerRef.current
    const action = currentActionRef.current
    if (action && (!mixer || (blendTarget.current === 0 && blend.current === 0))) {
      if (mixer) disposeAction(mixer, action)
      currentActionRef.current = null
    }
    for (const fading of retiring.current) {
      if (mixer && fading.getEffectiveWeight() > 0) continue
      if (mixer) disposeAction(mixer, fading)
      retiring.current.delete(fading)
    }
    const holdPure = !mixer && blend.current > 0

    time.current += delta
    const step = delta / BLEND_SEC
    blend.current = blendTarget.current > blend.current
      ? Math.min(blendTarget.current, blend.current + step)
      : Math.max(blendTarget.current, blend.current - step)
    const w = THREE.MathUtils.smoothstep(blend.current, 0, 1)

    const vrm0 = vrm.meta.metaVersion === '0'
    const speaking = useAvatarStore.getState().isSpeaking ? 1 : 0
    talk.current += (speaking - talk.current) * (1 - Math.exp(-delta * TALK_SWAY_RATE))
    const sitStep = delta / SIT_BLEND_SEC
    sit.current = perchedRef.current ? Math.min(1, sit.current + sitStep) : Math.max(0, sit.current - sitStep)
    const seated = THREE.MathUtils.smoothstep(sit.current, 0, 1)
    const lowerW = w * (1 - seated)
    const idle = idleEulers(time.current, THREE.MathUtils.smoothstep(dozeRef.current, 0, 1), talk.current, seated)
    const { euler, twist, tracks } = temp.current
    tracks.clear()
    if (mixer) {
      collectTracks(currentActionRef.current, tracks)
      for (const fading of retiring.current) collectTracks(fading, tracks)
    }

    for (const name of VRMHumanBoneList) {
      let bone = bones.current.get(name)
      if (!bone) {
        const node = humanoid.getNormalizedBoneNode(name)
        if (!node) continue
        bone = { node, pure: new THREE.Quaternion(), idle: new THREE.Quaternion() }
        bones.current.set(name, bone)
      }
      const e = idle[name]
      if (e) {
        bone.idle.setFromEuler(euler.set(e[0], e[1], e[2], eulerOrder(name)))
        if (vrm0) {
          bone.idle.x = -bone.idle.x
          bone.idle.z = -bone.idle.z
        }
      } else {
        bone.idle.identity()
      }
      if (holdPure) continue
      if (tracks.has(`${bone.node.name}.quaternion`)) bone.node.quaternion.copy(bone.pure)
      else bone.pure.copy(bone.idle)
    }

    const seat = temp.current.seat
    if (hipsRest.current) {
      seat.copy(hipsRest.current)
      seat.y -= thighLength.current * (SIT_HIP_DROP - Math.cos(SIT_THIGH_RAD)) * seated
    }
    const hipsTracked = !!hips && tracks.has(`${hips.name}.position`)
    if (hips && hipsRest.current && !holdPure) {
      if (hipsTracked) hips.position.copy(pureHips.current)
      else pureHips.current.copy(seat)
    }

    try {
      mixer?.update(delta)
    } catch (e) {
      console.error('[MikuModel] mixer 에러:', e)
      mixerRef.current = null
      blendTarget.current = 0
    }

    if (mixer && mixerRef.current) {
      for (const { node, pure } of bones.current.values()) {
        if (tracks.has(`${node.name}.quaternion`)) pure.copy(node.quaternion)
      }
      if (hips && hipsTracked) pureHips.current.copy(hips.position)
    }

    for (const [name, { node, pure, idle: idleQuat }] of bones.current) {
      const boneW = LOWER_BODY.has(name) ? lowerW : w
      if (boneW <= 0) node.quaternion.copy(idleQuat)
      else node.quaternion.slerpQuaternions(idleQuat, pure, boneW)
      if (seated > 0 && (name === VRMHumanBoneName.Spine || name === VRMHumanBoneName.Chest)) {
        node.quaternion.premultiply(twist.setFromAxisAngle(UP, -SIT_YAW_RAD * SIT_TWIST_BACK * seated))
      }
    }
    if (hips && hipsRest.current) {
      if (lowerW <= 0) hips.position.copy(seat)
      else hips.position.lerpVectors(seat, pureHips.current, lowerW)
    }

    const head = humanoid.getNormalizedBoneNode(VRMHumanBoneName.Head)
    if (head && vrm.lookAt) {
      const follow = 1 - Math.exp(-delta * HEAD_FOLLOW_RATE)
      const freeHead = 1 - w
      const yawGoal = freeHead * THREE.MathUtils.clamp(
        HEAD_FOLLOW_RATIO * (THREE.MathUtils.degToRad(vrm.lookAt.yaw) + headYaw.current),
        -HEAD_MAX_YAW_RAD,
        HEAD_MAX_YAW_RAD,
      )
      const pitchGoal = freeHead * THREE.MathUtils.clamp(
        HEAD_FOLLOW_RATIO * (THREE.MathUtils.degToRad(vrm.lookAt.pitch) + headPitch.current),
        -HEAD_MAX_PITCH_RAD,
        HEAD_MAX_PITCH_RAD,
      )
      headYaw.current += (yawGoal - headYaw.current) * follow
      headPitch.current += (pitchGoal - headPitch.current) * follow
      const followQuat = temp.current.follow.setFromEuler(euler.set(headPitch.current, headYaw.current, 0, 'YXZ'))
      if (vrm0) {
        followQuat.x = -followQuat.x
        followQuat.z = -followQuat.z
      }
      head.quaternion.multiply(followQuat)
    }
  })

  return { blendTarget, retiring, restorePurePose }
}

class VRMGLTFLoader extends GLTFLoader {
  constructor() {
    super()
    this.register((parser) => new VRMLoaderPlugin(parser))
  }
}

class VRMAGLTFLoader extends GLTFLoader {
  constructor() {
    super()
    this.register((parser) => new VRMAnimationLoaderPlugin(parser))
  }
}

async function loadVRMAnimation(url: string): Promise<VRMAnimation> {
  const vrmaGltf = await new VRMAGLTFLoader().loadAsync(url)
  const animations = vrmaGltf.userData?.vrmAnimations as VRMAnimation[] | undefined
  if (!animations?.length) throw new Error(`VRMA 애니메이션 없음: ${url}`)
  return animations[0]
}

function useEyeSaccade(vrm: VRM | null) {
  const offset = useRef({ yaw: 0, pitch: 0 })
  const goal = useRef({ yaw: 0, pitch: 0 })
  const nextAt = useRef(0)
  const clock = useRef(0)

  useEffect(() => {
    const applier = vrm?.lookAt?.applier
    if (!(applier instanceof VRMLookAtBoneApplier)) return
    const apply = applier.applyYawPitch
    applier.applyYawPitch = (yaw, pitch) => apply.call(applier, yaw + offset.current.yaw, pitch + offset.current.pitch)
    return () => {
      applier.applyYawPitch = apply
    }
  }, [vrm])

  useFrame((_, delta) => {
    const applier = vrm?.lookAt?.applier
    if (!(applier instanceof VRMLookAtBoneApplier)) return
    clock.current += delta
    if (clock.current >= nextAt.current) {
      nextAt.current = clock.current + THREE.MathUtils.randFloat(SACCADE_MIN_SEC, SACCADE_MAX_SEC)
      const angle = Math.random() * Math.PI * 2
      const deg = THREE.MathUtils.randFloat(SACCADE_MIN_DEG, SACCADE_MAX_DEG)
      const yawMap = applier.rangeMapHorizontalOuter
      const pitchMap = applier.rangeMapVerticalUp
      goal.current.yaw = Math.cos(angle) * deg * (yawMap.inputMaxValue / yawMap.outputScale)
      goal.current.pitch = Math.sin(angle) * deg * (pitchMap.inputMaxValue / pitchMap.outputScale)
    }
    const k = 1 - Math.exp(-delta * SACCADE_RATE)
    offset.current.yaw += (goal.current.yaw - offset.current.yaw) * k
    offset.current.pitch += (goal.current.pitch - offset.current.pitch) * k
  })
}

function useLookAtTarget(vrm: VRM | null, perched: boolean, gaze: React.MutableRefObject<GazeAvert>) {
  const { camera, size, gl } = useThree()
  const mouseRef = useRef<{ x: number; y: number; at: number } | null>(null)
  const ndc = useRef(new THREE.Vector2())
  const targetRef = useRef(new THREE.Object3D())
  const raycaster = useRef(new THREE.Raycaster())
  const plane = useRef(new THREE.Plane(new THREE.Vector3(0, 0, -1), LOOK_PLANE_Z))
  const desired = useRef(new THREE.Vector3())
  const avert = useRef(new THREE.Vector3())
  const clock = useRef(0)
  const glanceUntil = useRef(0)
  const nextGlanceAt = useRef(0)
  const glanceX = useRef(0)
  const perchedRef = useRef(perched)
  perchedRef.current = perched

  useEffect(() => {
    const canvas = gl.domElement
    const onMove = (e: MouseEvent) => {
      const rect = canvas.getBoundingClientRect()
      mouseRef.current = { x: e.clientX - rect.left, y: e.clientY - rect.top, at: performance.now() }
    }
    window.addEventListener('pointermove', onMove)
    return () => window.removeEventListener('pointermove', onMove)
  }, [gl.domElement])

  useFrame((_, delta) => {
    if (!size?.width || !size?.height) return
    clock.current += delta
    const mouse = mouseRef.current
    const { isSpeaking: speaking, drowsy } = useAvatarStore.getState()
    const followCursor =
      !speaking && !drowsy && mouse && performance.now() - mouse.at < CURSOR_HOLD_SEC * 1000

    if (drowsy && !speaking) {
      glanceUntil.current = Infinity
    } else if (glanceUntil.current === Infinity) {
      glanceUntil.current = 0
      nextGlanceAt.current = clock.current + THREE.MathUtils.randFloat(GLANCE_GAP_MIN_SEC, GLANCE_GAP_MAX_SEC)
    } else if (!perchedRef.current || speaking || followCursor) {
      glanceUntil.current = 0
      nextGlanceAt.current = clock.current + THREE.MathUtils.randFloat(GLANCE_GAP_MIN_SEC, GLANCE_GAP_MAX_SEC)
    } else if (clock.current >= nextGlanceAt.current) {
      glanceUntil.current = clock.current + THREE.MathUtils.randFloat(GLANCE_MIN_SEC, GLANCE_MAX_SEC)
      nextGlanceAt.current = glanceUntil.current + THREE.MathUtils.randFloat(GLANCE_GAP_MIN_SEC, GLANCE_GAP_MAX_SEC)
      glanceX.current = THREE.MathUtils.randFloatSpread(GLANCE_SPREAD_X * 2)
    }

    desired.current.copy(camera.position)
    if (followCursor) {
      ndc.current.set((mouse.x / size.width) * 2 - 1, -(mouse.y / size.height) * 2 + 1)
      raycaster.current.setFromCamera(ndc.current, camera)
      raycaster.current.ray.intersectPlane(plane.current, desired.current)
    } else if (vrm && clock.current < glanceUntil.current) {
      vrm.scene.getWorldPosition(desired.current)
      desired.current.x += glanceX.current
      desired.current.z += GLANCE_FRONT_Z
    }
    const away = gaze.current
    if (away.weight > 0) {
      avert.current.copy(camera.position)
      avert.current.x += away.side
      avert.current.y -= away.down
      desired.current.lerp(avert.current, away.weight)
    }
    targetRef.current.position.lerp(desired.current, 1 - Math.exp(-delta * LOOK_FOLLOW_RATE))
  })

  return targetRef.current
}

function useIdleBlink(vrm: VRM | null, dozeRef: React.MutableRefObject<number>) {
  const blinkAccum = useRef(0)
  const isBlinking = useRef(false)

  useFrame((_, delta) => {
    if (!vrm?.expressionManager) return
    const em = vrm.expressionManager
    const pitch = vrm.lookAt?.pitch ?? 0
    const doze = dozeRef.current
    const lidBase = Math.max(
      LID_DOWN_MAX *
        THREE.MathUtils.clamp((pitch - LID_DOWN_START_DEG) / (LID_DOWN_FULL_DEG - LID_DOWN_START_DEG), 0, 1),
      DOZE_LID * THREE.MathUtils.smoothstep(doze, 0, 1),
    )

    if (isBlinking.current) {
      const current = em.getValue(VRMExpressionPresetName.Blink) ?? 0
      if (current >= 1) {
        isBlinking.current = false
        blinkAccum.current = 0
      } else {
        em.setValue(VRMExpressionPresetName.Blink, Math.min(1, current + delta * 8))
      }
    } else {
      blinkAccum.current = doze > 0.5 ? 0 : blinkAccum.current + delta
      if (blinkAccum.current > 2.5 + Math.random() * 2) {
        isBlinking.current = true
      } else {
        const current = em.getValue(VRMExpressionPresetName.Blink) ?? 0
        const next = current > lidBase ? Math.max(lidBase, current - delta * 10) : Math.min(lidBase, current + delta * 2)
        em.setValue(VRMExpressionPresetName.Blink, next)
      }
    }
  })
}

function useApplyLipSync(vrm: VRM | null) {
  useFrame(() => {
    if (!vrm?.expressionManager) return
    const em = vrm.expressionManager
    const { isSpeaking, lipSync } = useAvatarStore.getState()

    em.setValue(VRMExpressionPresetName.Aa, isSpeaking ? lipSync.aa : 0)
    em.setValue(VRMExpressionPresetName.Ih, isSpeaking ? lipSync.ih : 0)
    em.setValue(VRMExpressionPresetName.Ou, isSpeaking ? lipSync.ou : 0)
    em.setValue(VRMExpressionPresetName.Ee, isSpeaking ? lipSync.ee : 0)
    em.setValue(VRMExpressionPresetName.Oh, isSpeaking ? lipSync.oh : 0)
  })
}

export function MikuModel({
  onMotionSelect,
  perched = false,
  seatFromBottom,
}: {
  onMotionSelect?: (motionName: string) => void
  perched?: boolean
  seatFromBottom: number
}) {
  const vrmRef = useRef<VRM | null>(null)
  const mixerRef = useRef<THREE.AnimationMixer | null>(null)
  const currentActionRef = useRef<THREE.AnimationAction | null>(null)
  const restTimer = useRef<ReturnType<typeof setTimeout> | null>(null)
  const animationCache = useRef(new Map<string, VRMAnimation>())
  const motionLoadFailures = useRef(0)
  const perchedRef = useRef(perched)
  perchedRef.current = perched
  const [request, setRequest] = useState<MotionRequest | null>(null)
  const motionBoost = useAvatarStore((s) => s.motionBoost)
  const prevMotionBoost = useRef(motionBoost)
  const gltf = useLoader(VRMGLTFLoader, VRM_PATH) as {
    scene: THREE.Group
    userData: { vrm?: VRM }
  }

  const vrm = gltf.userData?.vrm
  const dozeRef = useDoze()
  const gazeRef = useRef<GazeAvert>({ weight: 0, side: 0, down: 0 })
  const lookAtTarget = useLookAtTarget(vrm ?? null, perched, gazeRef)
  useEyeSaccade(vrm ?? null)
  const { blendTarget, retiring, restorePurePose } = useIdleBlend(vrm ?? null, mixerRef, currentActionRef, dozeRef, perchedRef)
  useReaction(vrm ?? null, gazeRef, perchedRef)
  useHairPull(vrm ?? null, currentActionRef)

  const clearRestTimer = () => {
    if (restTimer.current) clearTimeout(restTimer.current)
    restTimer.current = null
  }

  const requestMotion = (group: MotionGroup) => {
    clearRestTimer()
    setRequest((prev) => ({ index: pickMotion(group, prev?.index ?? null), group }))
  }

  const scheduleRest = () => {
    clearRestTimer()
    const restSec = REST_MIN_SEC + Math.random() * (REST_MAX_SEC - REST_MIN_SEC)
    restTimer.current = setTimeout(() => {
      const { drowsy, isSpeaking } = useAvatarStore.getState()
      if (drowsy || isSpeaking || perchedRef.current) scheduleRest()
      else requestMotion('idle')
    }, restSec * 1000)
  }

  const settle = () => {
    onMotionSelect?.('rest')
    blendTarget.current = 0
    scheduleRest()
  }

  const retireAction = (action: THREE.AnimationAction) => {
    const weight = action.getEffectiveWeight()
    action.stopFading().setEffectiveWeight(weight).fadeOut(CROSSFADE_SEC)
    retiring.current.add(action)
  }

  useEffect(() => {
    if (!vrm?.humanoid) return
    useAvatarStore.getState().react(GREETING_ACTION, GREETING_EMOTION)
    scheduleRest()
  }, [vrm])

  useEffect(() => {
    vrmRef.current = vrm ?? null
    if (!vrm?.lookAt) return
    vrm.lookAt.target = lookAtTarget
    vrm.lookAt.autoUpdate = true
    if (!vrm.scene.getObjectByName(LOOK_AT_PROXY_NAME)) {
      const proxy = new VRMLookAtQuaternionProxy(vrm.lookAt)
      proxy.name = LOOK_AT_PROXY_NAME
      vrm.scene.add(proxy)
    }
  }, [vrm, lookAtTarget])

  useEffect(() => {
    if (motionBoost === prevMotionBoost.current) return
    prevMotionBoost.current = motionBoost
    const { speakingMotion } = useAvatarStore.getState()
    const index = MOTIONS.findIndex((motion) => motion.name === speakingMotion)
    if (index < 0 || perchedRef.current) {
      settle()
      return
    }
    clearRestTimer()
    setRequest({ index, group: 'talk' })
  }, [motionBoost])

  useEffect(() => {
    if (request && perched && currentActionRef.current) settle()
  }, [perched, request])

  useEffect(() => {
    if (!VRMA_ENABLED || !vrm?.humanoid || !request) return
    const { index, group } = request

    let cancelled = false
    let mixer: THREE.AnimationMixer | null = null
    let onFinished: ((e: { action?: THREE.AnimationAction }) => void) | null = null

    const motion = MOTIONS[index]
    onMotionSelect?.(motion.name)

    const handleMotionFailure = () => {
      motionLoadFailures.current += 1
      if (motionLoadFailures.current >= MAX_MOTION_LOAD_FAILURES) return
      requestMotion(group)
    }

    const loadClip = async () => {
      if (!motion.file) {
        const clipMotion = CLIP_MOTIONS[motion.name]
        if (!clipMotion) throw new Error(`코드 모션 없음: ${motion.name}`)
        return buildMotionClip(motion.name, clipMotion, vrm)
      }
      const motionPath = `${ASSET_BASE}motions/${motion.file}`
      let animation = animationCache.current.get(motionPath)
      if (!animation) {
        animation = await loadVRMAnimation(motionPath)
        animationCache.current.set(motionPath, animation)
      }
      return createVRMAnimationClip(animation, vrm)
    }

    loadClip().then(
      (clip) => {
        if (cancelled) return
        if (perchedRef.current) {
          settle()
          return
        }
        try {

          if (!mixerRef.current) {
            mixerRef.current = new THREE.AnimationMixer(vrm.scene)
          }
          const activeMixer = mixerRef.current
          mixer = activeMixer
          const newAction = activeMixer.clipAction(clip)
          newAction.setLoop(THREE.LoopOnce, 1)
          newAction.clampWhenFinished = true

          const prevAction = currentActionRef.current
          restorePurePose()
          newAction.reset().play()
          if (prevAction) {
            newAction.fadeIn(CROSSFADE_SEC)
            retireAction(prevAction)
          }
          currentActionRef.current = newAction
          blendTarget.current = 1

          const handleFinished = (e: { action?: THREE.AnimationAction }) => {
            if (e.action !== newAction) return
            activeMixer.removeEventListener('finished', handleFinished)
            settle()
          }
          onFinished = handleFinished
          activeMixer.addEventListener('finished', handleFinished)

          motionLoadFailures.current = 0
        } catch (e) {
          console.error('[VRMA] 재생 에러:', e)
          handleMotionFailure()
        }
      },
      (err) => {
        if (cancelled) return
        console.error('[VRMA] 로드 실패:', motion.name, err)
        handleMotionFailure()
      },
    )

    return () => {
      cancelled = true
      if (mixer && onFinished) mixer.removeEventListener('finished', onFinished)
    }
  }, [vrm, request, onMotionSelect])

  useEffect(() => {
    const fading = retiring.current
    return () => {
      fading.clear()
      clearRestTimer()
      const mixer = mixerRef.current
      if (mixer) {
        mixer.stopAllAction()
        mixer.uncacheRoot(mixer.getRoot())
      }
      mixerRef.current = null
      currentActionRef.current = null
    }
  }, [])

  useIdleBlink(vrm ?? null, dozeRef)
  useApplyLipSync(vrm ?? null)
  useMotionFace(vrm ?? null, currentActionRef)

  useFrame((_, delta) => {
    vrmRef.current?.update(delta)
  })
  useSeatedSkirt(vrm ?? null, perchedRef)
  useTailBehindWindow(vrm ?? null, perched ? seatFromBottom : null)

  return gltf.scene ? <primitive object={gltf.scene} /> : null
}

useLoader.preload(VRMGLTFLoader, VRM_PATH)
