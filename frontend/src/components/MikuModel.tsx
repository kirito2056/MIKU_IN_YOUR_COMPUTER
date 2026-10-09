import { useRef, useEffect, useState } from 'react'
import { useFrame, useLoader, useThree } from '@react-three/fiber'
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js'
import { VRMLoaderPlugin, VRMExpressionPresetName, VRMHumanBoneName } from '@pixiv/three-vrm'
import {
  VRMAnimationLoaderPlugin,
  VRMLookAtQuaternionProxy,
  createVRMAnimationClip,
  type VRMAnimation,
} from '@pixiv/three-vrm-animation'
import type { VRM, VRMPose } from '@pixiv/three-vrm'
import * as THREE from 'three'
import { useAvatarStore } from '../stores/avatarStore'

const ASSET_BASE = import.meta.env.BASE_URL
const VRM_PATH = `${ASSET_BASE}models/miku_v1.vrm`
const VRMA_ENABLED = true
const MOTION_COUNT = 7
const MOTIONS = Array.from(
  { length: MOTION_COUNT },
  (_, i) => `VRMA_${String(i + 1).padStart(2, '0')}.vrma`,
)
const TALK_MOTION_INDICES = [1, 2, 3, 4]
const CROSSFADE_SEC = 0.5
const LOOK_AT_PROXY_NAME = 'lookAtQuaternionProxy'
const MAX_MOTION_LOAD_FAILURES = 3

function randomIndexExcept(count: number, except: number) {
  if (count <= 1) return 0
  let next = Math.floor(Math.random() * count)
  while (next === except) {
    next = Math.floor(Math.random() * count)
  }
  return next
}

function createNaturalStandPose(): Partial<VRMPose> {
  const q = (x: number, y: number, z: number, angle: number) =>
    new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(x, y, z), angle).toArray() as [number, number, number, number]

  return {
    [VRMHumanBoneName.LeftUpperArm]: { rotation: q(0, 0, 1, -Math.PI / 2) },
    [VRMHumanBoneName.RightUpperArm]: { rotation: q(0, 0, 1, Math.PI / 2) },
  }
}

const NATURAL_STAND_POSE = createNaturalStandPose()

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

function useLookAtTarget() {
  const { camera, size, gl } = useThree()
  const mouseRef = useRef<{ x: number; y: number } | null>(null)
  const ndc = useRef(new THREE.Vector2())
  const targetRef = useRef(new THREE.Object3D())
  const raycaster = useRef(new THREE.Raycaster())
  const plane = useRef(new THREE.Plane(new THREE.Vector3(0, 0, -1), 0))
  const intersect = useRef(new THREE.Vector3())

  useEffect(() => {
    const canvas = gl.domElement
    const onMove = (e: MouseEvent) => {
      const rect = canvas.getBoundingClientRect()
      const x = e.clientX - rect.left
      const y = e.clientY - rect.top
      if (x >= 0 && x <= rect.width && y >= 0 && y <= rect.height) {
        mouseRef.current = { x, y }
      }
    }
    window.addEventListener('pointermove', onMove)
    return () => window.removeEventListener('pointermove', onMove)
  }, [gl.domElement])

  useFrame(() => {
    if (!size?.width || !size?.height) return
    const { x: px, y: py } = mouseRef.current ?? { x: size.width / 2, y: size.height / 2 }
    ndc.current.set((px / size.width) * 2 - 1, -(py / size.height) * 2 + 1)
    raycaster.current.setFromCamera(ndc.current, camera)
    if (raycaster.current.ray.intersectPlane(plane.current, intersect.current)) {
      targetRef.current.position.copy(intersect.current)
    }
  })

  return targetRef.current
}

function useIdleBreathing(vrm: VRM | null, active: boolean) {
  const time = useRef(0)
  const tempQuat = useRef(new THREE.Quaternion())
  const deltaQuat = useRef(new THREE.Quaternion())
  const baseQuat = useRef(new THREE.Quaternion())
  const tempEuler = useRef(new THREE.Euler())
  const basePose = useRef<VRMPose | null>(null)

  useFrame((_, delta) => {
    if (!active || !vrm?.humanoid) return
    const humanoid = vrm.humanoid

    if (!basePose.current) {
      basePose.current = { ...humanoid.getNormalizedPose(), ...NATURAL_STAND_POSE }
    }

    time.current += delta
    const t = time.current
    const breath = Math.sin(t * 1.2) * 0.015
    const sway = Math.sin(t * 0.7) * 0.008

    const pose: VRMPose = { ...basePose.current }

    const applyRotation = (boneName: string, x: number, y: number) => {
      const base = basePose.current?.[boneName as keyof VRMPose]?.rotation
      if (base) baseQuat.current.fromArray(base)
      else baseQuat.current.identity()
      deltaQuat.current.setFromEuler(tempEuler.current.set(x, y, 0))
      tempQuat.current.copy(baseQuat.current).multiply(deltaQuat.current)
      pose[boneName as keyof VRMPose] = {
        ...pose[boneName as keyof VRMPose],
        rotation: tempQuat.current.toArray() as [number, number, number, number],
      }
    }

    const applyBreath = (boneName: string) => applyRotation(boneName, breath, 0)
    const applySway = (boneName: string) => applyRotation(boneName, 0, sway)

    if (humanoid.getNormalizedBone(VRMHumanBoneName.Spine)) applyBreath(VRMHumanBoneName.Spine)
    if (humanoid.getNormalizedBone(VRMHumanBoneName.Chest)) applyBreath(VRMHumanBoneName.Chest)
    if (humanoid.getNormalizedBone(VRMHumanBoneName.UpperChest)) applyBreath(VRMHumanBoneName.UpperChest)
    if (humanoid.getNormalizedBone(VRMHumanBoneName.Hips)) applySway(VRMHumanBoneName.Hips)

    humanoid.setNormalizedPose(pose)
  })
}

function useIdleBlink(vrm: VRM | null) {
  const blinkAccum = useRef(0)
  const isBlinking = useRef(false)

  useFrame((_, delta) => {
    if (!vrm?.expressionManager) return
    const em = vrm.expressionManager

    if (isBlinking.current) {
      const current = em.getValue(VRMExpressionPresetName.Blink) ?? 0
      if (current >= 1) {
        isBlinking.current = false
        blinkAccum.current = 0
      } else {
        em.setValue(VRMExpressionPresetName.Blink, Math.min(1, current + delta * 8))
      }
    } else {
      blinkAccum.current += delta
      if (blinkAccum.current > 2.5 + Math.random() * 2) {
        isBlinking.current = true
      } else {
        const current = em.getValue(VRMExpressionPresetName.Blink) ?? 0
        if (current > 0) {
          em.setValue(VRMExpressionPresetName.Blink, Math.max(0, current - delta * 10))
        }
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

export function MikuModel({ onMotionSelect }: { onMotionSelect?: (motionName: string) => void }) {
  const vrmRef = useRef<VRM | null>(null)
  const mixerRef = useRef<THREE.AnimationMixer | null>(null)
  const currentActionRef = useRef<THREE.AnimationAction | null>(null)
  const retireTimers = useRef(new Set<ReturnType<typeof setTimeout>>())
  const finishedWhileSpeaking = useRef(false)
  const animationCache = useRef(new Map<string, VRMAnimation>())
  const motionLoadFailures = useRef(0)
  const [vrmaActive, setVrmaActive] = useState(false)
  const [currentMotionIndex, setCurrentMotionIndex] = useState(() =>
    Math.floor(Math.random() * MOTIONS.length),
  )
  const motionBoost = useAvatarStore((s) => s.motionBoost)
  const isSpeaking = useAvatarStore((s) => s.isSpeaking)
  const prevMotionBoost = useRef(motionBoost)
  const lookAtTarget = useLookAtTarget()

  const gltf = useLoader(VRMGLTFLoader, VRM_PATH) as {
    scene: THREE.Group
    userData: { vrm?: VRM }
  }

  const vrm = gltf.userData?.vrm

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
    setCurrentMotionIndex((prev) => {
      const candidates = TALK_MOTION_INDICES.filter((i) => i !== prev)
      const pool = candidates.length > 0 ? candidates : TALK_MOTION_INDICES
      return pool[Math.floor(Math.random() * pool.length)]
    })
  }, [motionBoost])

  useEffect(() => {
    if (isSpeaking || !finishedWhileSpeaking.current) return
    finishedWhileSpeaking.current = false
    setCurrentMotionIndex((prev) => randomIndexExcept(MOTIONS.length, prev))
  }, [isSpeaking])

  useEffect(() => {
    if (!VRMA_ENABLED || !vrm?.humanoid) return

    let cancelled = false
    let mixer: THREE.AnimationMixer | null = null
    let onFinished: ((e: { action?: THREE.AnimationAction }) => void) | null = null

    const motionName = MOTIONS[currentMotionIndex]
    onMotionSelect?.(motionName)

    const handleMotionFailure = () => {
      if (currentActionRef.current === null) setVrmaActive(false)
      motionLoadFailures.current += 1
      if (motionLoadFailures.current >= MAX_MOTION_LOAD_FAILURES) return
      setCurrentMotionIndex((prev) => randomIndexExcept(MOTIONS.length, prev))
    }

    const motionPath = `${ASSET_BASE}motions/${motionName}`
    const cached = animationCache.current.get(motionPath)
    const animationPromise = cached
      ? Promise.resolve(cached)
      : loadVRMAnimation(motionPath).then((animation) => {
          animationCache.current.set(motionPath, animation)
          return animation
        })

    animationPromise.then(
      (animation) => {
        if (cancelled) return
        try {
          const clip = createVRMAnimationClip(animation, vrm)

          if (!mixerRef.current) {
            mixerRef.current = new THREE.AnimationMixer(vrm.scene)
          }
          const activeMixer = mixerRef.current
          mixer = activeMixer
          const newAction = activeMixer.clipAction(clip)
          newAction.setLoop(THREE.LoopOnce, 1)
          newAction.clampWhenFinished = true

          const prevAction = currentActionRef.current
          newAction.reset().play()
          if (prevAction) {
            prevAction.crossFadeTo(newAction, CROSSFADE_SEC, true)
            const timer = setTimeout(() => {
              retireTimers.current.delete(timer)
              const prevClip = prevAction.getClip()
              prevAction.stop()
              activeMixer.uncacheAction(prevClip)
              activeMixer.uncacheClip(prevClip)
            }, CROSSFADE_SEC * 1000)
            retireTimers.current.add(timer)
          }
          currentActionRef.current = newAction

          const handleFinished = (e: { action?: THREE.AnimationAction }) => {
            if (e.action !== newAction) return
            activeMixer.removeEventListener('finished', handleFinished)
            if (useAvatarStore.getState().isSpeaking) {
              finishedWhileSpeaking.current = true
              return
            }
            setCurrentMotionIndex((prev) => randomIndexExcept(MOTIONS.length, prev))
          }
          onFinished = handleFinished
          activeMixer.addEventListener('finished', handleFinished)

          motionLoadFailures.current = 0
          setVrmaActive(true)
        } catch (e) {
          console.error('[VRMA] 재생 에러:', e)
          handleMotionFailure()
        }
      },
      (err) => {
        if (cancelled) return
        console.error('[VRMA] 로드 실패:', motionName, err)
        handleMotionFailure()
      },
    )

    return () => {
      cancelled = true
      if (mixer && onFinished) mixer.removeEventListener('finished', onFinished)
    }
  }, [vrm, currentMotionIndex, onMotionSelect])

  useEffect(() => {
    const timers = retireTimers.current
    return () => {
      timers.forEach((timer) => clearTimeout(timer))
      timers.clear()
      const mixer = mixerRef.current
      if (mixer) {
        mixer.stopAllAction()
        mixer.uncacheRoot(mixer.getRoot())
      }
      mixerRef.current = null
      currentActionRef.current = null
    }
  }, [])

  useEffect(() => {
    if (!vrmaActive && vrm?.humanoid) {
      const pose = { ...vrm.humanoid.getNormalizedPose(), ...NATURAL_STAND_POSE }
      vrm.humanoid.setNormalizedPose(pose)
    }
  }, [vrm, vrmaActive])

  useIdleBlink(vrm ?? null)
  useIdleBreathing(vrm ?? null, !vrmaActive && !isSpeaking)
  useApplyLipSync(vrm ?? null)

  useFrame((_, delta) => {
    try {
      if (vrmRef.current) vrmRef.current.update(delta)
      if (mixerRef.current) mixerRef.current.update(delta)
    } catch (e) {
      console.error('[MikuModel] useFrame 에러:', e)
      mixerRef.current = null
      currentActionRef.current = null
      requestAnimationFrame(() => setVrmaActive(false))
    }
  })

  return gltf.scene ? <primitive object={gltf.scene} /> : null
}

useLoader.preload(VRMGLTFLoader, VRM_PATH)
