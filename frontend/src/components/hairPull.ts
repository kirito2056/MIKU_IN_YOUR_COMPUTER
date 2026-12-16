import { useMemo } from 'react'
import { useFrame } from '@react-three/fiber'
import { VRMHumanBoneName, type VRM } from '@pixiv/three-vrm'
import * as THREE from 'three'
import { CLIP_MOTIONS } from '../motionClips/build'

const LEFT_TAIL_BONE = /^J_Sec_Hair\d+_0[24]$/
const PULL_POWER = 1.1
const HANG_POWER = 0.25
const PULL_RATE = 8
const ABOVE_HAND_FADE = 0.06
const DOWN = new THREE.Vector3(0, -1, 0)

export function createHairPull(vrm: VRM) {
  const joints = [...(vrm.springBoneManager?.joints ?? [])]
    .filter((joint) => LEFT_TAIL_BONE.test(joint.bone.name))
    .map((joint) => ({
      joint,
      gravityPower: joint.settings.gravityPower,
      gravityDir: joint.settings.gravityDir.clone(),
    }))
  const hand = vrm.humanoid.getRawBoneNode(VRMHumanBoneName.LeftHand)
  const finger = vrm.humanoid.getRawBoneNode(VRMHumanBoneName.LeftMiddleProximal)
  const palm = new THREE.Vector3()
  const position = new THREE.Vector3()
  const toPalm = new THREE.Vector3()
  let strength = 0

  return (delta: number, goal: number) => {
    if (!hand || !finger || (strength === 0 && goal === 0)) return
    strength += (goal - strength) * (1 - Math.exp(-delta * PULL_RATE))
    if (goal === 0 && strength < 0.001) strength = 0
    palm.setFromMatrixPosition(hand.matrixWorld).add(position.setFromMatrixPosition(finger.matrixWorld)).multiplyScalar(0.5)
    for (const { joint, gravityPower, gravityDir } of joints) {
      const { settings } = joint
      if (strength === 0) {
        settings.gravityPower = gravityPower
        settings.gravityDir.copy(gravityDir)
        continue
      }
      position.setFromMatrixPosition(joint.bone.matrixWorld)
      const above = THREE.MathUtils.smoothstep(position.y - palm.y, 0, ABOVE_HAND_FADE)
      toPalm.subVectors(palm, position).normalize()
      settings.gravityDir.copy(DOWN).lerp(toPalm, above).normalize()
      settings.gravityPower = strength * THREE.MathUtils.lerp(HANG_POWER, PULL_POWER, above)
    }
  }
}

export function useHairPull(
  vrm: VRM | null,
  currentActionRef: React.MutableRefObject<THREE.AnimationAction | null>,
) {
  const pullHair = useMemo(() => (vrm ? createHairPull(vrm) : null), [vrm])

  useFrame((_, delta) => {
    const action = currentActionRef.current
    const motion = action ? CLIP_MOTIONS[action.getClip().name] : undefined
    pullHair?.(delta, (action && motion?.hairPull?.(action.time)) || 0)
  })
}
