import { useRef } from 'react'
import { useFrame } from '@react-three/fiber'
import { VRMExpressionPresetName, type VRM } from '@pixiv/three-vrm'
import * as THREE from 'three'
import { CLIP_MOTIONS } from '../motionClips/build'
import { useAvatarStore } from '../stores/avatarStore'

const FACE_RATE = 14
const ROUND_MOUTH = 0.7

export function useMotionFace(
  vrm: VRM | null,
  currentActionRef: React.MutableRefObject<THREE.AnimationAction | null>,
) {
  const mouth = useRef(0)
  const eyes = useRef(0)

  useFrame((_, delta) => {
    const em = vrm?.expressionManager
    if (!em) return
    const action = currentActionRef.current
    const face = action ? CLIP_MOTIONS[action.getClip().name]?.face?.(action.time) : undefined
    const follow = 1 - Math.exp(-delta * FACE_RATE)
    const mouthGoal = useAvatarStore.getState().isSpeaking ? 0 : (face?.mouth ?? 0)
    mouth.current += (mouthGoal - mouth.current) * follow
    eyes.current += ((face?.eyes ?? 0) - eyes.current) * follow
    if (mouth.current > 0.01) {
      em.setValue(VRMExpressionPresetName.Aa, Math.max(em.getValue(VRMExpressionPresetName.Aa) ?? 0, mouth.current))
      em.setValue(VRMExpressionPresetName.Oh, Math.max(em.getValue(VRMExpressionPresetName.Oh) ?? 0, mouth.current * ROUND_MOUTH))
    }
    if (eyes.current > 0.01) {
      em.setValue(VRMExpressionPresetName.Blink, Math.max(em.getValue(VRMExpressionPresetName.Blink) ?? 0, eyes.current))
    }
  })
}
