import * as THREE from 'three'

export const ARM_DOWN_RAD = THREE.MathUtils.degToRad(72)
export const ARM_FORWARD_RAD = THREE.MathUtils.degToRad(4)
export const ELBOW_BEND_RAD = THREE.MathUtils.degToRad(20)

export const FINGERS = [
  { name: 'Index', curl: 0.26 },
  { name: 'Middle', curl: 0.36 },
  { name: 'Ring', curl: 0.47 },
  { name: 'Little', curl: 0.57 },
] as const
export const FINGER_JOINTS = [
  { name: 'Proximal', scale: 1 },
  { name: 'Intermediate', scale: 1.2 },
  { name: 'Distal', scale: 0.8 },
] as const
export const THUMB_REST_CURL = 0.16
