import { useEffect, useRef } from 'react'
import { useFrame, useThree } from '@react-three/fiber'
import type { VRM } from '@pixiv/three-vrm'
import * as THREE from 'three'

const FAR_TAIL_BONE = /^J_Sec_Hair\d+_0[13]$/
const NO_CLIP = 1e6

type Attribute = THREE.BufferAttribute | THREE.InterleavedBufferAttribute

function fourValues(attribute: Attribute, vertex: number): number[] {
  return [attribute.getX(vertex), attribute.getY(vertex), attribute.getZ(vertex), attribute.getW(vertex)]
}

function mainBone(mesh: THREE.SkinnedMesh, vertex: number): string {
  const weights = fourValues(mesh.geometry.attributes.skinWeight, vertex)
  const bones = fourValues(mesh.geometry.attributes.skinIndex, vertex)
  return mesh.skeleton.bones[bones[weights.indexOf(Math.max(...weights))]]?.name ?? ''
}

function splitTail(mesh: THREE.SkinnedMesh, plane: THREE.Plane): (() => void) | null {
  const { geometry } = mesh
  const index = geometry.index
  if (!index || !mesh.skeleton.bones.some((bone) => FAR_TAIL_BONE.test(bone.name))) return null

  const rest: number[] = []
  const tail: number[] = []
  for (let i = 0; i < index.count; i += 3) {
    const face = [index.getX(i), index.getX(i + 1), index.getX(i + 2)]
    const target = face.every((vertex) => FAR_TAIL_BONE.test(mainBone(mesh, vertex))) ? tail : rest
    target.push(...face)
  }
  if (tail.length === 0) return null

  const originalMaterial = mesh.material
  const originalGroups = [...geometry.groups]
  const materials = Array.isArray(originalMaterial) ? originalMaterial : [originalMaterial]
  const clipped = materials.map((material) => {
    const copy = material.clone()
    copy.clippingPlanes = [plane]
    if (copy instanceof THREE.ShaderMaterial) copy.clipping = true
    return copy
  })

  geometry.setIndex([...rest, ...tail])
  geometry.clearGroups()
  materials.forEach((_, i) => {
    geometry.addGroup(0, rest.length, i)
    geometry.addGroup(rest.length, tail.length, materials.length + i)
  })
  mesh.material = [...materials, ...clipped]

  return () => {
    geometry.setIndex(index)
    geometry.groups = originalGroups
    mesh.material = originalMaterial
    for (const material of clipped) material.dispose()
  }
}

export function useTailBehindWindow(vrm: VRM | null, seatFromBottom: number | null) {
  const { gl, camera } = useThree()
  const plane = useRef(new THREE.Plane(new THREE.Vector3(0, 1, 0), NO_CLIP))

  useEffect(() => {
    if (!vrm) return
    gl.localClippingEnabled = true
    const restore: (() => void)[] = []
    vrm.scene.traverse((object) => {
      if (!(object instanceof THREE.SkinnedMesh)) return
      const undo = splitTail(object, plane.current)
      if (undo) restore.push(undo)
    })
    return () => restore.forEach((undo) => undo())
  }, [vrm, gl])

  useFrame(() => {
    if (seatFromBottom === null || !(camera instanceof THREE.PerspectiveCamera)) {
      plane.current.normal.set(0, 1, 0)
      plane.current.constant = NO_CLIP
      return
    }
    const slope = (2 * seatFromBottom - 1) * Math.tan(THREE.MathUtils.degToRad(camera.fov / 2))
    plane.current.normal.set(0, 1, slope).normalize()
    plane.current.constant = -plane.current.normal.dot(camera.position)
  })
}
