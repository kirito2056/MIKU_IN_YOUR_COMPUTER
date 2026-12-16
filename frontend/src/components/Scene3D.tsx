import { Canvas } from '@react-three/fiber'
import { MikuModel } from './MikuModel'

export const FEET_FROM_BOTTOM = 0.03
export const HEAD_FROM_BOTTOM = 0.72
export const SEAT_FROM_BOTTOM = 0.31

const CAMERA_Y = 0.25
const CAMERA_Z = 2.2
const CAMERA_FOV = 35
const MODEL_Y = CAMERA_Y - CAMERA_Z * Math.tan((CAMERA_FOV / 2) * (Math.PI / 180)) * (1 - 2 * FEET_FROM_BOTTOM)

export function Scene3D({
  onMotionSelect,
  perched = false,
}: {
  onMotionSelect?: (motionName: string) => void
  perched?: boolean
}) {
  return (
    <Canvas
      camera={{ position: [0, CAMERA_Y, CAMERA_Z], rotation: [0, 0, 0], fov: CAMERA_FOV }}
      gl={{ alpha: true, antialias: true }}
      dpr={[1, 1.5]}
      style={{ width: '100%', height: '100%', background: 'transparent' }}
    >
      <ambientLight intensity={0.8} />
        <directionalLight position={[2, 4, 3]} intensity={1.2} castShadow />
        <directionalLight position={[-2, 2, 2]} intensity={0.5} />
        <group position={[0, MODEL_Y, 0]} scale={0.5} rotation={[0, Math.PI, 0]}>
          <MikuModel onMotionSelect={onMotionSelect} perched={perched} seatFromBottom={SEAT_FROM_BOTTOM} />
        </group>
    </Canvas>
  )
}
