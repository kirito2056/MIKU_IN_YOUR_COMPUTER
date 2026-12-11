import motionData from './motions.json'

export type MotionGroup = 'idle' | 'talk' | 'special'

export type Motion = {
  file?: string
  name: string
  action?: string
  description: string
  cue: string
  groups: MotionGroup[]
}

export const MOTIONS = motionData as Motion[]

export function pickMotion(group: MotionGroup, except: number | null): number {
  const pool = MOTIONS.flatMap((motion, i) => (motion.groups.includes(group) ? [i] : []))
  const candidates = pool.filter((i) => i !== except)
  const from = candidates.length > 0 ? candidates : pool
  return from[Math.floor(Math.random() * from.length)]
}
