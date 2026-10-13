import motionData from './motions.json'

export type MotionGroup = 'idle' | 'talk' | 'special'

export type Motion = {
  file: string
  name: string
  action?: string
  description: string
  cue: string
  groups: MotionGroup[]
  inPlace: boolean
}

export const MOTIONS = motionData as Motion[]

export function motionPool(group: MotionGroup, perched: boolean): number[] {
  return MOTIONS.flatMap((motion, i) =>
    motion.groups.includes(group) && (!perched || motion.inPlace) ? [i] : [],
  )
}

export function pickMotion(group: MotionGroup, perched: boolean, except: number | null): number {
  const pool = motionPool(group, perched)
  const candidates = pool.filter((i) => i !== except)
  const from = candidates.length > 0 ? candidates : pool
  return from[Math.floor(Math.random() * from.length)]
}

export function pickTalkMotion(name: string | null, perched: boolean, except: number | null): number {
  const index = MOTIONS.findIndex((motion) => motion.name === name)
  if (index >= 0 && (!perched || MOTIONS[index].inPlace)) return index
  return pickMotion('talk', perched, except)
}
