import motionData from './motions.json'

export type MotionGroup = 'idle' | 'talk' | 'special'

export type Motion = {
  file?: string
  name: string
  action?: string
  description: string
  cue: string
  groups: MotionGroup[]
  idleCooldownMin?: [number, number]
}

export const MOTIONS = motionData as Motion[]

const nextIdleAt = new Map<number, number>()

function idleCooldownMs(motion: Motion): number {
  const [min, max] = motion.idleCooldownMin ?? [0, 0]
  return (min + Math.random() * (max - min)) * 60_000
}

function idleReady(index: number, now: number): boolean {
  const motion = MOTIONS[index]
  if (!motion.idleCooldownMin) return true
  let readyAt = nextIdleAt.get(index)
  if (readyAt === undefined) {
    readyAt = now + idleCooldownMs(motion)
    nextIdleAt.set(index, readyAt)
  }
  return now >= readyAt
}

export function pickMotion(group: MotionGroup, except: number | null, now = Date.now()): number {
  const all = MOTIONS.flatMap((motion, i) => (motion.groups.includes(group) ? [i] : []))
  const ready = group === 'idle' ? all.filter((i) => idleReady(i, now)) : all
  const pool = ready.length > 0 ? ready : all
  const candidates = pool.filter((i) => i !== except)
  const from = candidates.length > 0 ? candidates : pool
  const picked = from[Math.floor(Math.random() * from.length)]
  if (group === 'idle' && MOTIONS[picked].idleCooldownMin) {
    nextIdleAt.set(picked, now + idleCooldownMs(MOTIONS[picked]))
  }
  return picked
}
