export type MotionGroup = 'idle' | 'talk' | 'special'

export type Motion = {
  file: string
  name: string
  description: string
  groups: MotionGroup[]
  inPlace: boolean
}

export const MOTIONS: Motion[] = [
  {
    file: 'VRMA_01.vrma',
    name: 'turn',
    description: '몸을 옆으로 크게 돌린다',
    groups: ['special'],
    inPlace: false,
  },
  {
    file: 'VRMA_02.vrma',
    name: 'squat',
    description: '쪼그려 앉았다가 일어난다',
    groups: ['special'],
    inPlace: false,
  },
  {
    file: 'VRMA_03.vrma',
    name: 'gesture_right',
    description: '오른손을 얼굴 옆으로 들어 브이하며 왼다리를 꼬고 선다',
    groups: ['idle', 'talk'],
    inPlace: true,
  },
  {
    file: 'VRMA_04.vrma',
    name: 'gesture_right_wide',
    description: '다리를 모으고 오른손을 얼굴 옆으로 들어 손가락 총을 쏜다',
    groups: ['idle', 'talk'],
    inPlace: true,
  },
  {
    file: 'VRMA_05.vrma',
    name: 'spin',
    description: '양팔을 움직이며 몸을 뒤로 돌린다',
    groups: ['special'],
    inPlace: false,
  },
  {
    file: 'VRMA_06.vrma',
    name: 'hand_on_hip',
    description: '왼손을 허리에 얹고 몸을 살짝 틀며 발을 벌려 선다',
    groups: ['idle', 'talk'],
    inPlace: false,
  },
  {
    file: 'VRMA_07.vrma',
    name: 'arms_wide',
    description: '무릎을 굽히며 양팔을 크게 벌린다',
    groups: ['special'],
    inPlace: false,
  },
]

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
