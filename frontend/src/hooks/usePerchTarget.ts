import { useEffect, useState } from 'react'

export function usePerchTarget(): PerchTarget | null {
  const [target, setTarget] = useState<PerchTarget | null>(null)

  useEffect(() => window.miku?.onPerchTarget?.(setTarget), [])

  return target
}
