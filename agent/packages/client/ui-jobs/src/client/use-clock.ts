/** Second-resolution clock for elapsed times. */
import { useEffect, useState } from 'react'

/**
 * Sample the clock once a second while something on screen is moving.
 * @param running - whether any shown duration still grows.
 * @returns the latest sample in epoch milliseconds.
 */
export function useClock(running: boolean): number {
  const [now, setNow] = useState(() => Date.now())
  useEffect(() => {
    if (!running) return
    setNow(Date.now())
    const timer = setInterval(() => { setNow(Date.now()) }, 1_000)
    return () => { clearInterval(timer) }
  }, [running])
  return now
}
