import { useEffect, useState } from 'react'

export default function FrameMeter() {
  const [text, setText] = useState('measuring...')

  useEffect(() => {
    let id = 0
    let frames = 0
    let worst = 0
    let last = performance.now()
    let start = last
    const tick = (now: number) => {
      frames++
      worst = Math.max(worst, now - last)
      last = now
      if (now - start >= 2000) {
        setText(`${((frames * 1000) / (now - start)).toFixed(0)} frames per second, slowest gap ${worst.toFixed(0)} ms`)
        frames = 0
        worst = 0
        start = now
      }
      id = requestAnimationFrame(tick)
    }
    id = requestAnimationFrame(tick)
    return () => cancelAnimationFrame(id)
  }, [])

  return <p className="note">{text}</p>
}
