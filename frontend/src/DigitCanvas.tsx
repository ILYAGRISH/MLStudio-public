import { useEffect, useRef } from 'react'
import './latentExplorer.css'

/** Квадратная картинка 28×28 (плоский массив 784 значений 0..255) на чёрном фоне, width: 100%. */
export function Digit({ image }: { image: number[] }) {
  const ref = useRef<HTMLCanvasElement>(null)
  useEffect(() => {
    const ctx = ref.current?.getContext('2d')
    if (!ctx) return
    const img = ctx.createImageData(28, 28)
    for (let i = 0; i < 784; i++) {
      const v = Math.max(0, Math.min(255, Math.round(Number(image?.[i]) || 0)))
      img.data[i * 4] = v
      img.data[i * 4 + 1] = v
      img.data[i * 4 + 2] = v
      img.data[i * 4 + 3] = 255
    }
    ctx.putImageData(img, 0, 0)
  }, [image])
  return <canvas ref={ref} width={28} height={28} className="le12-digit" aria-hidden="true" />
}
