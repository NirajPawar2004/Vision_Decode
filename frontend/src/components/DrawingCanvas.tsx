import React, { useCallback, useEffect, useRef, useState } from 'react'
import { Download, Eraser, PenTool, Redo2, Sparkles, Trash2, Undo2, Upload } from 'lucide-react'
import { Button } from './ui/Primitives'

interface DrawingCanvasProps {
  onRecognizeBlob: (blob: Blob) => void
  isLoading?: boolean
  widthHint?: number
  heightHint?: number
  canvasHint?: string
}

export const DrawingCanvas: React.FC<DrawingCanvasProps> = ({
  onRecognizeBlob,
  isLoading = false,
  widthHint = 560,
  heightHint = 340,
  canvasHint = 'Draw neatly inside the laboratory canvas using mouse, touchpad, touch, or stylus.',
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null)
  const fileInputRef = useRef<HTMLInputElement | null>(null)
  const isDrawingRef = useRef(false)
  const lastPointRef = useRef<{ x: number; y: number } | null>(null)
  const historyRef = useRef<ImageData[]>([])
  const historyIdxRef = useRef<number>(-1)
  const debounceTimerRef = useRef<number | null>(null)

  const [brushSize, setBrushSize] = useState(14)
  const [tool, setTool] = useState<'pen' | 'eraser'>('pen')
  const [autoRecognize, setAutoRecognize] = useState(false)
  const [hasInk, setHasInk] = useState(false)
  const [canUndo, setCanUndo] = useState(false)
  const [canRedo, setCanRedo] = useState(false)

  const syncHistoryFlags = () => {
    setCanUndo(historyIdxRef.current > 0)
    setCanRedo(historyIdxRef.current < historyRef.current.length - 1)
  }

  const pushSnapshot = useCallback(() => {
    const canvas = canvasRef.current
    if (!canvas) return
    const ctx = canvas.getContext('2d', { willReadFrequently: true })
    if (!ctx) return
    const snap = ctx.getImageData(0, 0, canvas.width, canvas.height)
    historyRef.current = historyRef.current.slice(0, historyIdxRef.current + 1)
    historyRef.current.push(snap)
    if (historyRef.current.length > 30) {
      historyRef.current.shift()
    }
    historyIdxRef.current = historyRef.current.length - 1
    syncHistoryFlags()
  }, [])

  const fillBackground = useCallback(() => {
    const canvas = canvasRef.current
    if (!canvas) return
    const ctx = canvas.getContext('2d', { willReadFrequently: true })
    if (!ctx) return
    ctx.fillStyle = '#090D16'
    ctx.fillRect(0, 0, canvas.width, canvas.height)
  }, [])

  useEffect(() => {
    const canvas = canvasRef.current
    if (!canvas) return
    const dpr = Math.min(window.devicePixelRatio || 1, 2)
    canvas.width = Math.round(widthHint * dpr)
    canvas.height = Math.round(heightHint * dpr)
    fillBackground()
    historyRef.current = []
    historyIdxRef.current = -1
    pushSnapshot()
    setHasInk(false)
  }, [fillBackground, heightHint, pushSnapshot, widthHint])

  const emitCanvasBlob = useCallback(() => {
    const canvas = canvasRef.current
    if (!canvas) return
    canvas.toBlob((blob) => {
      if (blob) onRecognizeBlob(blob)
    }, 'image/png')
  }, [onRecognizeBlob])

  const scheduleAutoRecognize = useCallback(() => {
    if (!autoRecognize) return
    if (debounceTimerRef.current) window.clearTimeout(debounceTimerRef.current)
    debounceTimerRef.current = window.setTimeout(() => {
      emitCanvasBlob()
    }, 550)
  }, [autoRecognize, emitCanvasBlob])

  const getPointerPos = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const canvas = canvasRef.current!
    const rect = canvas.getBoundingClientRect()
    const scaleX = canvas.width / rect.width
    const scaleY = canvas.height / rect.height
    return {
      x: (e.clientX - rect.left) * scaleX,
      y: (e.clientY - rect.top) * scaleY,
    }
  }

  const drawSegment = (from: { x: number; y: number }, to: { x: number; y: number }) => {
    const canvas = canvasRef.current
    if (!canvas) return
    const ctx = canvas.getContext('2d', { willReadFrequently: true })
    if (!ctx) return
    const dpr = Math.min(window.devicePixelRatio || 1, 2)
    ctx.strokeStyle = tool === 'eraser' ? '#090D16' : '#F8FAFC'
    ctx.lineWidth = brushSize * dpr * (tool === 'eraser' ? 1.8 : 1)
    ctx.lineCap = 'round'
    ctx.lineJoin = 'round'
    ctx.beginPath()
    ctx.moveTo(from.x, from.y)
    ctx.lineTo(to.x, to.y)
    ctx.stroke()
  }

  const handlePointerDown = (e: React.PointerEvent<HTMLCanvasElement>) => {
    e.currentTarget.setPointerCapture(e.pointerId)
    isDrawingRef.current = true
    const pt = getPointerPos(e)
    lastPointRef.current = pt
    drawSegment(pt, { x: pt.x + 0.01, y: pt.y + 0.01 })
    if (tool === 'pen') setHasInk(true)
  }

  const handlePointerMove = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (!isDrawingRef.current || !lastPointRef.current) return
    const pt = getPointerPos(e)
    drawSegment(lastPointRef.current, pt)
    lastPointRef.current = pt
  }

  const finishStroke = () => {
    if (!isDrawingRef.current) return
    isDrawingRef.current = false
    lastPointRef.current = null
    pushSnapshot()
    scheduleAutoRecognize()
  }

  const handleUndo = () => {
    if (historyIdxRef.current <= 0) return
    const canvas = canvasRef.current
    const ctx = canvas?.getContext('2d', { willReadFrequently: true })
    if (!canvas || !ctx) return
    historyIdxRef.current -= 1
    ctx.putImageData(historyRef.current[historyIdxRef.current], 0, 0)
    syncHistoryFlags()
    if (historyIdxRef.current === 0) setHasInk(false)
    scheduleAutoRecognize()
  }

  const handleRedo = () => {
    if (historyIdxRef.current >= historyRef.current.length - 1) return
    const canvas = canvasRef.current
    const ctx = canvas?.getContext('2d', { willReadFrequently: true })
    if (!canvas || !ctx) return
    historyIdxRef.current += 1
    ctx.putImageData(historyRef.current[historyIdxRef.current], 0, 0)
    syncHistoryFlags()
    setHasInk(true)
    scheduleAutoRecognize()
  }

  const handleClear = () => {
    fillBackground()
    pushSnapshot()
    setHasInk(false)
  }

  const handleUploadImage = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0]
    if (!file) return
    onRecognizeBlob(file)
    // Also render preview onto canvas
    const url = URL.createObjectURL(file)
    const img = new Image()
    img.onload = () => {
      const canvas = canvasRef.current
      const ctx = canvas?.getContext('2d', { willReadFrequently: true })
      if (canvas && ctx) {
        ctx.fillStyle = '#FFFFFF'
        ctx.fillRect(0, 0, canvas.width, canvas.height)
        const scale = Math.min(canvas.width / img.width, canvas.height / img.height)
        const dw = img.width * scale
        const dh = img.height * scale
        ctx.drawImage(img, (canvas.width - dw) / 2, (canvas.height - dh) / 2, dw, dh)
        pushSnapshot()
        setHasInk(true)
      }
      URL.revokeObjectURL(url)
    }
    img.src = url
    e.target.value = ''
  }

  const handleDownload = () => {
    const canvas = canvasRef.current
    if (!canvas) return
    const link = document.createElement('a')
    link.download = `decode_vision_canvas_${Date.now()}.png`
    link.href = canvas.toDataURL('image/png')
    link.click()
  }

  return (
    <div className="space-y-3">
      {/* Toolbar */}
      <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border bg-surface-elevated p-2.5">
        <div className="flex flex-wrap items-center gap-1.5">
          <Button
            type="button"
            size="sm"
            variant={tool === 'pen' ? 'primary' : 'outline'}
            onClick={() => setTool('pen')}
          >
            <PenTool className="h-3.5 w-3.5" /> Pen
          </Button>
          <Button
            type="button"
            size="sm"
            variant={tool === 'eraser' ? 'primary' : 'outline'}
            onClick={() => setTool('eraser')}
          >
            <Eraser className="h-3.5 w-3.5" /> Eraser
          </Button>
          <Button type="button" size="sm" variant="outline" onClick={handleUndo} disabled={!canUndo} title="Undo">
            <Undo2 className="h-3.5 w-3.5" />
          </Button>
          <Button type="button" size="sm" variant="outline" onClick={handleRedo} disabled={!canRedo} title="Redo">
            <Redo2 className="h-3.5 w-3.5" />
          </Button>
          <Button type="button" size="sm" variant="outline" onClick={handleClear} title="Clear canvas">
            <Trash2 className="h-3.5 w-3.5" /> Clear
          </Button>
        </div>

        <div className="flex items-center gap-3">
          <label className="flex items-center gap-2 text-xs text-ink-secondary">
            <span>Brush</span>
            <input
              type="range"
              min={4}
              max={32}
              value={brushSize}
              onChange={(e) => setBrushSize(Number(e.target.value))}
              className="w-20 accent-accent-cyan"
            />
            <span className="w-5 font-mono text-ink-primary">{brushSize}</span>
          </label>
        </div>
      </div>

      {/* Interactive Pointer-Events Canvas */}
      <div className="relative overflow-hidden rounded-xl border-2 border-dashed border-slate-700/70 bg-[#090D16]">
        <canvas
          ref={canvasRef}
          onPointerDown={handlePointerDown}
          onPointerMove={handlePointerMove}
          onPointerUp={finishStroke}
          onPointerCancel={finishStroke}
          className="block w-full touch-none cursor-crosshair select-none"
          style={{ aspectRatio: `${widthHint} / ${heightHint}` }}
        />
        {!hasInk && (
          <div className="pointer-events-none absolute inset-0 flex items-center justify-center p-6 text-center">
            <span className="text-xs text-slate-500">{canvasHint}</span>
          </div>
        )}
      </div>

      {/* Action Footer */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap items-center gap-2">
          <input
            ref={fileInputRef}
            type="file"
            accept=".png,.jpg,.jpeg,.bmp,.pdf"
            onChange={handleUploadImage}
            className="hidden"
          />
          <Button type="button" size="sm" variant="outline" onClick={() => fileInputRef.current?.click()}>
            <Upload className="h-3.5 w-3.5" /> Upload Image
          </Button>
          <Button type="button" size="sm" variant="outline" onClick={handleDownload}>
            <Download className="h-3.5 w-3.5" /> Download PNG
          </Button>
          <label className="ml-1 flex items-center gap-2 text-xs text-ink-secondary cursor-pointer select-none">
            <input
              type="checkbox"
              checked={autoRecognize}
              onChange={(e) => setAutoRecognize(e.target.checked)}
              className="rounded accent-accent-cyan"
            />
            Auto-Recognize
          </label>
        </div>

        <Button type="button" onClick={emitCanvasBlob} disabled={isLoading}>
          <Sparkles className="h-4 w-4" />
          {isLoading ? 'Recognizing...' : 'Recognize'}
        </Button>
      </div>
    </div>
  )
}
