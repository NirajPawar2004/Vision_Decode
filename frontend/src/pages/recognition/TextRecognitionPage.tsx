import React, { useState } from 'react'
import { Check, Copy, Download, FileText } from 'lucide-react'
import { apiRequest, getApiBaseUrl, getSessionToken } from '@/services/api'
import { useEngine } from '@/store/EngineContext'
import type { TextRecognitionResponse } from '@/types/api'
import { DrawingCanvas } from '@/components/DrawingCanvas'
import { Badge, Button, Card, EmptyState, ErrorAlert } from '@/components/ui/Primitives'

export const TextRecognitionPage: React.FC = () => {
  const { pushToast } = useEngine()
  const [loading, setLoading] = useState(false)
  const [result, setResult] = useState<TextRecognitionResponse | null>(null)
  const [editableText, setEditableText] = useState('')
  const [copied, setCopied] = useState(false)
  const [error, setError] = useState<string | null>(null)

  const handleRecognize = async (blob: Blob) => {
    setLoading(true)
    setError(null)
    try {
      const fd = new FormData()
      fd.append('file', blob, 'handwriting_text.png')
      const res = await apiRequest<TextRecognitionResponse>('/recognition/text', {
        method: 'POST',
        body: fd,
        timeoutMs: 120000,
      })
      setResult(res)
      setEditableText(res.recognized_text)
    } catch (err) {
      setError((err as Error).message)
    } finally {
      setLoading(false)
    }
  }

  const handleCopy = async () => {
    if (!editableText) return
    await navigator.clipboard.writeText(editableText)
    setCopied(true)
    setTimeout(() => setCopied(false), 1800)
  }

  const handleExport = async (format: 'txt' | 'docx' | 'pdf') => {
    if (!editableText.trim()) return
    try {
      const token = getSessionToken()
      const resp = await fetch(`${getApiBaseUrl()}/recognition/text/export`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          ...(token ? { 'X-Decode-Session': token } : {}),
        },
        body: JSON.stringify({
          text: editableText,
          format,
          title: 'Decode Vision Handwritten Text Recognition',
        }),
      })
      if (!resp.ok) throw new Error('Export failed')
      const blob = await resp.blob()
      const url = URL.createObjectURL(blob)
      const a = document.createElement('a')
      a.href = url
      a.download = `decode_vision_text.${format}`
      a.click()
      URL.revokeObjectURL(url)
      pushToast({ type: 'success', title: `Exported ${format.toUpperCase()}` })
    } catch (err) {
      setError((err as Error).message)
    }
  }

  return (
    <div className="space-y-6">
      <div>
        <Badge tone="cyan">Text &amp; Character Recognition · Mode 3</Badge>
        <h1 className="mt-1.5 text-2xl font-bold text-ink-primary">
          Word &amp; Text Recognition (Offline English HTR)
        </h1>
        <p className="text-sm text-ink-secondary">
          Write English words or short sentences or upload a handwritten note. Lines are segmented and decoded offline by TrOCR.
        </p>
      </div>

      {error && <ErrorAlert title="HTR Error" message={error} />}

      <div className="grid gap-6 lg:grid-cols-12">
        <Card className="lg:col-span-6">
          <h2 className="mb-3 text-base font-bold text-ink-primary">Handwriting Canvas / Image Upload</h2>
          <DrawingCanvas
            widthHint={680}
            heightHint={360}
            onRecognizeBlob={handleRecognize}
            isLoading={loading}
            canvasHint="Write an English word or short sentence clearly across one or more lines."
          />
        </Card>

        <Card className="lg:col-span-6 space-y-4">
          <div className="flex items-center justify-between">
            <h2 className="text-base font-bold text-ink-primary">Recognized Text &amp; Export</h2>
            {result && (
              <span className="font-mono text-xs text-ink-muted">
                {result.latency_ms.toFixed(1)} ms · {result.execution_device}
              </span>
            )}
          </div>

          {!result ? (
            <EmptyState
              icon={<FileText className="h-6 w-6" />}
              title="No Text Decoded Yet"
              description="Write on the canvas or upload a handwritten image to transcribe English text and export as TXT, DOCX, or PDF."
            />
          ) : (
            <div className="space-y-4">
              <div>
                <label className="block text-xs font-medium text-ink-secondary mb-1">
                  Editable Recognized Output (English)
                </label>
                <textarea
                  rows={5}
                  value={editableText}
                  onChange={(e) => setEditableText(e.target.value)}
                  className="w-full rounded-xl border bg-surface-canvas p-3 font-mono text-sm text-ink-primary focus:border-accent-cyan focus:outline-none"
                />
              </div>

              <div className="flex flex-wrap gap-2">
                <Button size="sm" variant="outline" onClick={() => void handleCopy()}>
                  {copied ? <Check className="h-3.5 w-3.5 text-emerald-400" /> : <Copy className="h-3.5 w-3.5" />}
                  {copied ? 'Copied' : 'Copy Text'}
                </Button>
                <Button size="sm" variant="outline" onClick={() => void handleExport('txt')}>
                  <Download className="h-3.5 w-3.5" /> TXT
                </Button>
                <Button size="sm" variant="outline" onClick={() => void handleExport('docx')}>
                  <Download className="h-3.5 w-3.5" /> DOCX
                </Button>
                <Button size="sm" variant="outline" onClick={() => void handleExport('pdf')}>
                  <Download className="h-3.5 w-3.5" /> PDF
                </Button>
              </div>

              <div className="rounded-lg border bg-surface-elevated p-2.5 text-[11px] text-ink-secondary">
                {result.score_note}
              </div>

              {result.lines.length > 0 && (
                <div className="space-y-2 max-h-48 overflow-y-auto">
                  <div className="text-xs font-semibold text-ink-secondary">
                    Segmented Line Detections ({result.line_count})
                  </div>
                  {result.lines.map((ln) => (
                    <div
                      key={ln.line_index}
                      className="flex items-center justify-between gap-3 rounded-lg border bg-surface-elevated p-2 text-xs"
                    >
                      <img src={ln.preview_base64} alt={`Line ${ln.line_index + 1}`} className="h-10 rounded border bg-white" />
                      <div className="flex-1 font-mono text-ink-primary truncate">{ln.text || '(blank)'}</div>
                      {ln.token_confidence != null && (
                        <span className="font-mono text-accent-cyan">
                          {(ln.token_confidence * 100).toFixed(1)}%
                        </span>
                      )}
                    </div>
                  ))}
                </div>
              )}
            </div>
          )}
        </Card>
      </div>
    </div>
  )
}
