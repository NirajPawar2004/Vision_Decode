import React, { useState } from 'react'
import { Info, Type } from 'lucide-react'
import { apiRequest } from '@/services/api'
import type { CharacterRecognitionResponse } from '@/types/api'
import { DrawingCanvas } from '@/components/DrawingCanvas'
import { Badge, Card, EmptyState, ErrorAlert } from '@/components/ui/Primitives'

export const CharacterRecognitionPage: React.FC = () => {
  const [loading, setLoading] = useState(false)
  const [result, setResult] = useState<CharacterRecognitionResponse | null>(null)
  const [error, setError] = useState<string | null>(null)

  const handleRecognize = async (blob: Blob) => {
    setLoading(true)
    setError(null)
    try {
      const fd = new FormData()
      fd.append('file', blob, 'character.png')
      const res = await apiRequest<CharacterRecognitionResponse>('/recognition/character', {
        method: 'POST',
        body: fd,
      })
      setResult(res)
    } catch (err) {
      setError((err as Error).message)
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className="space-y-6">
      <div>
        <Badge tone="cyan">Text &amp; Character Recognition · Mode 2</Badge>
        <h1 className="mt-1.5 text-2xl font-bold text-ink-primary">
          Character Classification (Case-Sensitive A–Z, a–z)
        </h1>
        <p className="text-sm text-ink-secondary">
          Powered by CharacterResNetLight trained on the 52 letter classes of EMNIST ByClass with upright normalization.
        </p>
      </div>

      {error && <ErrorAlert title="Character Recognition Error" message={error} />}

      <div className="grid gap-6 lg:grid-cols-12">
        <Card className="lg:col-span-6">
          <h2 className="mb-3 text-base font-bold text-ink-primary">Interactive Drawing Canvas</h2>
          <DrawingCanvas
            onRecognizeBlob={handleRecognize}
            isLoading={loading}
            canvasHint="Draw a single uppercase (A–Z) or lowercase (a–z) English letter."
          />
        </Card>

        <Card className="lg:col-span-6 space-y-5">
          <h2 className="text-base font-bold text-ink-primary">Classification Output</h2>

          {!result ? (
            <EmptyState
              icon={<Type className="h-6 w-6" />}
              title="No Character Classified Yet"
              description="Draw an English letter on the canvas to view top-5 class probabilities, case prediction, and ambiguity insights."
            />
          ) : (
            <div className="space-y-5">
              <div className="flex items-center justify-between rounded-xl border bg-surface-elevated p-4">
                <div className="flex items-center gap-4">
                  <div className="flex h-20 w-20 items-center justify-center rounded-xl border bg-surface-canvas font-mono text-5xl font-bold text-accent-cyan">
                    {result.predicted_character}
                  </div>
                  <div>
                    <Badge tone={result.case_type === 'uppercase' ? 'blue' : 'violet'}>
                      {result.case_type}
                    </Badge>
                    <div className="mt-1.5 text-xs text-ink-muted">{result.model_name}</div>
                    <div className="text-xs text-ink-muted">
                      {result.latency_ms.toFixed(1)} ms · {result.execution_device}
                    </div>
                  </div>
                </div>
                <div className="font-mono text-2xl font-bold text-emerald-400">
                  {(result.confidence * 100).toFixed(1)}%
                </div>
              </div>

              {result.ambiguity_note && (
                <div className="flex items-start gap-2 rounded-xl border border-amber-500/30 bg-amber-500/10 p-3 text-xs text-amber-200">
                  <Info className="h-4 w-4 shrink-0 text-amber-400 mt-0.5" />
                  <span>{result.ambiguity_note}</span>
                </div>
              )}

              <div className="grid gap-4 sm:grid-cols-3 items-start">
                <div className="rounded-xl border bg-surface-elevated p-3 text-center">
                  <div className="mb-2 text-xs font-semibold text-ink-secondary">28×28 Normalized</div>
                  <img
                    src={result.preprocessed_preview_base64}
                    alt="Preprocessed character"
                    className="mx-auto h-20 w-20 rounded border bg-black"
                  />
                </div>

                <div className="sm:col-span-2 space-y-2">
                  <div className="text-xs font-semibold text-ink-secondary">Top-5 Predictions</div>
                  {result.top_predictions.map((p) => (
                    <div key={p.label} className="space-y-1 text-xs">
                      <div className="flex justify-between font-mono">
                        <span className="font-bold text-ink-primary">{p.label}</span>
                        <span className="text-ink-secondary">{(p.probability * 100).toFixed(2)}%</span>
                      </div>
                      <div className="h-1.5 w-full rounded-full bg-surface-elevated overflow-hidden">
                        <div
                          className="h-full bg-accent-cyan"
                          style={{ width: `${Math.max(1, p.probability * 100)}%` }}
                        />
                      </div>
                    </div>
                  ))}
                </div>
              </div>

              <div className="rounded-xl border bg-surface-elevated p-3 text-xs text-ink-secondary">
                <strong className="text-ink-primary">Known Ambiguous Pairs:</strong> Isolated shapes such as{' '}
                <code className="font-mono">O/0</code>, <code className="font-mono">I/l</code>,{' '}
                <code className="font-mono">S/5</code>, <code className="font-mono">Z/2</code>, and same-shape
                case pairs (<code className="font-mono">C/c</code>, <code className="font-mono">O/o</code>,{' '}
                <code className="font-mono">S/s</code>, <code className="font-mono">W/w</code>) inherently overlap
                without surrounding word context.
              </div>
            </div>
          )}
        </Card>
      </div>
    </div>
  )
}
