import React, { useState } from 'react'
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { Hash } from 'lucide-react'
import { apiRequest } from '@/services/api'
import type { DigitRecognitionResponse } from '@/types/api'
import { DrawingCanvas } from '@/components/DrawingCanvas'
import { Badge, Card, EmptyState, ErrorAlert } from '@/components/ui/Primitives'

export const DigitRecognitionPage: React.FC = () => {
  const [loading, setLoading] = useState(false)
  const [result, setResult] = useState<DigitRecognitionResponse | null>(null)
  const [error, setError] = useState<string | null>(null)

  const handleRecognize = async (blob: Blob) => {
    setLoading(true)
    setError(null)
    try {
      const fd = new FormData()
      fd.append('file', blob, 'digit.png')
      const res = await apiRequest<DigitRecognitionResponse>('/recognition/digit', {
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
        <Badge tone="cyan">Text &amp; Character Recognition · Mode 1</Badge>
        <h1 className="mt-1.5 text-2xl font-bold text-ink-primary">Digit Classification (0–9 &amp; Multi-Digit)</h1>
        <p className="text-sm text-ink-secondary">
          Draw a single digit or multi-digit number. Connected-component segmentation isolates individual 28×28 MNIST-normalized digits.
        </p>
      </div>

      {error && <ErrorAlert title="Recognition Notice" message={error} />}

      <div className="grid gap-6 lg:grid-cols-12">
        <Card className="lg:col-span-6">
          <h2 className="mb-3 text-base font-bold text-ink-primary">Interactive Drawing Canvas</h2>
          <DrawingCanvas
            onRecognizeBlob={handleRecognize}
            isLoading={loading}
            canvasHint="Draw one digit (e.g. 7) or multiple digits side by side (e.g. 2026)."
          />
        </Card>

        <Card className="lg:col-span-6 space-y-5">
          <h2 className="text-base font-bold text-ink-primary">Real-Time Recognition Results</h2>

          {!result ? (
            <EmptyState
              icon={<Hash className="h-6 w-6" />}
              title="No Digit Recognized Yet"
              description="Draw on the canvas or upload an image to inspect predicted digits, 28×28 normalized tensor preview, and class probabilities."
            />
          ) : (
            <div className="space-y-5">
              <div className="flex items-center justify-between rounded-xl border bg-surface-elevated p-4">
                <div>
                  <div className="text-xs text-ink-muted">
                    {result.is_multi_digit ? 'Segmented Number' : 'Predicted Digit'}
                  </div>
                  <div className="font-mono text-5xl font-bold text-accent-cyan tracking-wider">
                    {result.predicted_text}
                  </div>
                </div>
                <div className="text-right space-y-1">
                  <div className="font-mono text-xl font-bold text-emerald-400">
                    {(result.confidence * 100).toFixed(1)}%
                  </div>
                  <div className="text-[11px] text-ink-muted">
                    {result.latency_ms.toFixed(1)} ms · {result.execution_device}
                  </div>
                  <div className="text-[11px] text-ink-muted">{result.model_name}</div>
                </div>
              </div>

              {/* Segments & 28x28 Preview */}
              <div className="space-y-2">
                <div className="text-xs font-semibold text-ink-secondary">
                  Preprocessed 28×28 Input{result.segments.length > 1 ? 's' : ''}
                </div>
                <div className="flex flex-wrap gap-3">
                  {result.segments.map((seg) => (
                    <div key={seg.index} className="rounded-lg border bg-surface-elevated p-2 text-center">
                      <img
                        src={seg.preprocessed_base64}
                        alt={`Digit ${seg.predicted_digit}`}
                        className="mx-auto h-16 w-16 rounded border bg-black image-pixelated"
                      />
                      <div className="mt-1 font-mono text-xs font-bold text-ink-primary">
                        {seg.predicted_digit}{' '}
                        <span className="text-ink-muted">({(seg.confidence * 100).toFixed(0)}%)</span>
                      </div>
                    </div>
                  ))}
                </div>
              </div>

              {/* Probability Distribution */}
              {result.all_probabilities.length > 0 && (
                <div>
                  <div className="mb-2 text-xs font-semibold text-ink-secondary">
                    Class Probability Distribution {result.is_multi_digit ? '(First Segment)' : '(0–9)'}
                  </div>
                  <div className="h-44 w-full">
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart
                        data={result.all_probabilities.map((p) => ({
                          digit: p.label,
                          percent: Number((p.probability * 100).toFixed(2)),
                        }))}
                      >
                        <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.15)" />
                        <XAxis dataKey="digit" stroke="#94a3b8" fontSize={11} />
                        <YAxis domain={[0, 100]} stroke="#94a3b8" fontSize={11} />
                        <Tooltip />
                        <Bar dataKey="percent" name="Probability %" fill="#22D3EE" radius={[4, 4, 0, 0]} isAnimationActive={false} />
                      </BarChart>
                    </ResponsiveContainer>
                  </div>
                </div>
              )}
            </div>
          )}
        </Card>
      </div>
    </div>
  )
}
