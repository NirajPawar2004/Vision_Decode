import React, { useRef, useState } from 'react'
import { AlertTriangle, Dna, FileUp, Search, ShieldCheck, ShieldX } from 'lucide-react'
import { apiRequest } from '@/services/api'
import type { DNAIdentifyResponse } from '@/types/api'
import { Badge, Button, Card, EmptyState, ErrorAlert } from '@/components/ui/Primitives'

export const CheckDnaPage: React.FC = () => {
  const [selectedFile, setSelectedFile] = useState<File | null>(null)
  const [localPreview, setLocalPreview] = useState<string | null>(null)
  const [threshold, setThreshold] = useState<string>('')
  const [loading, setLoading] = useState(false)
  const [result, setResult] = useState<DNAIdentifyResponse | null>(null)
  const [error, setError] = useState<string | null>(null)
  const fileRef = useRef<HTMLInputElement | null>(null)

  const handleSelectFile = (file: File | undefined) => {
    if (!file) return
    setSelectedFile(file)
    setResult(null)
    setError(null)
    if (file.type.startsWith('image/')) {
      setLocalPreview(URL.createObjectURL(file))
    } else {
      setLocalPreview(null)
    }
  }

  const handleAnalyze = async () => {
    if (!selectedFile) return
    setLoading(true)
    setError(null)
    try {
      const fd = new FormData()
      fd.append('file', selectedFile)
      if (threshold.trim()) {
        fd.append('threshold', threshold.trim())
      }
      const res = await apiRequest<DNAIdentifyResponse>('/dna/identify', {
        method: 'POST',
        body: fd,
        timeoutMs: 90000,
      })
      setResult(res)
    } catch (err) {
      setError((err as Error).message)
    } finally {
      setLoading(false)
    }
  }

  const outcomeTone = (o: DNAIdentifyResponse['outcome']) => {
    if (o === 'Likely Registered Writer') return 'emerald'
    if (o === 'Low Confidence Match') return 'amber'
    if (o === 'Unknown / Unregistered Writer') return 'red'
    return 'neutral'
  }

  return (
    <div className="space-y-6">
      <div>
        <Badge tone="violet">Handwriting DNA · Module G</Badge>
        <h1 className="mt-1.5 text-2xl font-bold text-ink-primary">Check Writing DNA</h1>
        <p className="text-sm text-ink-secondary">
          Compare an unknown handwriting page against trained writer centroids with calibrated open-set rejection.
        </p>
      </div>

      {error && <ErrorAlert title="Identification Failed" message={error} />}

      <div className="grid gap-6 lg:grid-cols-12">
        {/* Left Panel: Input Handwriting */}
        <Card className="lg:col-span-6 space-y-4">
          <h2 className="text-base font-bold text-ink-primary">Input Handwriting Page</h2>

          <div className="rounded-xl border-2 border-dashed border-slate-700/70 bg-surface-elevated/40 p-6 text-center">
            <input
              ref={fileRef}
              type="file"
              accept=".png,.jpg,.jpeg,.bmp,.pdf"
              onChange={(e) => handleSelectFile(e.target.files?.[0])}
              className="hidden"
            />
            <FileUp className="mx-auto h-8 w-8 text-accent-violet" />
            <div className="mt-2 text-sm font-medium text-ink-primary">
              {selectedFile ? selectedFile.name : 'Upload an unknown handwritten image or PDF'}
            </div>
            <div className="mt-3 flex justify-center gap-2">
              <Button size="sm" variant="outline" onClick={() => fileRef.current?.click()}>
                {selectedFile ? 'Replace File' : 'Choose File'}
              </Button>
              {selectedFile && (
                <Button
                  size="sm"
                  variant="ghost"
                  onClick={() => {
                    setSelectedFile(null)
                    setLocalPreview(null)
                    setResult(null)
                  }}
                >
                  Clear
                </Button>
              )}
            </div>
          </div>

          <div className="flex flex-wrap items-end justify-between gap-3">
            <div className="w-56">
              <label className="block text-xs font-medium text-ink-secondary mb-1">
                Open-Set Threshold Override (optional)
              </label>
              <input
                type="number"
                step="0.02"
                min="0.30"
                max="0.98"
                value={threshold}
                onChange={(e) => setThreshold(e.target.value)}
                placeholder="Model calibrated default"
                className="w-full rounded-lg border bg-surface-canvas px-3 py-1.5 font-mono text-xs text-ink-primary"
              />
            </div>
            <Button onClick={handleAnalyze} disabled={!selectedFile || loading} variant="secondary">
              <Search className="h-4 w-4" />
              {loading ? 'Analyzing Handwriting...' : 'Start Handwriting Analysis'}
            </Button>
          </div>

          {(result?.original_preview_base64 || localPreview) && (
            <div className="grid gap-3 sm:grid-cols-2 pt-2">
              <div>
                <div className="mb-1 text-xs font-semibold text-ink-secondary">Original Preview</div>
                <img
                  src={result?.original_preview_base64 || localPreview || ''}
                  alt="Original handwriting"
                  className="rounded-lg border max-h-72 w-full object-contain bg-white"
                />
              </div>
              {result?.processed_preview_base64 && (
                <div>
                  <div className="mb-1 text-xs font-semibold text-ink-secondary">Preprocessed Result</div>
                  <img
                    src={result.processed_preview_base64}
                    alt="Preprocessed handwriting"
                    className="rounded-lg border max-h-72 w-full object-contain bg-white"
                  />
                </div>
              )}
            </div>
          )}
        </Card>

        {/* Right Panel: Analysis Result */}
        <Card className="lg:col-span-6 space-y-4">
          <h2 className="text-base font-bold text-ink-primary">Identification Analysis Result</h2>

          {!result ? (
            <EmptyState
              icon={<Dna className="h-6 w-6" />}
              title="Awaiting Handwriting Analysis"
              description="Upload a handwritten sample on the left and start analysis to inspect similarity scores, top-3 candidates, and open-set verification."
            />
          ) : (
            <div className="space-y-4">
              <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border bg-surface-elevated p-4">
                <div className="flex items-center gap-3">
                  {result.is_known_writer ? (
                    <ShieldCheck className="h-7 w-7 text-emerald-400" />
                  ) : (
                    <ShieldX className="h-7 w-7 text-amber-400" />
                  )}
                  <div>
                    <Badge tone={outcomeTone(result.outcome)}>{result.outcome}</Badge>
                    <div className="mt-1 text-lg font-bold text-ink-primary">
                      {result.most_likely_writer
                        ? result.most_likely_writer.full_name
                        : result.outcome}
                    </div>
                    {result.most_likely_writer && (
                      <div className="font-mono text-xs text-ink-muted">
                        ID: {result.most_likely_writer.writer_code}
                      </div>
                    )}
                  </div>
                </div>
                <div className="text-right font-mono">
                  <div className="text-xs text-ink-muted">Top Cosine Similarity</div>
                  <div className="text-2xl font-bold text-accent-cyan">
                    {(result.best_similarity * 100).toFixed(1)}%
                  </div>
                  <div className="text-[11px] text-ink-muted">
                    Threshold: {(result.open_set_threshold * 100).toFixed(1)}%
                  </div>
                </div>
              </div>

              {result.top_candidates.length > 0 && (
                <div className="space-y-2">
                  <div className="flex items-center justify-between text-xs">
                    <span className="font-semibold text-ink-primary">Top Registered Candidates</span>
                    <span className="text-ink-muted">{result.score_label}</span>
                  </div>
                  {result.top_candidates.map((c, idx) => (
                    <div key={c.writer_id} className="rounded-lg border bg-surface-elevated p-3 text-xs space-y-1.5">
                      <div className="flex items-center justify-between">
                        <span className="font-semibold text-ink-primary">
                          #{idx + 1} {c.full_name} ({c.writer_code})
                        </span>
                        <span className="font-mono text-accent-cyan">
                          Cosine: {(c.cosine_similarity * 100).toFixed(1)}% · Relative share: {c.relative_score_percent.toFixed(1)}%
                        </span>
                      </div>
                      <div className="h-1.5 w-full rounded-full bg-surface-canvas overflow-hidden">
                        <div
                          className="h-full bg-accent-violet"
                          style={{ width: `${Math.max(0, Math.min(100, c.cosine_similarity * 100))}%` }}
                        />
                      </div>
                    </div>
                  ))}
                </div>
              )}

              <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 text-xs">
                <div className="rounded-lg bg-surface-elevated p-2.5">
                  <div className="text-ink-muted">Model</div>
                  <div className="font-mono font-semibold truncate">{result.model_version}</div>
                </div>
                <div className="rounded-lg bg-surface-elevated p-2.5">
                  <div className="text-ink-muted">Device</div>
                  <div className="font-mono font-semibold">{result.execution_device}</div>
                </div>
                <div className="rounded-lg bg-surface-elevated p-2.5">
                  <div className="text-ink-muted">Quality</div>
                  <div className="font-mono font-semibold">
                    {String(result.input_quality.suitability || '—')}
                  </div>
                </div>
                <div className="rounded-lg bg-surface-elevated p-2.5">
                  <div className="text-ink-muted">Latency</div>
                  <div className="font-mono font-semibold">{result.processing_time_ms.toFixed(1)} ms</div>
                </div>
              </div>

              {Object.keys(result.handwriting_characteristics).length > 0 && (
                <div className="rounded-xl border bg-surface-elevated p-3 text-xs">
                  <div className="font-semibold text-ink-primary mb-2">Extracted Visual Handwriting Characteristics</div>
                  <div className="grid grid-cols-2 sm:grid-cols-3 gap-2 font-mono text-[11px] text-ink-secondary">
                    <div>Slant: {String(result.handwriting_characteristics.slant_angle_deg ?? '—')}°</div>
                    <div>Stroke Width: {String(result.handwriting_characteristics.stroke_width_px ?? '—')} px</div>
                    <div>Baseline: {String(result.handwriting_characteristics.baseline_consistency ?? '—')}%</div>
                    <div>Lines: {String(result.handwriting_characteristics.line_count ?? '—')}</div>
                    <div>Patches: {String(result.handwriting_characteristics.patch_count ?? '—')}</div>
                    <div>Skew: {String(result.handwriting_characteristics.skew_angle_deg ?? '—')}°</div>
                  </div>
                </div>
              )}

              <div className="flex items-start gap-2.5 rounded-xl border border-amber-500/30 bg-amber-500/10 p-3 text-xs text-amber-200">
                <AlertTriangle className="h-4 w-4 shrink-0 text-amber-400 mt-0.5" />
                <span>{result.disclaimer}</span>
              </div>
            </div>
          )}
        </Card>
      </div>
    </div>
  )
}
