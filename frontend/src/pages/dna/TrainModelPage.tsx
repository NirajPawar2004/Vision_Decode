import React, { useCallback, useEffect, useState } from 'react'
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import { Activity, Cpu, Play, Square, Terminal } from 'lucide-react'
import { apiRequest, getSessionToken, getWsBaseUrl } from '@/services/api'
import { useEngine } from '@/store/EngineContext'
import type { DatasetSummaryResponse, TrainingJobStatus } from '@/types/api'
import { Badge, Button, Card, ErrorAlert, ProgressBar } from '@/components/ui/Primitives'

export const TrainModelPage: React.FC = () => {
  const { pushToast, refreshEngine } = useEngine()
  const [summary, setSummary] = useState<DatasetSummaryResponse | null>(null)
  const [job, setJob] = useState<TrainingJobStatus | null>(null)
  const [modelType, setModelType] = useState<'both' | 'resnet18_metric' | 'svm_hog_lbp'>('both')
  const [epochs, setEpochs] = useState(25)
  const [batchSize, setBatchSize] = useState(16)
  const [learningRate, setLearningRate] = useState(0.001)
  const [device, setDevice] = useState<'auto' | 'cuda' | 'cpu'>('auto')
  const [useAmp, setUseAmp] = useState(true)
  const [error, setError] = useState<string | null>(null)
  const [starting, setStarting] = useState(false)

  const fetchSummaryAndLatest = useCallback(async () => {
    try {
      const [sumRes, latestRes] = await Promise.all([
        apiRequest<DatasetSummaryResponse>('/training/dataset-summary'),
        apiRequest<{ has_job: boolean; job: TrainingJobStatus | null }>('/training/latest'),
      ])
      setSummary(sumRes)
      if (latestRes.has_job && latestRes.job) {
        setJob(latestRes.job)
      }
    } catch (err) {
      setError((err as Error).message)
    }
  }, [])

  useEffect(() => {
    void fetchSummaryAndLatest()
  }, [fetchSummaryAndLatest])

  // Subscribe via WebSocket (with polling fallback) while a job is active
  useEffect(() => {
    if (!job || !['queued', 'preparing', 'running'].includes(job.status)) return

    const token = getSessionToken()
    let ws: WebSocket | null = null
    let pollTimer: number | null = null

    const startPolling = () => {
      pollTimer = window.setInterval(async () => {
        try {
          const updated = await apiRequest<TrainingJobStatus>(`/training/status/${job.job_id}`)
          setJob(updated)
          if (['completed', 'failed', 'cancelled'].includes(updated.status)) {
            if (pollTimer) window.clearInterval(pollTimer)
            void refreshEngine()
          }
        } catch {
          // ignore transient poll error
        }
      }, 1000)
    }

    if (token) {
      try {
        ws = new WebSocket(`${getWsBaseUrl()}/training/ws/${job.job_id}?token=${encodeURIComponent(token)}`)
        ws.onmessage = (evt) => {
          const data = JSON.parse(evt.data) as TrainingJobStatus
          setJob(data)
          if (['completed', 'failed', 'cancelled'].includes(data.status)) {
            void refreshEngine()
          }
        }
        ws.onerror = () => {
          startPolling()
        }
      } catch {
        startPolling()
      }
    } else {
      startPolling()
    }

    return () => {
      if (ws) ws.close()
      if (pollTimer) window.clearInterval(pollTimer)
    }
  }, [job?.job_id, job?.status, refreshEngine])

  const handleStart = async () => {
    setStarting(true)
    setError(null)
    try {
      const started = await apiRequest<TrainingJobStatus>('/training/start', {
        method: 'POST',
        body: JSON.stringify({
          model_type: modelType,
          epochs,
          batch_size: batchSize,
          learning_rate: learningRate,
          device,
          use_mixed_precision: useAmp,
        }),
      })
      setJob(started)
      pushToast({
        type: 'info',
        title: 'Training Started',
        description: `Job ${started.job_id} queued on ${started.device_requested.toUpperCase()} mode.`,
      })
    } catch (err) {
      setError((err as Error).message)
    } finally {
      setStarting(false)
    }
  }

  const handleCancel = async () => {
    if (!job) return
    try {
      const updated = await apiRequest<TrainingJobStatus>(`/training/cancel/${job.job_id}`, {
        method: 'POST',
      })
      setJob(updated)
    } catch (err) {
      setError((err as Error).message)
    }
  }

  const isRunning = Boolean(job && ['queued', 'preparing', 'running'].includes(job.status))

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <Badge tone="violet">Handwriting DNA · Module F</Badge>
          <h1 className="mt-1.5 text-2xl font-bold text-ink-primary">Train Handwriting DNA Model</h1>
          <p className="text-sm text-ink-secondary">
            Page-level 70/15/15 split training with ResNet-18 metric embeddings, HOG+LBP SVM baseline, and open-set threshold calibration.
          </p>
        </div>
        {job && (
          <Badge
            tone={
              job.status === 'completed'
                ? 'emerald'
                : job.status === 'failed'
                  ? 'red'
                  : job.status === 'cancelled'
                    ? 'amber'
                    : 'cyan'
            }
          >
            <Activity className="h-3.5 w-3.5" /> {job.status.toUpperCase()} · {job.device_used}
          </Badge>
        )}
      </div>

      {error && <ErrorAlert title="Training Error" message={error} />}

      {/* Dataset Summary + Configuration */}
      <div className="grid gap-6 lg:grid-cols-12">
        <Card className="lg:col-span-5 space-y-4">
          <h2 className="text-base font-bold text-ink-primary">Dataset Summary</h2>
          <div className="grid grid-cols-3 gap-3 text-center">
            <div className="rounded-lg bg-surface-elevated p-3">
              <div className="font-mono text-xl font-bold text-ink-primary">
                {summary?.eligible_writers ?? '—'}
              </div>
              <div className="text-[11px] text-ink-muted">Eligible Writers</div>
            </div>
            <div className="rounded-lg bg-surface-elevated p-3">
              <div className="font-mono text-xl font-bold text-ink-primary">
                {summary?.total_accepted_pages ?? '—'}
              </div>
              <div className="text-[11px] text-ink-muted">Accepted Pages</div>
            </div>
            <div className="rounded-lg bg-surface-elevated p-3">
              <div className="font-mono text-xl font-bold text-ink-primary">
                {summary?.total_segments ?? '—'}
              </div>
              <div className="text-[11px] text-ink-muted">Style Patches</div>
            </div>
          </div>

          {summary && !summary.can_train && summary.reason && (
            <div className="rounded-xl border border-amber-500/40 bg-amber-500/10 p-3 text-xs text-amber-200">
              {summary.reason}
            </div>
          )}

          {summary && summary.writers.length > 0 && (
            <div className="space-y-1.5 max-h-40 overflow-y-auto text-xs">
              {summary.writers.map((w) => (
                <div key={w.id} className="flex items-center justify-between rounded border bg-surface-elevated px-2.5 py-1.5">
                  <span className="font-medium text-ink-primary">{w.full_name}</span>
                  <div className="flex items-center gap-2">
                    <span className="font-mono text-ink-muted">{w.accepted_pages} pages</span>
                    <Badge tone={w.eligible ? 'emerald' : 'amber'}>
                      {w.eligible ? 'Eligible' : 'Incomplete'}
                    </Badge>
                  </div>
                </div>
              ))}
            </div>
          )}
        </Card>

        <Card className="lg:col-span-7 space-y-4">
          <h2 className="text-base font-bold text-ink-primary">Training Configuration</h2>
          <div className="grid gap-4 sm:grid-cols-2 text-xs">
            <div>
              <label className="block font-medium text-ink-secondary mb-1">Experiment Mode</label>
              <select
                value={modelType}
                onChange={(e) => setModelType(e.target.value as 'both' | 'resnet18_metric' | 'svm_hog_lbp')}
                className="w-full rounded-lg border bg-surface-canvas px-3 py-2 text-ink-primary"
              >
                <option value="both">ResNet-18 Metric + HOG/LBP SVM Baseline</option>
                <option value="resnet18_metric">ResNet-18 Metric Model Only</option>
                <option value="svm_hog_lbp">HOG + LBP + Geometric SVM Baseline Only</option>
              </select>
            </div>
            <div>
              <label className="block font-medium text-ink-secondary mb-1">Execution Device</label>
              <select
                value={device}
                onChange={(e) => setDevice(e.target.value as 'auto' | 'cuda' | 'cpu')}
                className="w-full rounded-lg border bg-surface-canvas px-3 py-2 text-ink-primary"
              >
                <option value="auto">Auto (Prefer Verified CUDA GPU)</option>
                <option value="cuda">Force CUDA GPU (Fallback if unavailable)</option>
                <option value="cpu">Force CPU Execution</option>
              </select>
            </div>
            <div>
              <label className="block font-medium text-ink-secondary mb-1">Epochs (Default 25)</label>
              <input
                type="number"
                min={3}
                max={100}
                value={epochs}
                onChange={(e) => setEpochs(Number(e.target.value))}
                className="w-full rounded-lg border bg-surface-canvas px-3 py-2 font-mono text-ink-primary"
              />
            </div>
            <div>
              <label className="block font-medium text-ink-secondary mb-1">Batch Size (Default 16)</label>
              <input
                type="number"
                min={2}
                max={64}
                value={batchSize}
                onChange={(e) => setBatchSize(Number(e.target.value))}
                className="w-full rounded-lg border bg-surface-canvas px-3 py-2 font-mono text-ink-primary"
              />
            </div>
            <div>
              <label className="block font-medium text-ink-secondary mb-1">AdamW Learning Rate</label>
              <input
                type="number"
                step="0.0001"
                value={learningRate}
                onChange={(e) => setLearningRate(Number(e.target.value))}
                className="w-full rounded-lg border bg-surface-canvas px-3 py-2 font-mono text-ink-primary"
              />
            </div>
            <label className="flex items-center gap-2 pt-5 cursor-pointer text-ink-secondary">
              <input
                type="checkbox"
                checked={useAmp}
                onChange={(e) => setUseAmp(e.target.checked)}
                className="rounded accent-accent-cyan"
              />
              Enable Mixed Precision (CUDA AMP)
            </label>
          </div>

          <div className="flex flex-wrap gap-3 pt-2">
            <Button
              onClick={handleStart}
              disabled={starting || isRunning || !summary?.can_train}
            >
              <Play className="h-4 w-4" />
              {job ? 'Retrain Model' : 'Start Training'}
            </Button>
            {isRunning && (
              <Button variant="danger" onClick={handleCancel}>
                <Square className="h-4 w-4" /> Cancel Training
              </Button>
            )}
          </div>
        </Card>
      </div>

      {/* Live Training Progress & Charts */}
      {job && (
        <div className="space-y-6">
          <Card className="space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-4">
              <div>
                <div className="text-xs font-mono text-ink-muted">Job ID: {job.job_id}</div>
                <div className="text-lg font-bold text-ink-primary">
                  Epoch {job.current_epoch} / {job.epochs} ({job.progress_percent.toFixed(1)}%)
                </div>
              </div>
              <div className="flex flex-wrap gap-4 text-xs font-mono tabular-nums">
                <div>Elapsed: {job.elapsed_seconds.toFixed(1)}s</div>
                {job.eta_seconds != null && <div>ETA: {job.eta_seconds.toFixed(1)}s</div>}
                {job.gpu_memory_used_mb != null && (
                  <div className="flex items-center gap-1 text-accent-cyan">
                    <Cpu className="h-3.5 w-3.5" /> VRAM: {job.gpu_memory_used_mb.toFixed(1)} MB
                  </div>
                )}
              </div>
            </div>
            <ProgressBar value={job.progress_percent} />

            <div className="grid grid-cols-2 sm:grid-cols-4 lg:grid-cols-6 gap-3 text-center text-xs">
              <div className="rounded-lg bg-surface-elevated p-2.5">
                <div className="text-ink-muted">Train Loss</div>
                <div className="font-mono font-bold text-ink-primary">{job.train_loss?.toFixed(4) ?? '—'}</div>
              </div>
              <div className="rounded-lg bg-surface-elevated p-2.5">
                <div className="text-ink-muted">Val Loss</div>
                <div className="font-mono font-bold text-ink-primary">{job.val_loss?.toFixed(4) ?? '—'}</div>
              </div>
              <div className="rounded-lg bg-surface-elevated p-2.5">
                <div className="text-ink-muted">Val Accuracy</div>
                <div className="font-mono font-bold text-accent-cyan">
                  {job.val_accuracy != null ? `${(job.val_accuracy * 100).toFixed(1)}%` : '—'}
                </div>
              </div>
              <div className="rounded-lg bg-surface-elevated p-2.5">
                <div className="text-ink-muted">Test Accuracy</div>
                <div className="font-mono font-bold text-emerald-400">
                  {job.test_accuracy != null ? `${(job.test_accuracy * 100).toFixed(1)}%` : '—'}
                </div>
              </div>
              <div className="rounded-lg bg-surface-elevated p-2.5">
                <div className="text-ink-muted">Macro F1</div>
                <div className="font-mono font-bold text-ink-primary">
                  {job.macro_f1 != null ? job.macro_f1.toFixed(3) : '—'}
                </div>
              </div>
              <div className="rounded-lg bg-surface-elevated p-2.5">
                <div className="text-ink-muted">Open-Set Threshold</div>
                <div className="font-mono font-bold text-accent-violet">
                  {job.open_set_threshold != null ? job.open_set_threshold.toFixed(3) : '—'}
                </div>
              </div>
            </div>
          </Card>

          {job.metrics_history.length > 0 && (
            <div className="grid gap-6 lg:grid-cols-2">
              <Card>
                <h3 className="mb-3 text-sm font-bold text-ink-primary">Accuracy vs. Epochs</h3>
                <div className="h-64 w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <LineChart data={job.metrics_history}>
                      <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.15)" />
                      <XAxis dataKey="epoch" stroke="#94a3b8" fontSize={11} />
                      <YAxis domain={[0, 1]} stroke="#94a3b8" fontSize={11} />
                      <Tooltip />
                      <Legend />
                      <Line type="monotone" dataKey="train_accuracy" name="Train Acc" stroke="#22D3EE" strokeWidth={2} dot={false} />
                      <Line type="monotone" dataKey="val_accuracy" name="Val Acc" stroke="#8B5CF6" strokeWidth={2} dot={false} />
                    </LineChart>
                  </ResponsiveContainer>
                </div>
              </Card>

              <Card>
                <h3 className="mb-3 text-sm font-bold text-ink-primary">Loss vs. Epochs</h3>
                <div className="h-64 w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <LineChart data={job.metrics_history}>
                      <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.15)" />
                      <XAxis dataKey="epoch" stroke="#94a3b8" fontSize={11} />
                      <YAxis stroke="#94a3b8" fontSize={11} />
                      <Tooltip />
                      <Legend />
                      <Line type="monotone" dataKey="train_loss" name="Train Loss" stroke="#3B82F6" strokeWidth={2} dot={false} />
                      <Line type="monotone" dataKey="val_loss" name="Val Loss" stroke="#F59E0B" strokeWidth={2} dot={false} />
                    </LineChart>
                  </ResponsiveContainer>
                </div>
              </Card>
            </div>
          )}

          {/* Confusion Matrix & Per-Writer Evaluation */}
          {(job.per_writer_metrics.length > 0 || job.confusion_matrix?.matrix) && (
            <div className="grid gap-6 lg:grid-cols-2">
              {job.confusion_matrix?.matrix && job.confusion_matrix?.labels && (
                <Card>
                  <h3 className="mb-3 text-sm font-bold text-ink-primary">Held-Out Test Confusion Matrix</h3>
                  <div className="overflow-x-auto">
                    <table className="w-full text-center text-xs font-mono">
                      <thead>
                        <tr>
                          <th className="p-1.5 text-left text-ink-muted">True \ Pred</th>
                          {job.confusion_matrix.labels.map((lbl, idx) => (
                            <th key={idx} className="p-1.5 text-ink-secondary truncate max-w-[90px]">
                              {lbl}
                            </th>
                          ))}
                        </tr>
                      </thead>
                      <tbody>
                        {job.confusion_matrix.matrix.map((row, rIdx) => (
                          <tr key={rIdx} className="border-t">
                            <td className="p-1.5 text-left font-sans font-medium text-ink-primary">
                              {job.confusion_matrix.labels?.[rIdx]}
                            </td>
                            {row.map((cell, cIdx) => (
                              <td
                                key={cIdx}
                                className={`p-1.5 ${
                                  rIdx === cIdx ? 'bg-cyan-500/20 font-bold text-accent-cyan' : 'text-ink-secondary'
                                }`}
                              >
                                {cell}
                              </td>
                            ))}
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </Card>
              )}

              {job.per_writer_metrics.length > 0 && (
                <Card>
                  <h3 className="mb-3 text-sm font-bold text-ink-primary">Per-Writer Test Performance</h3>
                  <table className="w-full text-left text-xs">
                    <thead>
                      <tr className="border-b text-ink-muted">
                        <th className="pb-2">Writer</th>
                        <th className="pb-2">Precision</th>
                        <th className="pb-2">Recall</th>
                        <th className="pb-2">F1-Score</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y font-mono tabular-nums">
                      {job.per_writer_metrics.map((pw) => (
                        <tr key={pw.writer_id}>
                          <td className="py-2 font-sans font-medium text-ink-primary">{pw.full_name}</td>
                          <td className="py-2">{pw.precision.toFixed(3)}</td>
                          <td className="py-2">{pw.recall.toFixed(3)}</td>
                          <td className="py-2 text-accent-cyan">{pw.f1_score.toFixed(3)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </Card>
              )}
            </div>
          )}

          {/* Training Logs */}
          <Card>
            <h3 className="mb-2 text-sm font-bold text-ink-primary flex items-center gap-2">
              <Terminal className="h-4 w-4 text-accent-cyan" /> Execution Logs
            </h3>
            <div className="max-h-56 overflow-y-auto rounded-xl bg-surface-canvas p-3 font-mono text-[11px] text-ink-secondary space-y-1">
              {job.logs.map((line, i) => (
                <div key={i}>{line}</div>
              ))}
            </div>
          </Card>
        </div>
      )}
    </div>
  )
}
