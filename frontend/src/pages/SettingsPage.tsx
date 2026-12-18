import React, { useEffect, useState } from 'react'
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { Cpu, Database, Download, Gauge, Moon, RefreshCw, ShieldCheck, Sun, Upload } from 'lucide-react'
import { apiRequest, getApiBaseUrl, getSessionToken } from '@/services/api'
import { useEngine } from '@/store/EngineContext'
import { Badge, Button, Card, ErrorAlert } from '@/components/ui/Primitives'

interface BenchmarkResult {
  iterations: number
  cpu: { device: string; total_ms: number; avg_batch_ms: number; samples_per_sec: number }
  cuda: { device: string; total_ms: number; avg_batch_ms: number; samples_per_sec: number } | null
  speedup: number | null
}

export const SettingsPage: React.FC = () => {
  const { systemInfo, theme, setTheme, refreshEngine, pushToast } = useEngine()
  const [execDevice, setExecDevice] = useState<'auto' | 'cuda' | 'cpu'>('auto')
  const [minPages, setMinPages] = useState(10)
  const [threshold, setThreshold] = useState(0.68)
  const [saving, setSaving] = useState(false)
  const [benchmarking, setBenchmarking] = useState(false)
  const [benchmark, setBenchmark] = useState<BenchmarkResult | null>(null)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    const loadSettings = async () => {
      try {
        const res = await apiRequest<{ settings: Record<string, unknown> }>('/settings')
        if (res.settings.execution_device) {
          setExecDevice(res.settings.execution_device as 'auto' | 'cuda' | 'cpu')
        }
        if (res.settings.min_pages_per_writer) {
          setMinPages(Number(res.settings.min_pages_per_writer))
        }
        if (res.settings.open_set_threshold) {
          setThreshold(Number(res.settings.open_set_threshold))
        }
      } catch {
        // engine may be disconnected
      }
    }
    void loadSettings()
  }, [])

  const handleSave = async () => {
    setSaving(true)
    setError(null)
    try {
      await apiRequest('/settings', {
        method: 'PATCH',
        body: JSON.stringify({
          execution_device: execDevice,
          min_pages_per_writer: minPages,
          open_set_threshold: threshold,
          theme,
        }),
      })
      await refreshEngine()
      pushToast({ type: 'success', title: 'Settings Saved' })
    } catch (err) {
      setError((err as Error).message)
    } finally {
      setSaving(false)
    }
  }

  const handleBenchmark = async () => {
    setBenchmarking(true)
    setError(null)
    try {
      const res = await apiRequest<BenchmarkResult>('/system/benchmark', {
        method: 'POST',
        body: JSON.stringify({ iterations: 20 }),
        timeoutMs: 60000,
      })
      setBenchmark(res)
    } catch (err) {
      setError((err as Error).message)
    } finally {
      setBenchmarking(false)
    }
  }

  const handleBackup = async () => {
    try {
      const token = getSessionToken()
      const resp = await fetch(`${getApiBaseUrl()}/storage/backup`, {
        method: 'POST',
        headers: token ? { 'X-Decode-Session': token } : {},
      })
      if (!resp.ok) throw new Error('Backup creation failed')
      const blob = await resp.blob()
      const url = URL.createObjectURL(blob)
      const a = document.createElement('a')
      a.href = url
      a.download = `decode_vision_backup_${Date.now()}.zip`
      a.click()
      URL.revokeObjectURL(url)
      pushToast({ type: 'success', title: 'Local Backup Downloaded' })
    } catch (err) {
      setError((err as Error).message)
    }
  }

  const handleRestore = async (file: File | undefined) => {
    if (!file) return
    if (!window.confirm('Restore database & datasets from backup archive? Current local state will be overwritten.')) {
      return
    }
    const fd = new FormData()
    fd.append('file', file)
    try {
      await apiRequest('/storage/restore', { method: 'POST', body: fd, timeoutMs: 90000 })
      await refreshEngine()
      pushToast({ type: 'success', title: 'Backup Restored Successfully' })
    } catch (err) {
      setError((err as Error).message)
    }
  }

  const hw = systemInfo?.hardware
  const benchChartData = benchmark
    ? [
        { name: 'CPU', throughput: benchmark.cpu.samples_per_sec, ms: benchmark.cpu.avg_batch_ms },
        ...(benchmark.cuda
          ? [{ name: 'NVIDIA CUDA', throughput: benchmark.cuda.samples_per_sec, ms: benchmark.cuda.avg_batch_ms }]
          : []),
      ]
    : []

  return (
    <div className="space-y-6">
      <div>
        <Badge tone="cyan">System Configuration &amp; Diagnostics</Badge>
        <h1 className="mt-1.5 text-2xl font-bold text-ink-primary">Settings</h1>
        <p className="text-sm text-ink-secondary">
          Configure CUDA/CPU execution, Handwriting DNA defaults, theme, SQLite storage integrity, and backups.
        </p>
      </div>

      {error && <ErrorAlert title="Settings Error" message={error} />}

      <div className="grid gap-6 lg:grid-cols-12">
        {/* Preferences */}
        <Card className="lg:col-span-6 space-y-4">
          <h2 className="text-base font-bold text-ink-primary">Runtime Preferences</h2>

          <div className="space-y-3 text-xs">
            <div>
              <label className="block font-medium text-ink-secondary mb-1">Execution Device Mode</label>
              <select
                value={execDevice}
                onChange={(e) => setExecDevice(e.target.value as 'auto' | 'cuda' | 'cpu')}
                className="w-full rounded-lg border bg-surface-canvas px-3 py-2 text-ink-primary"
              >
                <option value="auto">Auto (Prefer Verified NVIDIA CUDA GPU)</option>
                <option value="cuda">Prefer CUDA GPU (with safe CPU fallback)</option>
                <option value="cpu">Force CPU Execution</option>
              </select>
            </div>

            <div className="grid grid-cols-2 gap-3">
              <div>
                <label className="block font-medium text-ink-secondary mb-1">Min Pages / Writer</label>
                <input
                  type="number"
                  min={3}
                  max={30}
                  value={minPages}
                  onChange={(e) => setMinPages(Number(e.target.value))}
                  className="w-full rounded-lg border bg-surface-canvas px-3 py-2 font-mono text-ink-primary"
                />
              </div>
              <div>
                <label className="block font-medium text-ink-secondary mb-1">Default Open-Set Threshold</label>
                <input
                  type="number"
                  step="0.02"
                  min={0.3}
                  max={0.98}
                  value={threshold}
                  onChange={(e) => setThreshold(Number(e.target.value))}
                  className="w-full rounded-lg border bg-surface-canvas px-3 py-2 font-mono text-ink-primary"
                />
              </div>
            </div>

            <div>
              <label className="block font-medium text-ink-secondary mb-1.5">Interface Theme</label>
              <div className="flex gap-2">
                <Button
                  type="button"
                  size="sm"
                  variant={theme === 'dark' ? 'primary' : 'outline'}
                  onClick={() => setTheme('dark')}
                >
                  <Moon className="h-3.5 w-3.5" /> Dark Lab (Default)
                </Button>
                <Button
                  type="button"
                  size="sm"
                  variant={theme === 'light' ? 'primary' : 'outline'}
                  onClick={() => setTheme('light')}
                >
                  <Sun className="h-3.5 w-3.5" /> Light Mode
                </Button>
              </div>
            </div>

            <div className="pt-2">
              <Button onClick={() => void handleSave()} disabled={saving}>
                {saving ? 'Saving...' : 'Save Configuration'}
              </Button>
            </div>
          </div>
        </Card>

        {/* Hardware & CUDA Diagnostics */}
        <Card className="lg:col-span-6 space-y-4">
          <div className="flex items-center justify-between">
            <h2 className="text-base font-bold text-ink-primary flex items-center gap-2">
              <Cpu className="h-4 w-4 text-accent-cyan" /> Native Hardware &amp; CUDA Diagnostics
            </h2>
            <Button size="sm" variant="outline" onClick={() => void refreshEngine()}>
              <RefreshCw className="h-3.5 w-3.5" /> Re-Probe
            </Button>
          </div>

          <dl className="grid grid-cols-2 gap-2.5 text-xs">
            <div className="rounded-lg bg-surface-elevated p-2.5">
              <dt className="text-ink-muted">PyTorch Version</dt>
              <dd className="font-mono font-semibold text-ink-primary">{hw?.pytorch_version || 'Unavailable'}</dd>
            </div>
            <div className="rounded-lg bg-surface-elevated p-2.5">
              <dt className="text-ink-muted">CUDA Toolkit Build</dt>
              <dd className="font-mono font-semibold text-ink-primary">{hw?.cuda_built_version || 'None'}</dd>
            </div>
            <div className="rounded-lg bg-surface-elevated p-2.5">
              <dt className="text-ink-muted">GPU Name</dt>
              <dd className="font-mono font-semibold text-ink-primary truncate" title={hw?.gpu_name || ''}>
                {hw?.gpu_name || 'Unavailable'}
              </dd>
            </div>
            <div className="rounded-lg bg-surface-elevated p-2.5">
              <dt className="text-ink-muted">Compute Capability</dt>
              <dd className="font-mono font-semibold text-ink-primary">{hw?.compute_capability || 'Unavailable'}</dd>
            </div>
          </dl>

          {hw?.fallback_reason && (
            <div className="rounded-lg border border-amber-500/30 bg-amber-500/10 p-2.5 text-xs text-amber-200">
              Fallback Note: {hw.fallback_reason}
            </div>
          )}

          <div className="flex items-center justify-between pt-1">
            <span className="text-xs text-ink-secondary">Run real PyTorch Conv2D tensor benchmark</span>
            <Button size="sm" variant="secondary" onClick={() => void handleBenchmark()} disabled={benchmarking}>
              <Gauge className="h-3.5 w-3.5" />
              {benchmarking ? 'Benchmarking...' : 'Run CPU vs GPU Benchmark'}
            </Button>
          </div>

          {benchmark && (
            <div className="space-y-3 border-t pt-3">
              <div className="flex flex-wrap gap-4 text-xs font-mono">
                <span>CPU: {benchmark.cpu.samples_per_sec} samples/s ({benchmark.cpu.avg_batch_ms} ms)</span>
                {benchmark.cuda && (
                  <span className="text-accent-cyan">
                    CUDA: {benchmark.cuda.samples_per_sec} samples/s ({benchmark.cuda.avg_batch_ms} ms)
                  </span>
                )}
                {benchmark.speedup != null && (
                  <Badge tone="emerald">{benchmark.speedup}× GPU Speedup</Badge>
                )}
              </div>
              <div className="h-36 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={benchChartData}>
                    <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.15)" />
                    <XAxis dataKey="name" stroke="#94a3b8" fontSize={11} />
                    <YAxis stroke="#94a3b8" fontSize={11} />
                    <Tooltip />
                    <Bar dataKey="throughput" name="Samples/sec" fill="#22D3EE" radius={[4, 4, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>
          )}
        </Card>
      </div>

      {/* Local Database & Storage */}
      <Card className="space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h2 className="text-base font-bold text-ink-primary flex items-center gap-2">
            <Database className="h-4 w-4 text-accent-violet" /> Local Database &amp; Storage Management
          </h2>
          {systemInfo?.database && (
            <Badge tone={systemInfo.database.ok ? 'emerald' : 'red'}>
              <ShieldCheck className="h-3.5 w-3.5" /> Integrity: {systemInfo.database.integrity.toUpperCase()} (v
              {systemInfo.database.schema_version})
            </Badge>
          )}
        </div>

        <div className="text-xs font-mono text-ink-secondary break-all rounded-lg bg-surface-elevated p-3">
          User Data Directory: {systemInfo?.data_dir || 'Unavailable'}
        </div>

        <div className="flex flex-wrap gap-3">
          <Button size="sm" variant="outline" onClick={() => void handleBackup()}>
            <Download className="h-3.5 w-3.5" /> Export Backup ZIP
          </Button>
          <label className="inline-flex cursor-pointer items-center gap-2 rounded-lg border bg-surface-elevated px-3 py-1.5 text-xs font-medium text-ink-primary hover:border-accent-cyan/60">
            <Upload className="h-3.5 w-3.5" /> Restore from Backup ZIP
            <input
              type="file"
              accept=".zip"
              onChange={(e) => void handleRestore(e.target.files?.[0])}
              className="hidden"
            />
          </label>
        </div>
      </Card>
    </div>
  )
}
