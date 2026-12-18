import React from 'react'
import { Link } from 'react-router-dom'
import {
  Activity,
  ArrowRight,
  CheckCircle2,
  Cpu,
  Dna,
  Download,
  FileText,
  FlaskConical,
  HardDrive,
  Sparkles,
  Users,
} from 'lucide-react'
import { useEngine } from '@/store/EngineContext'
import { Badge, Button, Card, EmptyState, SkeletonBlock } from '@/components/ui/Primitives'

export const OverviewPage: React.FC = () => {
  const {
    connectionState,
    health,
    systemInfo,
    isDesktopMode,
    setDownloadModalOpen,
    setPairingModalOpen,
  } = useEngine()

  const stats = systemInfo?.overview_stats
  const hw = systemInfo?.hardware

  const formatValAcc = () => {
    if (!stats || !stats.dna_model_trained || stats.last_validation_accuracy === null) {
      return 'Not Trained'
    }
    return `${(stats.last_validation_accuracy * 100).toFixed(1)}%`
  }

  return (
    <div className="space-y-6">
      {/* Hero Header */}
      <div className="flex flex-wrap items-center justify-between gap-4 rounded-2xl border bg-surface-card p-6">
        <div className="space-y-1.5">
          <div className="flex items-center gap-2">
            <Badge tone="cyan">Decode Labs · v{health?.version || '1.0.0'}</Badge>
            <Badge tone={health?.execution_mode === 'CUDA' ? 'emerald' : 'neutral'}>
              {health?.execution_mode === 'CUDA' ? 'NVIDIA CUDA Active' : 'CPU Execution'}
            </Badge>
          </div>
          <h1 className="text-2xl font-bold tracking-tight text-ink-primary">
            Welcome to Decode Vision
          </h1>
          <p className="max-w-2xl text-sm text-ink-secondary">
            Understand handwriting. Recognize patterns. Decode intelligence. Run privacy-first writer
            identification and handwriting classification locally on your hardware.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2.5">
          {connectionState !== 'connected' && (
            <Button onClick={() => setPairingModalOpen(true)}>Connect Local Engine</Button>
          )}
          {!isDesktopMode && (
            <Button variant="outline" onClick={() => setDownloadModalOpen(true)}>
              <Download className="h-4 w-4" /> Download Windows App
            </Button>
          )}
        </div>
      </div>

      {/* Two Primary AI Feature Cards */}
      <div className="grid gap-5 md:grid-cols-2">
        <Card className="border-violet-500/25 hover:border-violet-400/50 transition-colors flex flex-col justify-between">
          <div>
            <div className="flex items-center justify-between">
              <div className="flex h-11 w-11 items-center justify-center rounded-xl bg-violet-500/15 text-accent-violet">
                <Dna className="h-6 w-6" />
              </div>
              <Badge tone="violet">Primary Feature 1</Badge>
            </div>
            <h2 className="mt-4 text-lg font-bold text-ink-primary">Handwriting DNA</h2>
            <p className="mt-1.5 text-sm text-ink-secondary">
              AI-based writer identification and similarity analysis using a 15-stage CV pipeline,
              ResNet-18 deep embeddings, HOG+LBP baseline comparison, and open-set unknown writer rejection.
            </p>
          </div>
          <div className="mt-5 flex flex-wrap gap-2">
            <Link to="/dna/register">
              <Button size="sm" variant="secondary">
                Register Writer
              </Button>
            </Link>
            <Link to="/dna/train">
              <Button size="sm" variant="outline">
                Train Model
              </Button>
            </Link>
            <Link to="/dna/check">
              <Button size="sm" variant="outline">
                Check Writing DNA <ArrowRight className="h-3.5 w-3.5" />
              </Button>
            </Link>
          </div>
        </Card>

        <Card className="border-cyan-500/25 hover:border-cyan-400/50 transition-colors flex flex-col justify-between">
          <div>
            <div className="flex items-center justify-between">
              <div className="flex h-11 w-11 items-center justify-center rounded-xl bg-cyan-500/15 text-accent-cyan">
                <Sparkles className="h-6 w-6" />
              </div>
              <Badge tone="cyan">Primary Feature 2</Badge>
            </div>
            <h2 className="mt-4 text-lg font-bold text-ink-primary">
              Text, Character &amp; Number Classification
            </h2>
            <p className="mt-1.5 text-sm text-ink-secondary">
              Interactive Pointer-Events drawing canvas &amp; upload laboratory powered by MNIST DigitNet,
              case-sensitive EMNIST ByClass CharacterNet (A–Z, a–z), and offline TrOCR line recognition.
            </p>
          </div>
          <div className="mt-5 flex flex-wrap gap-2">
            <Link to="/recognition/digit">
              <Button size="sm">Digit Lab</Button>
            </Link>
            <Link to="/recognition/character">
              <Button size="sm" variant="outline">
                Character Lab
              </Button>
            </Link>
            <Link to="/recognition/text">
              <Button size="sm" variant="outline">
                Word &amp; Text Lab <ArrowRight className="h-3.5 w-3.5" />
              </Button>
            </Link>
          </div>
        </Card>
      </div>

      {/* Live Backend Metrics Grid */}
      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <Card>
          <div className="flex items-center justify-between text-xs text-ink-secondary">
            <span>Registered Writers</span>
            <Users className="h-4 w-4 text-accent-violet" />
          </div>
          <div className="mt-2 font-mono text-2xl font-bold tabular-nums text-ink-primary">
            {connectionState === 'checking' ? (
              <SkeletonBlock className="h-8 w-16" />
            ) : stats ? (
              stats.registered_writers
            ) : (
              'Unavailable'
            )}
          </div>
          <div className="mt-1 text-xs text-ink-muted">Consented profiles stored locally</div>
        </Card>

        <Card>
          <div className="flex items-center justify-between text-xs text-ink-secondary">
            <span>Accepted Handwriting Pages</span>
            <FileText className="h-4 w-4 text-accent-cyan" />
          </div>
          <div className="mt-2 font-mono text-2xl font-bold tabular-nums text-ink-primary">
            {connectionState === 'checking' ? (
              <SkeletonBlock className="h-8 w-16" />
            ) : stats ? (
              stats.accepted_pages
            ) : (
              'Unavailable'
            )}
          </div>
          <div className="mt-1 text-xs text-ink-muted">
            {stats ? `${stats.total_uploaded_pages} total uploaded pages` : 'Awaiting local engine'}
          </div>
        </Card>

        <Card>
          <div className="flex items-center justify-between text-xs text-ink-secondary">
            <span>Trained DNA Model Status</span>
            <CheckCircle2 className="h-4 w-4 text-emerald-400" />
          </div>
          <div className="mt-2 text-lg font-bold text-ink-primary truncate">
            {connectionState === 'checking' ? (
              <SkeletonBlock className="h-7 w-28" />
            ) : stats ? (
              stats.dna_model_status
            ) : (
              'Unavailable'
            )}
          </div>
          <div className="mt-1 text-xs text-ink-muted">
            {stats?.last_training_date
              ? `Last trained: ${new Date(stats.last_training_date).toLocaleDateString()}`
              : 'Not yet trained'}
          </div>
        </Card>

        <Card>
          <div className="flex items-center justify-between text-xs text-ink-secondary">
            <span>Last Validation Accuracy</span>
            <Activity className="h-4 w-4 text-accent-blue" />
          </div>
          <div className="mt-2 font-mono text-2xl font-bold tabular-nums text-ink-primary">
            {connectionState === 'checking' ? (
              <SkeletonBlock className="h-8 w-24" />
            ) : stats ? (
              formatValAcc()
            ) : (
              'Unavailable'
            )}
          </div>
          <div className="mt-1 text-xs text-ink-muted">
            {stats?.last_test_accuracy != null
              ? `Held-out test acc: ${(stats.last_test_accuracy * 100).toFixed(1)}%`
              : 'Measured after model training'}
          </div>
        </Card>
      </div>

      {/* Hardware Telemetry & Recent Activity */}
      <div className="grid gap-5 lg:grid-cols-3">
        <Card className="lg:col-span-1 space-y-3">
          <div className="flex items-center justify-between">
            <h3 className="text-sm font-bold text-ink-primary flex items-center gap-2">
              <Cpu className="h-4 w-4 text-accent-cyan" /> AI Engine &amp; Hardware
            </h3>
            <Badge tone={health?.execution_mode === 'CUDA' ? 'cyan' : 'neutral'}>
              {health?.execution_mode || 'Unavailable'}
            </Badge>
          </div>
          <dl className="space-y-2 text-xs">
            <div className="flex justify-between gap-2 border-b pb-1.5">
              <dt className="text-ink-secondary">GPU Device</dt>
              <dd className="font-mono text-right text-ink-primary">{hw?.gpu_name || health?.gpu_name || 'Unavailable'}</dd>
            </div>
            <div className="flex justify-between gap-2 border-b pb-1.5">
              <dt className="text-ink-secondary">CUDA Verified</dt>
              <dd className="font-mono text-ink-primary">
                {hw ? (hw.cuda_tensor_verified ? `Yes (${hw.compute_capability})` : 'No (CPU Fallback)') : 'Unavailable'}
              </dd>
            </div>
            <div className="flex justify-between gap-2 border-b pb-1.5">
              <dt className="text-ink-secondary">GPU Memory</dt>
              <dd className="font-mono text-ink-primary">
                {hw?.gpu_total_memory_mb
                  ? `${Math.round(hw.gpu_free_memory_mb || 0)} / ${Math.round(hw.gpu_total_memory_mb)} MB free`
                  : 'Unavailable'}
              </dd>
            </div>
            <div className="flex justify-between gap-2 border-b pb-1.5">
              <dt className="text-ink-secondary">Host CPU</dt>
              <dd className="font-mono text-right text-ink-primary truncate max-w-[180px]" title={hw?.cpu_name}>
                {hw ? `${hw.cpu_cores_logical || '?'} threads` : 'Unavailable'}
              </dd>
            </div>
            <div className="flex justify-between gap-2">
              <dt className="text-ink-secondary">System RAM</dt>
              <dd className="font-mono text-ink-primary">
                {hw ? `${hw.ram_used_gb} / ${hw.ram_total_gb} GB (${hw.ram_percent}%)` : 'Unavailable'}
              </dd>
            </div>
          </dl>
          <div className="pt-2">
            <Link to="/settings">
              <Button size="sm" variant="outline" className="w-full">
                <HardDrive className="h-3.5 w-3.5" /> Hardware &amp; Benchmarks
              </Button>
            </Link>
          </div>
        </Card>

        <Card className="lg:col-span-2 flex flex-col">
          <div className="flex items-center justify-between mb-3">
            <h3 className="text-sm font-bold text-ink-primary">Recent Recognition Activity</h3>
            <span className="text-xs text-ink-muted">Live SQLite audit log</span>
          </div>

          {!stats || stats.recent_activity.length === 0 ? (
            <EmptyState
              icon={<Activity className="h-5 w-5" />}
              title="No Recognition Activity Yet"
              description="Run Digit, Character, Word Recognition, or Handwriting DNA identification to populate local activity logs."
            />
          ) : (
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead>
                  <tr className="border-b text-ink-muted">
                    <th className="pb-2 font-medium">Mode</th>
                    <th className="pb-2 font-medium">Prediction</th>
                    <th className="pb-2 font-medium">Confidence / Sim</th>
                    <th className="pb-2 font-medium">Device</th>
                    <th className="pb-2 font-medium text-right">Latency</th>
                  </tr>
                </thead>
                <tbody className="divide-y">
                  {stats.recent_activity.slice(0, 6).map((row) => (
                    <tr key={row.id} className="hover:bg-surface-elevated/60">
                      <td className="py-2 font-medium text-ink-primary capitalize">{row.mode}</td>
                      <td className="py-2 font-mono text-accent-cyan max-w-[200px] truncate">{row.predicted_label}</td>
                      <td className="py-2 font-mono tabular-nums text-ink-secondary">
                        {row.confidence != null ? `${(row.confidence * 100).toFixed(1)}%` : '—'}
                      </td>
                      <td className="py-2">
                        <Badge tone={row.execution_device === 'CUDA' ? 'cyan' : 'neutral'}>
                          {row.execution_device}
                        </Badge>
                      </td>
                      <td className="py-2 font-mono tabular-nums text-right text-ink-secondary">
                        {row.latency_ms.toFixed(1)} ms
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </Card>
      </div>

      {/* Toolkit Labs Shortcuts */}
      <Card>
        <div className="flex flex-wrap items-center justify-between gap-2 mb-4">
          <div className="flex items-center gap-2">
            <FlaskConical className="h-5 w-5 text-accent-cyan" />
            <h3 className="text-sm font-bold text-ink-primary">Decode Vision Toolkit Labs</h3>
          </div>
          <Link to="/toolkit">
            <Button size="sm" variant="outline">
              Open All 10 Labs <ArrowRight className="h-3.5 w-3.5" />
            </Button>
          </Link>
        </div>
        <div className="grid gap-2.5 sm:grid-cols-2 md:grid-cols-5 text-xs">
          {[
            { id: 'ocr', label: 'Printed OCR' },
            { id: 'htr', label: 'Handwritten HTR' },
            { id: 'studio', label: 'Image Studio' },
            { id: 'segment', label: 'Text Segmentation' },
            { id: 'features', label: 'Feature Extraction' },
            { id: 'edges', label: 'Edge Detection' },
            { id: 'scanner', label: 'Document Scanner' },
            { id: 'quality', label: 'Quality Analyzer' },
            { id: 'performance', label: 'Model Metrics' },
            { id: 'dataset', label: 'Dataset Explorer' },
          ].map((lab) => (
            <Link
              key={lab.id}
              to={`/toolkit?lab=${lab.id}`}
              className="rounded-lg border bg-surface-elevated px-3 py-2.5 font-medium text-ink-secondary hover:border-accent-cyan/50 hover:text-ink-primary transition-colors"
            >
              {lab.label}
            </Link>
          ))}
        </div>
      </Card>
    </div>
  )
}
