import React, { useState } from 'react'
import { Download, ExternalLink, KeyRound, ShieldCheck, Terminal, X } from 'lucide-react'
import { apiRequest, setSessionToken } from '@/services/api'
import { useEngine } from '@/store/EngineContext'
import { Badge, Button, ErrorAlert } from './Primitives'

export const LocalPairingModal: React.FC = () => {
  const { pairingModalOpen, setPairingModalOpen, refreshEngine, pushToast } = useEngine()
  const [pairingId, setPairingId] = useState<string | null>(null)
  const [approvalUrl, setApprovalUrl] = useState<string>('')
  const [code, setCode] = useState('')
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)

  if (!pairingModalOpen) return null

  const startPairing = async () => {
    setLoading(true)
    setError(null)
    try {
      const res = await apiRequest<{
        pairing_id: string
        approval_url: string
        instructions: string
      }>('/auth/pair/request', {
        method: 'POST',
        skipAuth: true,
        body: JSON.stringify({ client_name: 'Decode Vision Browser UI' }),
      })
      setPairingId(res.pairing_id)
      setApprovalUrl(res.approval_url)
    } catch (err) {
      setError((err as Error).message)
    } finally {
      setLoading(false)
    }
  }

  const confirmPairing = async (e: React.FormEvent) => {
    e.preventDefault()
    if (!pairingId) return
    setLoading(true)
    setError(null)
    try {
      const res = await apiRequest<{ session_token: string }>('/auth/pair/confirm', {
        method: 'POST',
        skipAuth: true,
        body: JSON.stringify({ pairing_id: pairingId, code: code.trim() }),
      })
      setSessionToken(res.session_token)
      await refreshEngine()
      pushToast({
        type: 'success',
        title: 'Local Engine Authorized',
        description: 'Secure loopback session established.',
      })
      setPairingModalOpen(false)
      setPairingId(null)
      setCode('')
    } catch (err) {
      setError((err as Error).message)
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 p-4 backdrop-blur-sm">
      <div className="w-full max-w-lg rounded-2xl border bg-surface-card p-6 shadow-2xl">
        <div className="flex items-start justify-between">
          <div className="flex items-center gap-2.5">
            <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-cyan-500/15 text-accent-cyan">
              <KeyRound className="h-5 w-5" />
            </div>
            <div>
              <h2 className="text-lg font-bold text-ink-primary">Connect Local AI Engine</h2>
              <p className="text-xs text-ink-secondary">
                Explicit loopback pairing protects your private handwriting data on 127.0.0.1.
              </p>
            </div>
          </div>
          <button
            type="button"
            onClick={() => setPairingModalOpen(false)}
            className="rounded-lg p-1 text-ink-muted hover:text-ink-primary"
          >
            <X className="h-5 w-5" />
          </button>
        </div>

        <div className="mt-5 space-y-4 text-xs text-ink-secondary">
          {error && <ErrorAlert title="Pairing Failed" message={error} />}

          {!pairingId ? (
            <>
              <div className="rounded-xl border bg-surface-elevated p-4 space-y-2">
                <div className="font-semibold text-ink-primary flex items-center gap-2">
                  <ShieldCheck className="h-4 w-4 text-accent-cyan" /> How Authorization Works
                </div>
                <ol className="list-decimal pl-4 space-y-1">
                  <li>Ensure Decode Vision Local AI Engine is running on port 8765.</li>
                  <li>Allow browser loopback / local-network access if prompted by Chrome/Edge/Brave.</li>
                  <li>Generate a one-time 6-digit pairing code and confirm it in the local approval window.</li>
                </ol>
              </div>
              <div className="flex flex-wrap gap-2">
                <Button onClick={startPairing} disabled={loading}>
                  {loading ? 'Requesting...' : 'Generate Pairing Request'}
                </Button>
                <a
                  href="decodevision://open"
                  className="inline-flex items-center gap-2 rounded-lg border bg-surface-elevated px-4 py-2 text-sm font-medium text-ink-primary hover:border-accent-cyan/60"
                >
                  Open Local Application <ExternalLink className="h-3.5 w-3.5" />
                </a>
              </div>
            </>
          ) : (
            <form onSubmit={confirmPairing} className="space-y-4">
              <div className="rounded-xl border bg-surface-elevated p-4 space-y-2">
                <p className="text-ink-primary font-medium">
                  Step 1: Open the local approval window on your PC to inspect the 6-digit code:
                </p>
                <a
                  href={approvalUrl}
                  target="_blank"
                  rel="noreferrer"
                  className="inline-flex items-center gap-2 rounded-lg bg-accent-blue px-3 py-1.5 text-xs font-semibold text-white hover:bg-blue-500"
                >
                  Open Local Approval Window (127.0.0.1) <ExternalLink className="h-3.5 w-3.5" />
                </a>
              </div>

              <div>
                <label className="block text-xs font-medium text-ink-primary mb-1.5">
                  Step 2: Enter 6-Digit Pairing Code
                </label>
                <input
                  type="text"
                  maxLength={6}
                  required
                  value={code}
                  onChange={(e) => setCode(e.target.value)}
                  placeholder="e.g. 482915"
                  className="w-full rounded-lg border bg-surface-canvas px-3 py-2 font-mono text-lg tracking-widest text-ink-primary focus:border-accent-cyan focus:outline-none"
                />
              </div>

              <div className="flex gap-2">
                <Button type="submit" disabled={loading || code.trim().length < 6}>
                  {loading ? 'Verifying...' : 'Authorize Browser Session'}
                </Button>
                <Button type="button" variant="outline" onClick={() => setPairingId(null)}>
                  Reset
                </Button>
              </div>
            </form>
          )}
        </div>
      </div>
    </div>
  )
}

export const DownloadDesktopModal: React.FC = () => {
  const { downloadModalOpen, setDownloadModalOpen } = useEngine()
  if (!downloadModalOpen) return null

  const releasesUrl =
    import.meta.env.VITE_GITHUB_RELEASES_URL || 'https://github.com/NirajPawar2004/Vision_Decode/releases'

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 p-4 backdrop-blur-sm">
      <div className="w-full max-w-2xl rounded-2xl border bg-surface-card p-6 shadow-2xl max-h-[90vh] overflow-y-auto">
        <div className="flex items-start justify-between">
          <div>
            <Badge tone="cyan">Windows Desktop Edition · v1.0.0</Badge>
            <h2 className="mt-2 text-xl font-bold text-ink-primary">Download Decode Vision for Windows</h2>
            <p className="text-xs text-ink-secondary">
              Offline-ready desktop application bundling Electron, React UI, Python AI Engine, PyTorch, and local OCR/HTR models.
            </p>
          </div>
          <button
            type="button"
            onClick={() => setDownloadModalOpen(false)}
            className="rounded-lg p-1 text-ink-muted hover:text-ink-primary"
          >
            <X className="h-5 w-5" />
          </button>
        </div>

        <div className="mt-5 grid gap-4 sm:grid-cols-2 text-xs">
          <div className="rounded-xl border bg-surface-elevated p-4 space-y-2">
            <div className="font-semibold text-ink-primary">Minimum Requirements</div>
            <ul className="space-y-1 text-ink-secondary list-disc pl-4">
              <li>Windows 10 / 11 (64-bit x64)</li>
              <li>8 GB System RAM (16 GB recommended)</li>
              <li>6 GB free local disk space</li>
              <li>Works fully offline without Python or Node.js</li>
            </ul>
          </div>
          <div className="rounded-xl border bg-surface-elevated p-4 space-y-2">
            <div className="font-semibold text-ink-primary">CUDA Acceleration (Optional)</div>
            <ul className="space-y-1 text-ink-secondary list-disc pl-4">
              <li>NVIDIA RTX 5050 / RTX 40 / 30 / 20 series GPU</li>
              <li>NVIDIA Driver supporting CUDA 12.8+</li>
              <li>Automatic CPU fallback if GPU unavailable</li>
              <li>Unsigned academic release (SmartScreen prompt possible)</li>
            </ul>
          </div>
        </div>

        <div className="mt-4 rounded-xl border bg-surface-elevated p-4 text-xs space-y-2">
          <div className="font-semibold text-ink-primary flex items-center gap-2">
            <Terminal className="h-4 w-4 text-accent-cyan" /> Local Engine Startup (Developers)
          </div>
          <code className="block rounded-lg bg-surface-canvas p-2.5 font-mono text-[11px] text-accent-cyan">
            powershell -ExecutionPolicy Bypass -File scripts/dev.ps1
          </code>
        </div>

        <div className="mt-5 flex flex-wrap items-center justify-between gap-3">
          <div className="text-xs text-ink-muted">
            Checksums (SHA-256) and installer binaries are published on GitHub Releases.
          </div>
          <div className="flex gap-2">
            <a
              href={releasesUrl}
              target="_blank"
              rel="noreferrer"
              className="inline-flex items-center gap-2 rounded-lg bg-accent-cyan px-4 py-2 text-sm font-semibold text-slate-950 hover:bg-cyan-300"
            >
              <Download className="h-4 w-4" /> View GitHub Releases
            </a>
            <Button variant="outline" onClick={() => setDownloadModalOpen(false)}>
              Close
            </Button>
          </div>
        </div>
      </div>
    </div>
  )
}
