import React, { useCallback, useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import { Download, Eye, RefreshCw, Trash2, UserPlus, Users } from 'lucide-react'
import { apiRequest, getApiBaseUrl, getSessionToken } from '@/services/api'
import { useEngine } from '@/store/EngineContext'
import type { PreprocessingPreviewOut, WriterOut } from '@/types/api'
import { Badge, Button, Card, EmptyState, ErrorAlert, SkeletonBlock } from '@/components/ui/Primitives'

export const WriterProfilesPage: React.FC = () => {
  const { pushToast, refreshEngine } = useEngine()
  const [writers, setWriters] = useState<WriterOut[]>([])
  const [selected, setSelected] = useState<WriterOut | null>(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)
  const [preview, setPreview] = useState<PreprocessingPreviewOut | null>(null)
  const [editName, setEditName] = useState('')
  const [editNotes, setEditNotes] = useState('')

  const loadWriters = useCallback(async () => {
    setLoading(true)
    setError(null)
    try {
      const list = await apiRequest<WriterOut[]>('/writers?include_samples=true')
      setWriters(list)
      if (selected) {
        const match = list.find((w) => w.id === selected.id) || null
        setSelected(match)
      }
    } catch (err) {
      setError((err as Error).message)
    } finally {
      setLoading(false)
    }
  }, [selected?.id])

  useEffect(() => {
    void loadWriters()
  }, [])

  const openDetail = (w: WriterOut) => {
    setSelected(w)
    setEditName(w.full_name)
    setEditNotes(w.notes || '')
  }

  const handleUpdate = async () => {
    if (!selected) return
    try {
      const updated = await apiRequest<WriterOut>(`/writers/${selected.id}`, {
        method: 'PATCH',
        body: JSON.stringify({ full_name: editName.trim(), notes: editNotes.trim() }),
      })
      setSelected(updated)
      await loadWriters()
      pushToast({ type: 'success', title: 'Profile Updated' })
    } catch (err) {
      setError((err as Error).message)
    }
  }

  const handleDeleteWriter = async (w: WriterOut) => {
    if (
      !window.confirm(
        `Delete writer "${w.full_name}" (${w.writer_code}) and all associated handwriting samples and embeddings? Active DNA models referencing this writer will be invalidated.`
      )
    ) {
      return
    }
    try {
      await apiRequest(`/writers/${w.id}`, { method: 'DELETE' })
      if (selected?.id === w.id) setSelected(null)
      await loadWriters()
      await refreshEngine()
      pushToast({
        type: 'info',
        title: 'Writer Profile Deleted',
        description: 'Samples removed and affected embeddings invalidated.',
      })
    } catch (err) {
      setError((err as Error).message)
    }
  }

  const handleExportWriter = async (w: WriterOut) => {
    if (!w.consent_confirmed) {
      setError('Cannot export a profile without recorded participant consent.')
      return
    }
    if (!window.confirm(`Export consented profile & handwriting samples for ${w.full_name}?`)) return
    try {
      const token = getSessionToken()
      const resp = await fetch(`${getApiBaseUrl()}/writers/${w.id}/export?confirmed_consent=true`, {
        headers: token ? { 'X-Decode-Session': token } : {},
      })
      if (!resp.ok) throw new Error('Export failed')
      const blob = await resp.blob()
      const url = URL.createObjectURL(blob)
      const a = document.createElement('a')
      a.href = url
      a.download = `${w.writer_code}_consented_export.zip`
      a.click()
      URL.revokeObjectURL(url)
    } catch (err) {
      setError((err as Error).message)
    }
  }

  const handleAddSamples = async (w: WriterOut, files: FileList | null) => {
    if (!files || files.length === 0) return
    const fd = new FormData()
    Array.from(files).forEach((f) => fd.append('files', f))
    try {
      await apiRequest(`/writers/${w.id}/samples`, { method: 'POST', body: fd, timeoutMs: 120000 })
      await loadWriters()
      await refreshEngine()
      pushToast({ type: 'success', title: 'Samples Added' })
    } catch (err) {
      setError((err as Error).message)
    }
  }

  const handlePreviewSample = async (writerId: number, sampleId: number) => {
    try {
      const res = await apiRequest<PreprocessingPreviewOut>(
        `/writers/${writerId}/samples/${sampleId}/preview`
      )
      setPreview(res)
    } catch (err) {
      setError((err as Error).message)
    }
  }

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <Badge tone="violet">Handwriting DNA · Module B</Badge>
          <h1 className="mt-1.5 text-2xl font-bold text-ink-primary">Writer Profiles</h1>
          <p className="text-sm text-ink-secondary">
            Manage registered writers, inspect sample quality, export consented data, or remove profiles.
          </p>
        </div>
        <div className="flex gap-2">
          <Button variant="outline" size="sm" onClick={() => void loadWriters()}>
            <RefreshCw className="h-3.5 w-3.5" /> Refresh
          </Button>
          <Link to="/dna/register">
            <Button size="sm" variant="secondary">
              <UserPlus className="h-3.5 w-3.5" /> Register Writer
            </Button>
          </Link>
        </div>
      </div>

      {error && <ErrorAlert title="Writer Management Error" message={error} />}

      {loading ? (
        <div className="grid gap-4 md:grid-cols-3">
          <SkeletonBlock className="h-44" />
          <SkeletonBlock className="h-44" />
          <SkeletonBlock className="h-44" />
        </div>
      ) : writers.length === 0 ? (
        <EmptyState
          icon={<Users className="h-6 w-6" />}
          title="No Registered Writers"
          description="Register consented participants and upload handwriting pages to build your Handwriting DNA dataset."
          action={
            <Link to="/dna/register">
              <Button variant="secondary">Register First Writer</Button>
            </Link>
          }
        />
      ) : (
        <div className="grid gap-6 lg:grid-cols-12">
          {/* Profiles List */}
          <div className="lg:col-span-7 grid gap-4 sm:grid-cols-2 content-start">
            {writers.map((w) => {
              const initials = w.full_name
                .split(/\s+/)
                .map((p) => p[0])
                .join('')
                .slice(0, 2)
                .toUpperCase()
              return (
                <Card
                  key={w.id}
                  className={`cursor-pointer transition-all ${
                    selected?.id === w.id ? 'border-accent-cyan ring-1 ring-accent-cyan/40' : 'hover:border-slate-600'
                  }`}
                  onClick={() => openDetail(w)}
                >
                  <div className="flex items-start justify-between gap-2">
                    <div className="flex items-center gap-3">
                      <div className="flex h-10 w-10 items-center justify-center rounded-full bg-violet-500/20 font-bold text-accent-violet">
                        {initials}
                      </div>
                      <div>
                        <div className="font-bold text-ink-primary">{w.full_name}</div>
                        <div className="font-mono text-[11px] text-ink-muted">
                          {w.writer_code} {w.age ? `· Age ${w.age}` : ''}
                        </div>
                      </div>
                    </div>
                    <Badge
                      tone={w.status === 'trained' ? 'emerald' : w.ready_for_training ? 'cyan' : 'amber'}
                    >
                      {w.status}
                    </Badge>
                  </div>

                  <div className="mt-4 grid grid-cols-3 gap-2 rounded-lg bg-surface-elevated p-2.5 text-center text-xs">
                    <div>
                      <div className="font-mono font-bold text-ink-primary">{w.accepted_sample_count}</div>
                      <div className="text-[10px] text-ink-muted">Accepted</div>
                    </div>
                    <div>
                      <div className="font-mono font-bold text-ink-primary">{w.segment_count}</div>
                      <div className="text-[10px] text-ink-muted">Segments</div>
                    </div>
                    <div>
                      <div className="font-mono font-bold text-ink-primary">{w.quality_score.toFixed(0)}</div>
                      <div className="text-[10px] text-ink-muted">Quality</div>
                    </div>
                  </div>
                </Card>
              )
            })}
          </div>

          {/* Detail Inspector */}
          <Card className="lg:col-span-5 space-y-4">
            {!selected ? (
              <div className="py-12 text-center text-xs text-ink-muted">
                Select a writer card to inspect samples, edit metadata, export data, or delete the profile.
              </div>
            ) : (
              <>
                <div className="flex items-start justify-between">
                  <div>
                    <h3 className="text-lg font-bold text-ink-primary">{selected.full_name}</h3>
                    <p className="font-mono text-xs text-ink-muted">
                      {selected.writer_code} · Registered {new Date(selected.created_at).toLocaleDateString()}
                    </p>
                  </div>
                  <div className="flex gap-1.5">
                    <Button size="sm" variant="outline" onClick={() => handleExportWriter(selected)}>
                      <Download className="h-3.5 w-3.5" />
                    </Button>
                    <Button size="sm" variant="danger" onClick={() => handleDeleteWriter(selected)}>
                      <Trash2 className="h-3.5 w-3.5" />
                    </Button>
                  </div>
                </div>

                <div className="space-y-2 text-xs">
                  <label className="block font-medium text-ink-secondary">Edit Name</label>
                  <input
                    type="text"
                    value={editName}
                    onChange={(e) => setEditName(e.target.value)}
                    className="w-full rounded-lg border bg-surface-canvas px-3 py-1.5 text-ink-primary"
                  />
                  <label className="block font-medium text-ink-secondary">Notes</label>
                  <textarea
                    rows={2}
                    value={editNotes}
                    onChange={(e) => setEditNotes(e.target.value)}
                    className="w-full rounded-lg border bg-surface-canvas px-3 py-1.5 text-ink-primary"
                  />
                  <div className="flex flex-wrap gap-2 pt-1">
                    <Button size="sm" onClick={handleUpdate}>
                      Save Changes
                    </Button>
                    <label className="inline-flex cursor-pointer items-center gap-1.5 rounded-lg border bg-surface-elevated px-3 py-1.5 text-xs font-medium text-ink-primary hover:border-accent-cyan/60">
                      + Add Samples
                      <input
                        type="file"
                        multiple
                        accept=".png,.jpg,.jpeg,.bmp,.pdf"
                        onChange={(e) => void handleAddSamples(selected, e.target.files)}
                        className="hidden"
                      />
                    </label>
                    <Link to="/dna/train">
                      <Button size="sm" variant="outline">
                        Retrain Model
                      </Button>
                    </Link>
                  </div>
                </div>

                <div className="border-t pt-3 space-y-2 max-h-64 overflow-y-auto">
                  <div className="text-xs font-semibold text-ink-secondary">
                    Uploaded Pages ({selected.samples.length})
                  </div>
                  {selected.samples.map((s) => (
                    <div
                      key={s.id}
                      className="flex items-center justify-between rounded-lg border bg-surface-elevated px-3 py-2 text-xs"
                    >
                      <div className="truncate">
                        <span className="font-medium text-ink-primary">{s.original_filename}</span>
                        <span className="ml-2 font-mono text-ink-muted">{s.quality_status}</span>
                      </div>
                      <Button
                        size="sm"
                        variant="ghost"
                        onClick={() => void handlePreviewSample(selected.id, s.id)}
                      >
                        <Eye className="h-3.5 w-3.5" />
                      </Button>
                    </div>
                  ))}
                </div>
              </>
            )}
          </Card>
        </div>
      )}

      {preview && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/75 p-4 backdrop-blur-sm">
          <div className="w-full max-w-3xl rounded-2xl border bg-surface-card p-5 space-y-4">
            <div className="flex justify-between items-center">
              <h4 className="font-bold text-ink-primary">Sample Preprocessing Preview</h4>
              <Button size="sm" variant="outline" onClick={() => setPreview(null)}>
                Close
              </Button>
            </div>
            <div className="grid gap-4 sm:grid-cols-2">
              <img src={preview.original_base64} alt="Original" className="rounded border" />
              <img src={preview.lines_preview_base64} alt="Processed" className="rounded border" />
            </div>
          </div>
        </div>
      )}
    </div>
  )
}
