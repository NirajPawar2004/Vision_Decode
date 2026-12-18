import React, { useRef, useState } from 'react'
import {
  AlertCircle,
  CheckCircle2,
  Eye,
  FileUp,
  Info,
  RefreshCw,
  ShieldAlert,
  Trash2,
  UploadCloud,
  UserCheck,
} from 'lucide-react'
import { apiRequest } from '@/services/api'
import { useEngine } from '@/store/EngineContext'
import type { PreprocessingPreviewOut, SampleUploadResult, WriterOut } from '@/types/api'
import { Badge, Button, Card, ErrorAlert, ProgressBar } from '@/components/ui/Primitives'

export const RegisterWriterPage: React.FC = () => {
  const { pushToast, refreshEngine } = useEngine()
  const [fullName, setFullName] = useState('')
  const [age, setAge] = useState('')
  const [notes, setNotes] = useState('')
  const [consent, setConsent] = useState(false)
  const [photoFile, setPhotoFile] = useState<File | null>(null)

  const [writer, setWriter] = useState<WriterOut | null>(null)
  const [saving, setSaving] = useState(false)
  const [uploading, setUploading] = useState(false)
  const [uploadProgress, setUploadProgress] = useState(0)
  const [warnings, setWarnings] = useState<string[]>([])
  const [error, setError] = useState<string | null>(null)
  const [previewData, setPreviewData] = useState<PreprocessingPreviewOut | null>(null)
  const [dragOver, setDragOver] = useState(false)

  const sampleInputRef = useRef<HTMLInputElement | null>(null)
  const replaceInputRef = useRef<HTMLInputElement | null>(null)
  const [replacingSampleId, setReplacingSampleId] = useState<number | null>(null)

  const handleSaveProfile = async (asDraft: boolean) => {
    if (!fullName.trim() || fullName.trim().length < 2) {
      setError('Full name (at least 2 characters) is required.')
      return
    }
    if (!asDraft && !consent) {
      setError('Participant consent confirmation is required to finalize a non-draft profile.')
      return
    }
    setSaving(true)
    setError(null)
    try {
      let saved: WriterOut
      if (!writer) {
        saved = await apiRequest<WriterOut>('/writers', {
          method: 'POST',
          body: JSON.stringify({
            full_name: fullName.trim(),
            age: age ? Number(age) : null,
            notes: notes.trim() || null,
            consent_confirmed: consent,
            is_draft: asDraft || !consent,
          }),
        })
      } else {
        saved = await apiRequest<WriterOut>(`/writers/${writer.id}`, {
          method: 'PATCH',
          body: JSON.stringify({
            full_name: fullName.trim(),
            age: age ? Number(age) : null,
            notes: notes.trim() || null,
            consent_confirmed: consent,
            is_draft: asDraft || !consent,
          }),
        })
      }

      if (photoFile) {
        const fd = new FormData()
        fd.append('file', photoFile)
        saved = await apiRequest<WriterOut>(`/writers/${saved.id}/photo`, {
          method: 'POST',
          body: fd,
        })
        setPhotoFile(null)
      }

      setWriter(saved)
      await refreshEngine()
      pushToast({
        type: 'success',
        title: asDraft ? 'Draft Profile Saved' : 'Writer Profile Updated',
        description: `Writer ID ${saved.writer_code} persisted locally.`,
      })
    } catch (err) {
      setError((err as Error).message)
    } finally {
      setSaving(false)
    }
  }

  const handleUploadSamples = async (files: FileList | File[]) => {
    if (!writer) {
      setError('Save the writer profile (Draft or Final) on the left panel before uploading handwriting pages.')
      return
    }
    const list = Array.from(files)
    if (list.length === 0) return

    setUploading(true)
    setUploadProgress(20)
    setError(null)
    setWarnings([])

    try {
      const fd = new FormData()
      list.forEach((f) => fd.append('files', f))
      setUploadProgress(55)
      const res = await apiRequest<SampleUploadResult>(`/writers/${writer.id}/samples`, {
        method: 'POST',
        body: fd,
        timeoutMs: 120000,
      })
      setUploadProgress(100)
      setWarnings(res.warnings)
      const refreshed = await apiRequest<WriterOut>(`/writers/${writer.id}`)
      setWriter(refreshed)
      await refreshEngine()
      pushToast({
        type: res.accepted_count > 0 ? 'success' : 'warning',
        title: `Processed ${res.uploaded_count} Page(s)`,
        description: `${res.accepted_count} accepted, ${res.rejected_count} flagged/rejected.`,
      })
    } catch (err) {
      setError((err as Error).message)
    } finally {
      setUploading(false)
      setTimeout(() => setUploadProgress(0), 1200)
    }
  }

  const handleDeleteSample = async (sampleId: number) => {
    if (!writer) return
    try {
      const updated = await apiRequest<WriterOut>(`/writers/${writer.id}/samples/${sampleId}`, {
        method: 'DELETE',
      })
      setWriter(updated)
      await refreshEngine()
    } catch (err) {
      setError((err as Error).message)
    }
  }

  const handleReplaceFile = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0]
    if (!file || !writer || replacingSampleId == null) return
    const fd = new FormData()
    fd.append('file', file)
    setUploading(true)
    try {
      await apiRequest<SampleUploadResult>(`/writers/${writer.id}/samples/${replacingSampleId}`, {
        method: 'PUT',
        body: fd,
      })
      const refreshed = await apiRequest<WriterOut>(`/writers/${writer.id}`)
      setWriter(refreshed)
      await refreshEngine()
    } catch (err) {
      setError((err as Error).message)
    } finally {
      setUploading(false)
      setReplacingSampleId(null)
      e.target.value = ''
    }
  }

  const openPreview = async (sampleId: number) => {
    if (!writer) return
    try {
      const data = await apiRequest<PreprocessingPreviewOut>(
        `/writers/${writer.id}/samples/${sampleId}/preview`
      )
      setPreviewData(data)
    } catch (err) {
      setError((err as Error).message)
    }
  }

  const acceptedCount = writer?.accepted_sample_count || 0
  const minReq = writer?.min_required_samples || 10

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <Badge tone="violet">Handwriting DNA · Module A</Badge>
          <h1 className="mt-1.5 text-2xl font-bold text-ink-primary">Register Writer</h1>
          <p className="text-sm text-ink-secondary">
            Enroll consented handwriting samples (target 10–15 distinct pages per writer) for style identification.
          </p>
        </div>
        {writer && (
          <div className="flex items-center gap-2">
            <Badge tone={writer.ready_for_training ? 'emerald' : 'amber'}>
              {writer.ready_for_training ? 'Ready for Training' : `Draft (${acceptedCount}/${minReq} accepted)`}
            </Badge>
            <span className="rounded-lg border bg-surface-card px-3 py-1 font-mono text-xs text-accent-cyan">
              {writer.writer_code}
            </span>
          </div>
        )}
      </div>

      {error && <ErrorAlert title="Registration Notice" message={error} />}

      <div className="grid gap-6 lg:grid-cols-12">
        {/* Left Panel: Writer Metadata & Consent */}
        <Card className="lg:col-span-5 space-y-4">
          <h2 className="text-base font-bold text-ink-primary flex items-center gap-2">
            <UserCheck className="h-4 w-4 text-accent-violet" /> Participant Profile &amp; Consent
          </h2>

          <div className="space-y-3 text-sm">
            <div>
              <label className="block text-xs font-medium text-ink-secondary mb-1">Full Name *</label>
              <input
                type="text"
                value={fullName}
                onChange={(e) => setFullName(e.target.value)}
                placeholder="Enter participant full name"
                className="w-full rounded-lg border bg-surface-canvas px-3 py-2 text-ink-primary focus:border-accent-cyan focus:outline-none"
              />
            </div>

            <div className="grid grid-cols-2 gap-3">
              <div>
                <label className="block text-xs font-medium text-ink-secondary mb-1">Age (Optional)</label>
                <input
                  type="number"
                  min={5}
                  max={120}
                  value={age}
                  onChange={(e) => setAge(e.target.value)}
                  placeholder="e.g. 22"
                  className="w-full rounded-lg border bg-surface-canvas px-3 py-2 text-ink-primary focus:border-accent-cyan focus:outline-none"
                />
              </div>
              <div>
                <label className="block text-xs font-medium text-ink-secondary mb-1">Writer ID</label>
                <input
                  type="text"
                  readOnly
                  value={writer?.writer_code || 'Auto-generated on save'}
                  className="w-full rounded-lg border bg-surface-elevated px-3 py-2 font-mono text-xs text-ink-muted"
                />
              </div>
            </div>

            <div>
              <label className="block text-xs font-medium text-ink-secondary mb-1">
                Optional Profile Photograph
              </label>
              <input
                type="file"
                accept=".png,.jpg,.jpeg,.bmp"
                onChange={(e) => setPhotoFile(e.target.files?.[0] || null)}
                className="block w-full text-xs text-ink-secondary file:mr-3 file:rounded-lg file:border-0 file:bg-surface-elevated file:px-3 file:py-1.5 file:text-xs file:font-semibold file:text-ink-primary"
              />
            </div>

            <div>
              <label className="block text-xs font-medium text-ink-secondary mb-1">Session Notes</label>
              <textarea
                rows={3}
                value={notes}
                onChange={(e) => setNotes(e.target.value)}
                placeholder="Pen type, writing surface, session notes (never used as model features)"
                className="w-full rounded-lg border bg-surface-canvas px-3 py-2 text-xs text-ink-primary focus:border-accent-cyan focus:outline-none"
              />
            </div>

            <label className="flex items-start gap-2.5 rounded-xl border bg-surface-elevated p-3 text-xs text-ink-secondary cursor-pointer">
              <input
                type="checkbox"
                checked={consent}
                onChange={(e) => setConsent(e.target.checked)}
                className="mt-0.5 rounded accent-accent-cyan"
              />
              <span>
                <strong className="text-ink-primary">Consented Participant Confirmation:</strong> This writer
                voluntarily provided handwriting samples for local educational research and AI similarity testing.
              </span>
            </label>

            {writer && (
              <div className="text-xs text-ink-muted">
                Registered: {new Date(writer.created_at).toLocaleString()}
              </div>
            )}

            <div className="flex flex-wrap gap-2 pt-2">
              <Button
                type="button"
                variant="outline"
                disabled={saving}
                onClick={() => handleSaveProfile(true)}
              >
                Save as Draft
              </Button>
              <Button
                type="button"
                variant="secondary"
                disabled={saving || !consent}
                onClick={() => handleSaveProfile(false)}
              >
                {writer ? 'Update Active Profile' : 'Register Writer'}
              </Button>
            </div>
          </div>

          <div className="rounded-xl border border-cyan-500/20 bg-cyan-500/5 p-3.5 text-xs space-y-1.5 text-ink-secondary">
            <div className="font-semibold text-accent-cyan flex items-center gap-1.5">
              <Info className="h-4 w-4" /> Data Collection Guidelines
            </div>
            <ul className="list-disc pl-4 space-y-0.5">
              <li>Collect 10–15 distinct pages across separate writing sessions.</li>
              <li>Include uppercase, lowercase, numbers, common words, and standard repeated sentences.</li>
              <li>Have multiple writers copy identical passages so the CNN learns stroke style, not text content.</li>
              <li>Name, age, filename, and photos are never fed into the Handwriting DNA classifier.</li>
            </ul>
          </div>
        </Card>

        {/* Right Panel: Handwriting Sample Upload & Quality Inspection */}
        <Card className="lg:col-span-7 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h2 className="text-base font-bold text-ink-primary">Handwriting Pages</h2>
              <p className="text-xs text-ink-secondary">
                Accepted pages: <strong className="text-ink-primary font-mono">{acceptedCount}</strong> / {minReq} minimum (10–15 recommended)
              </p>
            </div>
            <ProgressBar value={(acceptedCount / Math.max(1, minReq)) * 100} className="w-40" />
          </div>

          {/* Drag and drop zone */}
          <div
            onDragOver={(e) => {
              e.preventDefault()
              setDragOver(true)
            }}
            onDragLeave={() => setDragOver(false)}
            onDrop={(e) => {
              e.preventDefault()
              setDragOver(false)
              if (e.dataTransfer.files) void handleUploadSamples(e.dataTransfer.files)
            }}
            className={`rounded-xl border-2 border-dashed p-6 text-center transition-colors ${
              dragOver ? 'border-accent-cyan bg-cyan-500/10' : 'border-slate-700/60 bg-surface-elevated/40'
            }`}
          >
            <input
              ref={sampleInputRef}
              type="file"
              multiple
              accept=".png,.jpg,.jpeg,.bmp,.pdf"
              onChange={(e) => e.target.files && void handleUploadSamples(e.target.files)}
              className="hidden"
            />
            <input
              ref={replaceInputRef}
              type="file"
              accept=".png,.jpg,.jpeg,.bmp,.pdf"
              onChange={handleReplaceFile}
              className="hidden"
            />
            <UploadCloud className="mx-auto h-8 w-8 text-accent-cyan" />
            <div className="mt-2 text-sm font-semibold text-ink-primary">
              Drag &amp; drop handwriting scans or PDFs here
            </div>
            <p className="mt-1 text-xs text-ink-muted">
              Supports PNG, JPG, JPEG, BMP, and multi-page PDF. Automatic quality audit &amp; duplicate detection run on upload.
            </p>
            <div className="mt-3">
              <Button
                type="button"
                size="sm"
                disabled={!writer || uploading}
                onClick={() => sampleInputRef.current?.click()}
              >
                <FileUp className="h-3.5 w-3.5" />
                {uploading ? 'Processing Pipeline...' : 'Select Pages'}
              </Button>
            </div>
            {uploadProgress > 0 && <ProgressBar value={uploadProgress} className="mt-3 max-w-xs mx-auto" />}
          </div>

          {warnings.length > 0 && (
            <div className="rounded-xl border border-amber-500/40 bg-amber-500/10 p-3 text-xs text-amber-200 space-y-1">
              <div className="font-semibold flex items-center gap-1.5">
                <ShieldAlert className="h-4 w-4 text-amber-400" /> Flagged / Rejected Samples
              </div>
              {warnings.map((w, idx) => (
                <div key={idx}>• {w}</div>
              ))}
            </div>
          )}

          {/* Uploaded Samples List */}
          <div className="space-y-2 max-h-[420px] overflow-y-auto pr-1">
            {!writer || writer.samples.length === 0 ? (
              <div className="rounded-xl border p-6 text-center text-xs text-ink-muted">
                {writer
                  ? 'No handwriting pages uploaded yet. Upload 10–15 pages above.'
                  : 'Save the writer profile first to enable sample uploads.'}
              </div>
            ) : (
              writer.samples.map((s) => (
                <div
                  key={s.id}
                  className="flex flex-wrap items-center justify-between gap-3 rounded-xl border bg-surface-elevated/60 p-3 text-xs"
                >
                  <div className="space-y-1 min-w-0 flex-1">
                    <div className="flex items-center gap-2">
                      {s.is_accepted ? (
                        <CheckCircle2 className="h-4 w-4 shrink-0 text-emerald-400" />
                      ) : (
                        <AlertCircle className="h-4 w-4 shrink-0 text-amber-400" />
                      )}
                      <span className="font-medium text-ink-primary truncate">
                        {s.original_filename} {s.page_number > 1 ? `(p.${s.page_number})` : ''}
                      </span>
                      <Badge
                        tone={
                          s.is_duplicate
                            ? 'red'
                            : s.is_accepted
                              ? 'emerald'
                              : 'amber'
                        }
                      >
                        {s.quality_status} · {s.quality_score}/100
                      </Badge>
                    </div>
                    <div className="text-ink-muted font-mono">
                      {s.width}×{s.height} · {s.line_count} lines · {s.patch_count} patches · slant {s.slant_angle.toFixed(1)}°
                    </div>
                    {s.quality_issues.length > 0 && (
                      <div className="text-amber-300/90">{s.quality_issues.join(' ')}</div>
                    )}
                  </div>

                  <div className="flex items-center gap-1.5">
                    <Button size="sm" variant="outline" onClick={() => openPreview(s.id)} title="Inspect preprocessing">
                      <Eye className="h-3.5 w-3.5" />
                    </Button>
                    <Button
                      size="sm"
                      variant="outline"
                      onClick={() => {
                        setReplacingSampleId(s.id)
                        replaceInputRef.current?.click()
                      }}
                      title="Replace page"
                    >
                      <RefreshCw className="h-3.5 w-3.5" />
                    </Button>
                    <Button
                      size="sm"
                      variant="danger"
                      onClick={() => handleDeleteSample(s.id)}
                      title="Delete page"
                    >
                      <Trash2 className="h-3.5 w-3.5" />
                    </Button>
                  </div>
                </div>
              ))
            )}
          </div>
        </Card>
      </div>

      {/* Preprocessing Preview Modal */}
      {previewData && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/75 p-4 backdrop-blur-sm">
          <div className="w-full max-w-4xl rounded-2xl border bg-surface-card p-6 max-h-[90vh] overflow-y-auto space-y-4">
            <div className="flex items-center justify-between">
              <h3 className="text-base font-bold text-ink-primary">
                15-Stage Handwriting Preprocessing Inspection
              </h3>
              <Button size="sm" variant="outline" onClick={() => setPreviewData(null)}>
                Close
              </Button>
            </div>
            <div className="grid gap-4 md:grid-cols-3 text-xs">
              <div>
                <div className="mb-1.5 font-semibold text-ink-secondary">Original Upload</div>
                <img src={previewData.original_base64} alt="Original" className="rounded-lg border w-full" />
              </div>
              <div>
                <div className="mb-1.5 font-semibold text-ink-secondary">Deskewed &amp; Normalized</div>
                <img src={previewData.processed_base64} alt="Processed" className="rounded-lg border w-full" />
              </div>
              <div>
                <div className="mb-1.5 font-semibold text-ink-secondary">Segmented Text Lines</div>
                <img src={previewData.lines_preview_base64} alt="Lines" className="rounded-lg border w-full" />
              </div>
            </div>
            {previewData.patch_previews_base64.length > 0 && (
              <div>
                <div className="mb-2 text-xs font-semibold text-ink-secondary">
                  Extracted 128×128 Style Patches (sample)
                </div>
                <div className="flex flex-wrap gap-2">
                  {previewData.patch_previews_base64.map((src, i) => (
                    <img key={i} src={src} alt={`Patch ${i + 1}`} className="h-16 w-16 rounded border bg-white" />
                  ))}
                </div>
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  )
}
