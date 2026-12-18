import React, { useEffect, useRef, useState } from 'react'
import { useSearchParams } from 'react-router-dom'
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { Download, FlaskConical, Play, Upload } from 'lucide-react'
import { apiRequest, getApiBaseUrl, getSessionToken } from '@/services/api'
import { useEngine } from '@/store/EngineContext'
import { Badge, Button, Card, ErrorAlert } from '@/components/ui/Primitives'
import type { TextRecognitionResponse } from '@/types/api'

const LABS = [
  { id: 'ocr', title: '1. Optical Character Recognition' },
  { id: 'htr', title: '2. Handwriting Text Recognition' },
  { id: 'studio', title: '3. Image Processing Studio' },
  { id: 'segment', title: '4. Text Segmentation' },
  { id: 'features', title: '5. Feature Extraction' },
  { id: 'edges', title: '6. Edge Detection' },
  { id: 'scanner', title: '7. Document Scanner' },
  { id: 'quality', title: '8. Image Quality Analyzer' },
  { id: 'performance', title: '9. Model Performance Analyzer' },
  { id: 'dataset', title: '10. Dataset Explorer' },
] as const

type LabId = (typeof LABS)[number]['id']

export const ToolkitLabsPage: React.FC = () => {
  const [searchParams, setSearchParams] = useSearchParams()
  const { pushToast } = useEngine()

  const activeLab = (searchParams.get('lab') as LabId) || 'ocr'
  const setActiveLab = (id: LabId) => setSearchParams({ lab: id })

  const [file, setFile] = useState<File | null>(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const fileInputRef = useRef<HTMLInputElement | null>(null)

  // Lab-specific states
  const [ocrRes, setOcrRes] = useState<{
    extracted_text: string
    annotated_image_base64: string
    engine: string
    latency_ms: number
    regions: Array<{ text: string; confidence: number }>
  } | null>(null)
  const [ocrEdit, setOcrEdit] = useState('')

  const [htrRes, setHtrRes] = useState<TextRecognitionResponse | null>(null)
  const [htrEdit, setHtrEdit] = useState('')

  const [studioOp, setStudioOp] = useState('clahe')
  const [studioKernel, setStudioKernel] = useState(5)
  const [studioThresh, setStudioThresh] = useState(127)
  const [studioRes, setStudioRes] = useState<{
    original_base64: string
    processed_base64: string
    latency_ms: number
  } | null>(null)

  const [segMode, setSegMode] = useState('line')
  const [segRes, setSegRes] = useState<{
    mode: string
    count: number
    annotated_base64: string
    note: string | null
    boxes: Array<{ index: number; bbox: number[]; area: number; crop_base64: string | null }>
    latency_ms: number
  } | null>(null)

  const [featRes, setFeatRes] = useState<{
    hog_preview_base64: string
    lbp_preview_base64: string
    contours_preview_base64: string
    edges_preview_base64: string
    pixel_histogram: number[]
    metrics: Record<string, unknown>
    full_feature_vector: number[]
    latency_ms: number
  } | null>(null)

  const [edgeMethod, setEdgeMethod] = useState('canny')
  const [edgeT1, setEdgeT1] = useState(60)
  const [edgeT2, setEdgeT2] = useState(180)
  const [edgeRes, setEdgeRes] = useState<{
    original_base64: string
    edges_base64: string
    latency_ms: number
  } | null>(null)

  const [scanCorners, setScanCorners] = useState<string>('')
  const [scanEnhance, setScanEnhance] = useState(true)
  const [scanShadow, setScanShadow] = useState(true)
  const [scanRes, setScanRes] = useState<{
    original_base64: string
    scanned_base64: string
    detected_corners: number[][]
    auto_detected: boolean
    latency_ms: number
  } | null>(null)

  const [qualityRes, setQualityRes] = useState<{
    width: number
    height: number
    resolution_mp: number
    blur_laplacian_var: number
    brightness_mean: number
    contrast_std: number
    noise_estimate: number
    foreground_coverage: number
    quality_score: number
    suitability: string
    issues: string[]
    suggestions: string[]
    latency_ms: number
  } | null>(null)

  const [perfData, setPerfData] = useState<{
    pretrained_evaluations: Record<string, Record<string, unknown>>
    training_runs: Array<Record<string, unknown>>
  } | null>(null)

  const [datasetData, setDatasetData] = useState<{
    total_writers: number
    total_samples: number
    accepted_samples: number
    duplicate_samples: number
    invalid_samples: number
    total_segments: number
    writer_distribution: Array<{
      writer_id: number
      full_name: string
      accepted_count: number
      sample_count: number
      segment_count: number
      quality_score: number
    }>
    quality_distribution: Record<string, number>
    sample_previews: Array<{
      sample_id: number
      filename: string
      quality_status: string
      quality_score: number
      thumbnail_base64: string
    }>
  } | null>(null)

  useEffect(() => {
    setError(null)
    if (activeLab === 'performance') {
      void apiRequest<typeof perfData>('/toolkit/performance')
        .then(setPerfData)
        .catch((err) => setError((err as Error).message))
    } else if (activeLab === 'dataset') {
      void apiRequest<typeof datasetData>('/toolkit/dataset')
        .then(setDatasetData)
        .catch((err) => setError((err as Error).message))
    }
  }, [activeLab])

  const runCurrentLab = async () => {
    if (!file) {
      setError('Select an image or PDF file first.')
      return
    }
    setLoading(true)
    setError(null)
    try {
      const fd = new FormData()
      fd.append('file', file)

      if (activeLab === 'ocr') {
        const res = await apiRequest<NonNullable<typeof ocrRes>>('/toolkit/ocr', { method: 'POST', body: fd })
        setOcrRes(res)
        setOcrEdit(res.extracted_text)
      } else if (activeLab === 'htr') {
        const res = await apiRequest<TextRecognitionResponse>('/toolkit/htr', {
          method: 'POST',
          body: fd,
          timeoutMs: 120000,
        })
        setHtrRes(res)
        setHtrEdit(res.recognized_text)
      } else if (activeLab === 'studio') {
        fd.append('operation', studioOp)
        fd.append('params_json', JSON.stringify({ kernel_size: studioKernel, threshold: studioThresh }))
        const res = await apiRequest<NonNullable<typeof studioRes>>('/toolkit/preprocess', {
          method: 'POST',
          body: fd,
        })
        setStudioRes(res)
      } else if (activeLab === 'segment') {
        fd.append('mode', segMode)
        const res = await apiRequest<NonNullable<typeof segRes>>('/toolkit/segment', {
          method: 'POST',
          body: fd,
        })
        setSegRes(res)
      } else if (activeLab === 'features') {
        const res = await apiRequest<NonNullable<typeof featRes>>('/toolkit/features', {
          method: 'POST',
          body: fd,
        })
        setFeatRes(res)
      } else if (activeLab === 'edges') {
        fd.append('method', edgeMethod)
        fd.append('params_json', JSON.stringify({ threshold1: edgeT1, threshold2: edgeT2 }))
        const res = await apiRequest<NonNullable<typeof edgeRes>>('/toolkit/edges', {
          method: 'POST',
          body: fd,
        })
        setEdgeRes(res)
      } else if (activeLab === 'scanner') {
        if (scanCorners.trim()) fd.append('corners_json', scanCorners.trim())
        fd.append('enhance', String(scanEnhance))
        fd.append('shadow_removal', String(scanShadow))
        const res = await apiRequest<NonNullable<typeof scanRes>>('/toolkit/scan', {
          method: 'POST',
          body: fd,
        })
        setScanRes(res)
        setScanCorners(JSON.stringify(res.detected_corners.map((c) => c.map((n) => Math.round(n)))))
      } else if (activeLab === 'quality') {
        const res = await apiRequest<NonNullable<typeof qualityRes>>('/toolkit/quality', {
          method: 'POST',
          body: fd,
        })
        setQualityRes(res)
      }
    } catch (err) {
      setError((err as Error).message)
    } finally {
      setLoading(false)
    }
  }

  const downloadBase64 = (dataUri: string, filename: string) => {
    const a = document.createElement('a')
    a.href = dataUri
    a.download = filename
    a.click()
  }

  const exportTextDoc = async (text: string, format: 'txt' | 'docx' | 'pdf') => {
    const token = getSessionToken()
    const resp = await fetch(`${getApiBaseUrl()}/recognition/text/export`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        ...(token ? { 'X-Decode-Session': token } : {}),
      },
      body: JSON.stringify({ text, format, title: 'Decode Vision Toolkit Export' }),
    })
    const blob = await resp.blob()
    const url = URL.createObjectURL(blob)
    const a = document.createElement('a')
    a.href = url
    a.download = `toolkit_export.${format}`
    a.click()
    URL.revokeObjectURL(url)
  }

  const exportFeatures = async (fmt: 'csv' | 'json') => {
    if (!featRes) return
    const token = getSessionToken()
    const resp = await fetch(`${getApiBaseUrl()}/toolkit/features/export?fmt=${fmt}`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        ...(token ? { 'X-Decode-Session': token } : {}),
      },
      body: JSON.stringify({
        metrics: featRes.metrics,
        full_feature_vector: featRes.full_feature_vector,
      }),
    })
    const blob = await resp.blob()
    const url = URL.createObjectURL(blob)
    const a = document.createElement('a')
    a.href = url
    a.download = `handwriting_features.${fmt}`
    a.click()
    URL.revokeObjectURL(url)
    pushToast({ type: 'success', title: `Exported features (${fmt.toUpperCase()})` })
  }

  const exportDatasetZip = async () => {
    if (!window.confirm('Export all consented writer datasets from local storage?')) return
    const token = getSessionToken()
    const resp = await fetch(`${getApiBaseUrl()}/toolkit/dataset/export?confirmed_consent=true`, {
      headers: token ? { 'X-Decode-Session': token } : {},
    })
    if (!resp.ok) {
      setError('Failed to export dataset ZIP.')
      return
    }
    const blob = await resp.blob()
    const url = URL.createObjectURL(blob)
    const a = document.createElement('a')
    a.href = url
    a.download = 'decode_vision_consented_dataset.zip'
    a.click()
    URL.revokeObjectURL(url)
  }

  const needsFileUpload = activeLab !== 'performance' && activeLab !== 'dataset'

  return (
    <div className="space-y-6">
      <div>
        <Badge tone="neutral">Supporting Utilities</Badge>
        <h1 className="mt-1.5 text-2xl font-bold text-ink-primary flex items-center gap-2">
          <FlaskConical className="h-6 w-6 text-accent-cyan" /> Decode Vision Toolkit Labs
        </h1>
        <p className="text-sm text-ink-secondary">
          Ten modular computer vision laboratories executing real local OpenCV, RapidOCR, TrOCR, and scikit-learn/PyTorch pipelines.
        </p>
      </div>

      {/* Lab Selector Tabs */}
      <div className="flex flex-wrap gap-2">
        {LABS.map((lab) => (
          <button
            key={lab.id}
            type="button"
            onClick={() => setActiveLab(lab.id)}
            className={`rounded-lg border px-3 py-1.5 text-xs font-medium transition-colors ${
              activeLab === lab.id
                ? 'border-accent-cyan bg-cyan-500/15 text-accent-cyan'
                : 'bg-surface-card text-ink-secondary hover:text-ink-primary'
            }`}
          >
            {lab.title}
          </button>
        ))}
      </div>

      {error && <ErrorAlert title="Toolkit Lab Error" message={error} />}

      {/* File Upload + Controls Bar */}
      {needsFileUpload && (
        <Card className="flex flex-wrap items-center justify-between gap-4">
          <div className="flex items-center gap-3">
            <input
              ref={fileInputRef}
              type="file"
              accept=".png,.jpg,.jpeg,.bmp,.pdf"
              onChange={(e) => setFile(e.target.files?.[0] || null)}
              className="hidden"
            />
            <Button variant="outline" size="sm" onClick={() => fileInputRef.current?.click()}>
              <Upload className="h-3.5 w-3.5" /> {file ? file.name : 'Select Input File'}
            </Button>

            {activeLab === 'studio' && (
              <div className="flex flex-wrap items-center gap-2 text-xs">
                <select
                  value={studioOp}
                  onChange={(e) => setStudioOp(e.target.value)}
                  className="rounded-lg border bg-surface-canvas px-2.5 py-1.5 text-ink-primary"
                >
                  {[
                    'grayscale',
                    'binary',
                    'adaptive',
                    'otsu',
                    'gaussian_blur',
                    'median_blur',
                    'bilateral',
                    'denoise',
                    'contrast',
                    'clahe',
                    'sharpen',
                    'dilate',
                    'erode',
                    'open',
                    'close',
                  ].map((op) => (
                    <option key={op} value={op}>
                      {op}
                    </option>
                  ))}
                </select>
                <label className="flex items-center gap-1">
                  K:
                  <input
                    type="number"
                    min={3}
                    max={25}
                    step={2}
                    value={studioKernel}
                    onChange={(e) => setStudioKernel(Number(e.target.value))}
                    className="w-14 rounded border bg-surface-canvas px-2 py-1 font-mono"
                  />
                </label>
                <label className="flex items-center gap-1">
                  T:
                  <input
                    type="number"
                    min={0}
                    max={255}
                    value={studioThresh}
                    onChange={(e) => setStudioThresh(Number(e.target.value))}
                    className="w-16 rounded border bg-surface-canvas px-2 py-1 font-mono"
                  />
                </label>
              </div>
            )}

            {activeLab === 'segment' && (
              <select
                value={segMode}
                onChange={(e) => setSegMode(e.target.value)}
                className="rounded-lg border bg-surface-canvas px-2.5 py-1.5 text-xs text-ink-primary"
              >
                <option value="paragraph">Paragraph Segmentation</option>
                <option value="line">Line Segmentation</option>
                <option value="word">Word Segmentation</option>
                <option value="character">Character Segmentation</option>
                <option value="components">Connected Components</option>
              </select>
            )}

            {activeLab === 'edges' && (
              <div className="flex items-center gap-2 text-xs">
                <select
                  value={edgeMethod}
                  onChange={(e) => setEdgeMethod(e.target.value)}
                  className="rounded-lg border bg-surface-canvas px-2.5 py-1.5 text-ink-primary"
                >
                  <option value="canny">Canny</option>
                  <option value="sobel">Sobel</option>
                  <option value="laplacian">Laplacian</option>
                  <option value="prewitt">Prewitt</option>
                </select>
                {edgeMethod === 'canny' && (
                  <>
                    <input
                      type="number"
                      value={edgeT1}
                      onChange={(e) => setEdgeT1(Number(e.target.value))}
                      className="w-16 rounded border bg-surface-canvas px-2 py-1 font-mono"
                    />
                    <input
                      type="number"
                      value={edgeT2}
                      onChange={(e) => setEdgeT2(Number(e.target.value))}
                      className="w-16 rounded border bg-surface-canvas px-2 py-1 font-mono"
                    />
                  </>
                )}
              </div>
            )}

            {activeLab === 'scanner' && (
              <div className="flex flex-wrap items-center gap-3 text-xs">
                <label className="flex items-center gap-1.5">
                  <input
                    type="checkbox"
                    checked={scanShadow}
                    onChange={(e) => setScanShadow(e.target.checked)}
                  />
                  Shadow Removal
                </label>
                <label className="flex items-center gap-1.5">
                  <input
                    type="checkbox"
                    checked={scanEnhance}
                    onChange={(e) => setScanEnhance(e.target.checked)}
                  />
                  Enhance
                </label>
                <input
                  type="text"
                  value={scanCorners}
                  onChange={(e) => setScanCorners(e.target.value)}
                  placeholder="Optional manual corners [[x,y],...]"
                  className="w-56 rounded border bg-surface-canvas px-2 py-1 font-mono text-[11px]"
                />
              </div>
            )}
          </div>

          <Button onClick={() => void runCurrentLab()} disabled={!file || loading}>
            <Play className="h-4 w-4" /> {loading ? 'Running...' : 'Execute Lab'}
          </Button>
        </Card>
      )}

      {/* Lab 1: OCR */}
      {activeLab === 'ocr' && ocrRes && (
        <div className="grid gap-5 lg:grid-cols-2">
          <Card>
            <div className="mb-2 text-xs font-semibold text-ink-secondary">
              Detected Text Regions ({ocrRes.regions.length}) · {ocrRes.latency_ms} ms
            </div>
            <img src={ocrRes.annotated_image_base64} alt="OCR regions" className="rounded-lg border w-full" />
          </Card>
          <Card className="space-y-3">
            <div className="flex justify-between items-center">
              <div className="text-xs font-semibold text-ink-secondary">Extracted Text ({ocrRes.engine})</div>
              <Button size="sm" variant="outline" onClick={() => void exportTextDoc(ocrEdit, 'txt')}>
                <Download className="h-3.5 w-3.5" /> Export TXT
              </Button>
            </div>
            <textarea
              rows={10}
              value={ocrEdit}
              onChange={(e) => setOcrEdit(e.target.value)}
              className="w-full rounded-xl border bg-surface-canvas p-3 font-mono text-xs text-ink-primary"
            />
          </Card>
        </div>
      )}

      {/* Lab 2: HTR */}
      {activeLab === 'htr' && htrRes && (
        <div className="grid gap-5 lg:grid-cols-2">
          <Card>
            <div className="mb-2 text-xs font-semibold text-ink-secondary">
              Segmented Lines ({htrRes.line_count}) · {htrRes.latency_ms} ms
            </div>
            <img src={htrRes.preprocessed_preview_base64} alt="HTR lines" className="rounded-lg border w-full" />
          </Card>
          <Card className="space-y-3">
            <div className="flex flex-wrap gap-2 justify-between items-center">
              <div className="text-xs font-semibold text-ink-secondary">Transcribed Handwriting</div>
              <div className="flex gap-1.5">
                <Button size="sm" variant="outline" onClick={() => void exportTextDoc(htrEdit, 'txt')}>TXT</Button>
                <Button size="sm" variant="outline" onClick={() => void exportTextDoc(htrEdit, 'docx')}>DOCX</Button>
                <Button size="sm" variant="outline" onClick={() => void exportTextDoc(htrEdit, 'pdf')}>PDF</Button>
              </div>
            </div>
            <textarea
              rows={10}
              value={htrEdit}
              onChange={(e) => setHtrEdit(e.target.value)}
              className="w-full rounded-xl border bg-surface-canvas p-3 font-mono text-xs text-ink-primary"
            />
          </Card>
        </div>
      )}

      {/* Lab 3: Image Processing Studio */}
      {activeLab === 'studio' && studioRes && (
        <div className="grid gap-5 lg:grid-cols-2">
          <Card>
            <div className="mb-2 text-xs font-semibold text-ink-secondary">Original</div>
            <img src={studioRes.original_base64} alt="Original" className="rounded-lg border w-full" />
          </Card>
          <Card className="space-y-3">
            <div className="flex justify-between items-center">
              <span className="text-xs font-semibold text-ink-secondary">
                Processed ({studioOp}) · {studioRes.latency_ms} ms
              </span>
              <Button
                size="sm"
                variant="outline"
                onClick={() => downloadBase64(studioRes.processed_base64, `studio_${studioOp}.png`)}
              >
                <Download className="h-3.5 w-3.5" /> Download PNG
              </Button>
            </div>
            <img src={studioRes.processed_base64} alt="Processed" className="rounded-lg border w-full" />
          </Card>
        </div>
      )}

      {/* Lab 4: Text Segmentation */}
      {activeLab === 'segment' && segRes && (
        <div className="space-y-4">
          {segRes.note && (
            <div className="rounded-xl border border-amber-500/30 bg-amber-500/10 p-3 text-xs text-amber-200">
              {segRes.note}
            </div>
          )}
          <div className="grid gap-5 lg:grid-cols-2">
            <Card>
              <div className="mb-2 text-xs font-semibold text-ink-secondary">
                {segRes.mode.toUpperCase()} Bounding Boxes ({segRes.count}) · {segRes.latency_ms} ms
              </div>
              <img src={segRes.annotated_base64} alt="Segmented" className="rounded-lg border w-full" />
            </Card>
            <Card className="space-y-3">
              <div className="text-xs font-semibold text-ink-secondary">Extracted Crops (Preview)</div>
              <div className="grid grid-cols-3 gap-2 max-h-96 overflow-y-auto">
                {segRes.boxes
                  .filter((b) => b.crop_base64)
                  .map((b) => (
                    <div key={b.index} className="rounded border bg-surface-elevated p-1.5 text-center text-[10px]">
                      <img src={b.crop_base64!} alt={`Crop ${b.index}`} className="mx-auto max-h-16 object-contain" />
                      <div className="mt-1 font-mono text-ink-muted">#{b.index}</div>
                    </div>
                  ))}
              </div>
            </Card>
          </div>
        </div>
      )}

      {/* Lab 5: Feature Extraction */}
      {activeLab === 'features' && featRes && (
        <div className="space-y-5">
          <div className="flex justify-end gap-2">
            <Button size="sm" variant="outline" onClick={() => void exportFeatures('csv')}>
              <Download className="h-3.5 w-3.5" /> Export CSV
            </Button>
            <Button size="sm" variant="outline" onClick={() => void exportFeatures('json')}>
              <Download className="h-3.5 w-3.5" /> Export JSON
            </Button>
          </div>
          <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
            <Card>
              <div className="mb-2 text-xs font-semibold">HOG Visualization</div>
              <img src={featRes.hog_preview_base64} alt="HOG" className="rounded border w-full" />
            </Card>
            <Card>
              <div className="mb-2 text-xs font-semibold">LBP Texture Map</div>
              <img src={featRes.lbp_preview_base64} alt="LBP" className="rounded border w-full" />
            </Card>
            <Card>
              <div className="mb-2 text-xs font-semibold">Stroke Contours</div>
              <img src={featRes.contours_preview_base64} alt="Contours" className="rounded border w-full" />
            </Card>
            <Card>
              <div className="mb-2 text-xs font-semibold">Canny Edge Map</div>
              <img src={featRes.edges_preview_base64} alt="Edges" className="rounded border w-full" />
            </Card>
          </div>
          <div className="grid gap-5 lg:grid-cols-2">
            <Card>
              <div className="mb-2 text-xs font-semibold">Extracted Stroke Geometry Metrics</div>
              <dl className="grid grid-cols-2 gap-2 text-xs font-mono">
                {Object.entries(featRes.metrics).map(([k, v]) => (
                  <div key={k} className="rounded bg-surface-elevated p-2">
                    <dt className="text-[10px] text-ink-muted">{k}</dt>
                    <dd className="text-ink-primary font-semibold">{String(v)}</dd>
                  </div>
                ))}
              </dl>
            </Card>
            <Card>
              <div className="mb-2 text-xs font-semibold">Pixel Intensity Histogram (64 bins)</div>
              <div className="h-56 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={featRes.pixel_histogram.map((c, i) => ({ bin: i, count: c }))}>
                    <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.15)" />
                    <XAxis dataKey="bin" stroke="#94a3b8" fontSize={10} />
                    <YAxis stroke="#94a3b8" fontSize={10} />
                    <Tooltip />
                    <Bar dataKey="count" fill="#8B5CF6" />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </Card>
          </div>
        </div>
      )}

      {/* Lab 6: Edge Detection */}
      {activeLab === 'edges' && edgeRes && (
        <div className="grid gap-5 lg:grid-cols-2">
          <Card>
            <div className="mb-2 text-xs font-semibold text-ink-secondary">Original</div>
            <img src={edgeRes.original_base64} alt="Original" className="rounded border w-full" />
          </Card>
          <Card>
            <div className="mb-2 flex justify-between items-center">
              <span className="text-xs font-semibold text-ink-secondary">
                {edgeMethod.toUpperCase()} Edges · {edgeRes.latency_ms} ms
              </span>
              <Button size="sm" variant="outline" onClick={() => downloadBase64(edgeRes.edges_base64, `edges_${edgeMethod}.png`)}>
                <Download className="h-3.5 w-3.5" /> PNG
              </Button>
            </div>
            <img src={edgeRes.edges_base64} alt="Edges" className="rounded border w-full" />
          </Card>
        </div>
      )}

      {/* Lab 7: Document Scanner */}
      {activeLab === 'scanner' && scanRes && (
        <div className="grid gap-5 lg:grid-cols-2">
          <Card>
            <div className="mb-2 text-xs font-semibold text-ink-secondary">
              Original ({scanRes.auto_detected ? 'Auto Boundary Detected' : 'Manual/Fallback Frame'})
            </div>
            <img src={scanRes.original_base64} alt="Original doc" className="rounded border w-full" />
          </Card>
          <Card>
            <div className="mb-2 flex justify-between items-center">
              <span className="text-xs font-semibold text-ink-secondary">
                Perspective-Corrected Scan · {scanRes.latency_ms} ms
              </span>
              <Button size="sm" variant="outline" onClick={() => downloadBase64(scanRes.scanned_base64, 'scanned_doc.png')}>
                <Download className="h-3.5 w-3.5" /> Download Scan
              </Button>
            </div>
            <img src={scanRes.scanned_base64} alt="Scanned doc" className="rounded border w-full" />
          </Card>
        </div>
      )}

      {/* Lab 8: Image Quality Analyzer */}
      {activeLab === 'quality' && qualityRes && (
        <Card className="space-y-4">
          <div className="flex items-center justify-between">
            <div>
              <Badge tone={qualityRes.suitability === 'Rejected' ? 'red' : 'emerald'}>
                Suitability: {qualityRes.suitability}
              </Badge>
              <div className="mt-1 font-mono text-2xl font-bold text-accent-cyan">
                Quality Score: {qualityRes.quality_score} / 100
              </div>
            </div>
            <span className="font-mono text-xs text-ink-muted">{qualityRes.latency_ms} ms</span>
          </div>
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 text-xs font-mono">
            <div className="rounded-lg bg-surface-elevated p-3">
              <div className="text-ink-muted">Resolution</div>
              <div className="font-bold">{qualityRes.width}×{qualityRes.height} ({qualityRes.resolution_mp} MP)</div>
            </div>
            <div className="rounded-lg bg-surface-elevated p-3">
              <div className="text-ink-muted">Blur (Laplacian Var)</div>
              <div className="font-bold">{qualityRes.blur_laplacian_var}</div>
            </div>
            <div className="rounded-lg bg-surface-elevated p-3">
              <div className="text-ink-muted">Brightness / Contrast</div>
              <div className="font-bold">{qualityRes.brightness_mean} / {qualityRes.contrast_std}</div>
            </div>
            <div className="rounded-lg bg-surface-elevated p-3">
              <div className="text-ink-muted">Noise / Foreground</div>
              <div className="font-bold">{qualityRes.noise_estimate} / {(qualityRes.foreground_coverage * 100).toFixed(2)}%</div>
            </div>
          </div>
          <div className="grid gap-4 sm:grid-cols-2 text-xs">
            <div className="rounded-xl border bg-surface-elevated p-3">
              <div className="font-semibold text-ink-primary mb-1">Detected Issues</div>
              {qualityRes.issues.length === 0 ? (
                <div className="text-emerald-400">No quality issues detected.</div>
              ) : (
                <ul className="list-disc pl-4 text-amber-300 space-y-0.5">
                  {qualityRes.issues.map((i, idx) => <li key={idx}>{i}</li>)}
                </ul>
              )}
            </div>
            <div className="rounded-xl border bg-surface-elevated p-3">
              <div className="font-semibold text-ink-primary mb-1">Actionable Suggestions</div>
              <ul className="list-disc pl-4 text-ink-secondary space-y-0.5">
                {qualityRes.suggestions.map((s, idx) => <li key={idx}>{s}</li>)}
              </ul>
            </div>
          </div>
        </Card>
      )}

      {/* Lab 9: Model Performance Analyzer */}
      {activeLab === 'performance' && perfData && (
        <div className="space-y-4">
          <div className="flex justify-end">
            <Button
              size="sm"
              variant="outline"
              onClick={() => {
                const blob = new Blob([JSON.stringify(perfData, null, 2)], { type: 'application/json' })
                const url = URL.createObjectURL(blob)
                const a = document.createElement('a')
                a.href = url
                a.download = 'decode_vision_evaluation_report.json'
                a.click()
                URL.revokeObjectURL(url)
              }}
            >
              <Download className="h-3.5 w-3.5" /> Export Evaluation JSON
            </Button>
          </div>
          <div className="grid gap-4 md:grid-cols-2">
            {Object.entries(perfData.pretrained_evaluations).map(([key, metrics]) => (
              <Card key={key} className="space-y-2 text-xs">
                <Badge tone="cyan">{key}</Badge>
                <pre className="overflow-x-auto rounded-lg bg-surface-canvas p-3 font-mono text-[11px] text-ink-secondary">
                  {JSON.stringify(metrics, null, 2)}
                </pre>
              </Card>
            ))}
          </div>
          <Card className="space-y-2">
            <h3 className="text-sm font-bold text-ink-primary">Handwriting DNA Training Runs</h3>
            {perfData.training_runs.length === 0 ? (
              <p className="text-xs text-ink-muted">No Handwriting DNA training runs recorded yet.</p>
            ) : (
              <div className="overflow-x-auto text-xs">
                <table className="w-full text-left font-mono">
                  <thead>
                    <tr className="border-b text-ink-muted">
                      <th className="pb-2">Job</th>
                      <th className="pb-2">Status</th>
                      <th className="pb-2">Device</th>
                      <th className="pb-2">Val Acc</th>
                      <th className="pb-2">Test Acc</th>
                      <th className="pb-2">Macro F1</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y">
                    {perfData.training_runs.map((r, i) => (
                      <tr key={i}>
                        <td className="py-2">{String(r.job_id)}</td>
                        <td className="py-2">{String(r.status)}</td>
                        <td className="py-2">{String(r.device_used)}</td>
                        <td className="py-2">{r.val_accuracy != null ? `${(Number(r.val_accuracy) * 100).toFixed(1)}%` : '—'}</td>
                        <td className="py-2">{r.test_accuracy != null ? `${(Number(r.test_accuracy) * 100).toFixed(1)}%` : '—'}</td>
                        <td className="py-2">{r.macro_f1 != null ? Number(r.macro_f1).toFixed(3) : '—'}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </Card>
        </div>
      )}

      {/* Lab 10: Dataset Explorer */}
      {activeLab === 'dataset' && datasetData && (
        <div className="space-y-5">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="grid grid-cols-2 sm:grid-cols-5 gap-3 flex-1 text-center text-xs">
              <Card><div className="font-mono text-xl font-bold">{datasetData.total_writers}</div><div className="text-ink-muted">Writers</div></Card>
              <Card><div className="font-mono text-xl font-bold">{datasetData.total_samples}</div><div className="text-ink-muted">Total Pages</div></Card>
              <Card><div className="font-mono text-xl font-bold text-emerald-400">{datasetData.accepted_samples}</div><div className="text-ink-muted">Accepted</div></Card>
              <Card><div className="font-mono text-xl font-bold text-amber-400">{datasetData.duplicate_samples}</div><div className="text-ink-muted">Duplicates</div></Card>
              <Card><div className="font-mono text-xl font-bold text-accent-cyan">{datasetData.total_segments}</div><div className="text-ink-muted">Segments</div></Card>
            </div>
            <Button size="sm" variant="outline" onClick={() => void exportDatasetZip()}>
              <Download className="h-3.5 w-3.5" /> Export Consented Dataset ZIP
            </Button>
          </div>

          {datasetData.writer_distribution.length > 0 && (
            <Card>
              <h3 className="mb-3 text-sm font-bold text-ink-primary">Accepted Pages per Registered Writer</h3>
              <div className="h-56 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={datasetData.writer_distribution}>
                    <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.15)" />
                    <XAxis dataKey="full_name" stroke="#94a3b8" fontSize={11} />
                    <YAxis stroke="#94a3b8" fontSize={11} />
                    <Tooltip />
                    <Bar dataKey="accepted_count" name="Accepted Pages" fill="#22D3EE" radius={[4, 4, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </Card>
          )}
        </div>
      )}
    </div>
  )
}
