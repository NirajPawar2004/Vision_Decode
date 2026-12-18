import { describe, expect, it, vi, beforeEach } from 'vitest'
import { render, screen, fireEvent, waitFor } from '@testing-library/react'
import { MemoryRouter } from 'react-router-dom'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { EngineProvider } from '@/store/EngineContext'
import { AppRoutes } from '@/App'

function renderWithRoute(initialRoute = '/') {
  const client = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  })
  return render(
    <QueryClientProvider client={client}>
      <EngineProvider>
        <MemoryRouter initialEntries={[initialRoute]}>
          <AppRoutes />
        </MemoryRouter>
      </EngineProvider>
    </QueryClientProvider>
  )
}

function mockConnectedFetch() {
  sessionStorage.setItem('decode_vision_session_token', 'test-session-token')
  return vi.spyOn(globalThis, 'fetch').mockImplementation(async (url: RequestInfo | URL) => {
    const u = String(url)
    if (u.endsWith('/health')) {
      return new Response(
        JSON.stringify({
          status: 'ok',
          engine: 'Decode Vision',
          brand: 'Decode Labs',
          version: '1.0.0',
          pairing_required: false,
          cuda_available: true,
          execution_mode: 'CUDA',
          gpu_name: 'NVIDIA GeForce RTX 5050 Laptop GPU',
          database_ok: true,
        }),
        { status: 200, headers: { 'Content-Type': 'application/json' } }
      )
    }
    if (u.endsWith('/system/info')) {
      return new Response(
        JSON.stringify({
          app_name: 'Decode Vision',
          brand_name: 'Decode Labs',
          version: '1.0.0',
          env: 'test',
          data_dir: 'C:\\Local\\DecodeVision',
          hardware: {
            pytorch_version: '2.11.0+cu128',
            cuda_built_version: '12.8',
            cuda_available: true,
            cuda_device_count: 1,
            gpu_name: 'NVIDIA GeForce RTX 5050 Laptop GPU',
            compute_capability: 'sm_120 (12.0)',
            supported_cuda_arches: ['sm_120'],
            gpu_total_memory_mb: 8151,
            gpu_free_memory_mb: 7200,
            gpu_allocated_memory_mb: 0,
            cuda_tensor_verified: true,
            requested_mode: 'auto',
            active_device: 'cuda:0',
            execution_mode: 'CUDA',
            fallback_reason: null,
            amp_supported: true,
            cpu_name: 'Intel Core Ultra 7',
            cpu_cores_physical: 16,
            cpu_cores_logical: 16,
            ram_total_gb: 24,
            ram_used_gb: 10,
            ram_percent: 42,
          },
          database: { ok: true, integrity: 'ok', foreign_key_violations: 0, schema_version: 1, database_size_bytes: 4096 },
          overview_stats: {
            registered_writers: 0,
            accepted_pages: 0,
            total_uploaded_pages: 0,
            dna_model_trained: false,
            dna_model_status: 'Not Trained',
            last_training_date: null,
            last_validation_accuracy: null,
            last_test_accuracy: null,
            active_training_job: null,
            recent_activity: [],
          },
          models_status: {},
        }),
        { status: 200, headers: { 'Content-Type': 'application/json' } }
      )
    }
    if (u.endsWith('/recognition/digit')) {
      return new Response(
        JSON.stringify({
          predicted_text: '7',
          is_multi_digit: false,
          confidence: 0.985,
          top_predictions: [{ label: '7', probability: 0.985 }],
          all_probabilities: Array.from({ length: 10 }, (_, i) => ({
            label: String(i),
            probability: i === 7 ? 0.985 : 0.001,
          })),
          segments: [
            {
              index: 0,
              bbox: [10, 10, 50, 80],
              predicted_digit: '7',
              confidence: 0.985,
              top_predictions: [{ label: '7', probability: 0.985 }],
              preprocessed_base64: 'data:image/png;base64,iVBORw0KGgo=',
            },
          ],
          preprocessed_preview_base64: 'data:image/png;base64,iVBORw0KGgo=',
          latency_ms: 4.2,
          model_name: 'DigitNet',
          execution_device: 'CUDA',
        }),
        { status: 200, headers: { 'Content-Type': 'application/json' } }
      )
    }
    if (u.endsWith('/training/dataset-summary')) {
      return new Response(
        JSON.stringify({
          eligible_writers: 0,
          total_writers: 0,
          total_accepted_pages: 0,
          total_segments: 0,
          min_pages_required: 10,
          can_train: false,
          reason: 'At least 2 consented non-draft writers required.',
          writers: [],
        }),
        { status: 200, headers: { 'Content-Type': 'application/json' } }
      )
    }
    if (u.endsWith('/training/latest')) {
      return new Response(JSON.stringify({ has_job: false, job: null }), {
        status: 200,
        headers: { 'Content-Type': 'application/json' },
      })
    }
    return new Response('{}', { status: 200, headers: { 'Content-Type': 'application/json' } })
  })
}

describe('Decode Vision Frontend UI', () => {
  beforeEach(() => {
    vi.restoreAllMocks()
    sessionStorage.clear()
    localStorage.clear()
  })

  it('shows disconnected engine state safely without faking accuracy', async () => {
    vi.spyOn(globalThis, 'fetch').mockRejectedValue(new Error('Connection refused'))
    renderWithRoute('/')
    expect(await screen.findByText(/Welcome to Decode Vision/i)).toBeInTheDocument()
    expect(await screen.findByText(/Engine Offline/i)).toBeInTheDocument()
    expect(screen.getAllByText(/Unavailable/i).length).toBeGreaterThan(0)
  })

  it('displays Not Trained when connected before training a DNA model', async () => {
    mockConnectedFetch()
    renderWithRoute('/')
    expect(await screen.findByText(/Engine Connected/i)).toBeInTheDocument()
    expect(screen.getAllByText(/Not Trained/i).length).toBeGreaterThan(0)
  })

  it('opens local pairing modal when pairing_required', async () => {
    vi.spyOn(globalThis, 'fetch').mockImplementation(async (url: RequestInfo | URL) => {
      if (String(url).endsWith('/health')) {
        return new Response(
          JSON.stringify({
            status: 'ok',
            engine: 'Decode Vision',
            brand: 'Decode Labs',
            version: '1.0.0',
            pairing_required: true,
            cuda_available: false,
            execution_mode: 'CPU',
            gpu_name: null,
            database_ok: true,
          }),
          { status: 200, headers: { 'Content-Type': 'application/json' } }
        )
      }
      return new Response('{}', { status: 401 })
    })
    renderWithRoute('/')
    const pairBtn = await screen.findByRole('button', { name: /Pair Session/i })
    fireEvent.click(pairBtn)
    expect(await screen.findByText(/Connect Local AI Engine/i)).toBeInTheDocument()
  })

  it('renders Developers & About with exact developer names and no fabricated bios', async () => {
    vi.spyOn(globalThis, 'fetch').mockRejectedValue(new Error('offline'))
    renderWithRoute('/about')
    expect(await screen.findByText('Niraj Pawar')).toBeInTheDocument()
    expect(screen.getByText('Sathirani Middya')).toBeInTheDocument()
    expect(screen.getByText('Aachal Singh')).toBeInTheDocument()
    expect(
      screen.getByText(/Handwriting Recognition: A Computer Vision Approach for Efficient Text Classification/i)
    ).toBeInTheDocument()
  })

  it('supports theme toggle between dark and light mode', async () => {
    vi.spyOn(globalThis, 'fetch').mockRejectedValue(new Error('offline'))
    renderWithRoute('/')
    const btn = await screen.findByRole('button', { name: /Toggle theme/i })
    expect(document.documentElement.classList.contains('dark')).toBe(true)
    fireEvent.click(btn)
    await waitFor(() => {
      expect(document.documentElement.classList.contains('dark')).toBe(false)
    })
  })

  it('executes digit recognition from canvas and displays prediction', async () => {
    mockConnectedFetch()
    renderWithRoute('/recognition/digit')
    const recBtn = await screen.findByRole('button', { name: /^Recognize$/i })
    fireEvent.click(recBtn)
    expect(await screen.findByText(/98\.5%/i)).toBeInTheDocument()
    expect(screen.getByText(/DigitNet/i)).toBeInTheDocument()
  })

  it('shows writer registration form and toolkit labs tabs', async () => {
    mockConnectedFetch()
    renderWithRoute('/dna/register')
    expect(await screen.findByPlaceholderText(/Enter participant full name/i)).toBeInTheDocument()

    renderWithRoute('/toolkit')
    expect(await screen.findByText(/Decode Vision Toolkit Labs/i)).toBeInTheDocument()
    expect(screen.getByText(/1\. Optical Character Recognition/i)).toBeInTheDocument()
    expect(screen.getByText(/10\. Dataset Explorer/i)).toBeInTheDocument()
  })
})
