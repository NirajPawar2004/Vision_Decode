export class ApiError extends Error {
  code: string
  status: number
  hint?: string

  constructor(message: string, code = 'API_ERROR', status = 500, hint?: string) {
    super(message)
    this.code = code
    this.status = status
    this.hint = hint
  }
}

const SESSION_STORAGE_KEY = 'decode_vision_session_token'

export function getApiBaseUrl(): string {
  const desktopApi = window.decodeDesktop?.getApiBaseUrl?.()
  if (desktopApi) return desktopApi
  return import.meta.env.VITE_LOCAL_API_URL || 'http://127.0.0.1:8765/api/v1'
}

export function getWsBaseUrl(): string {
  const api = getApiBaseUrl()
  return api.replace(/^http:/i, 'ws:').replace(/^https:/i, 'wss:')
}

export function getSessionToken(): string | null {
  const desktopToken = window.decodeDesktop?.getSessionToken?.()
  if (desktopToken) return desktopToken
  return sessionStorage.getItem(SESSION_STORAGE_KEY)
}

export function setSessionToken(token: string | null): void {
  if (!token) {
    sessionStorage.removeItem(SESSION_STORAGE_KEY)
  } else {
    sessionStorage.setItem(SESSION_STORAGE_KEY, token)
  }
}

export async function apiRequest<T>(
  path: string,
  options: RequestInit & { timeoutMs?: number; skipAuth?: boolean } = {}
): Promise<T> {
  const { timeoutMs = 45000, skipAuth = false, headers: customHeaders, ...rest } = options
  const controller = new AbortController()
  const timer = setTimeout(() => controller.abort(), timeoutMs)

  if (options.signal) {
    options.signal.addEventListener('abort', () => controller.abort(), { once: true })
  }

  const headers = new Headers(customHeaders || {})
  if (!skipAuth) {
    const token = getSessionToken()
    if (token) {
      headers.set('X-Decode-Session', token)
    }
  }
  if (!(rest.body instanceof FormData) && !headers.has('Content-Type') && rest.body) {
    headers.set('Content-Type', 'application/json')
  }

  try {
    const resp = await fetch(`${getApiBaseUrl()}${path}`, {
      ...rest,
      headers,
      signal: controller.signal,
    })

    if (!resp.ok) {
      let msg = `Request failed with status ${resp.status}`
      let code = 'HTTP_ERROR'
      let hint: string | undefined
      try {
        const data = await resp.json()
        if (data?.error) {
          msg = data.error.message || msg
          code = data.error.code || code
          hint = data.error.hint
        } else if (data?.detail) {
          msg = typeof data.detail === 'string' ? data.detail : JSON.stringify(data.detail)
          code = resp.status === 401 ? 'UNAUTHORIZED' : code
        }
      } catch {
        // non-JSON response
      }
      throw new ApiError(msg, code, resp.status, hint)
    }

    const contentType = resp.headers.get('content-type') || ''
    if (contentType.includes('application/json')) {
      return (await resp.json()) as T
    }
    return (await resp.blob()) as unknown as T
  } catch (err) {
    if (err instanceof ApiError) throw err
    if ((err as Error).name === 'AbortError') {
      throw new ApiError('Request timed out or was cancelled.', 'TIMEOUT', 408)
    }
    throw new ApiError(
      'Unable to reach Decode Vision Local AI Engine on 127.0.0.1.',
      'ENGINE_UNREACHABLE',
      0,
      'Ensure the Decode Vision local engine is running and browser local-network access is permitted.'
    )
  } finally {
    clearTimeout(timer)
  }
}

export async function fetchAuthenticatedBlobUrl(apiPath: string): Promise<string> {
  const token = getSessionToken()
  const headers: Record<string, string> = {}
  if (token) headers['X-Decode-Session'] = token
  const url = apiPath.startsWith('http')
    ? apiPath
    : apiPath.startsWith('/api/v1')
      ? `${getApiBaseUrl().replace(/\/api\/v1$/, '')}${apiPath}`
      : `${getApiBaseUrl()}${apiPath}`
  const resp = await fetch(url, { headers })
  if (!resp.ok) throw new Error('Failed to load protected image')
  const blob = await resp.blob()
  return URL.createObjectURL(blob)
}
