import React, { createContext, useCallback, useContext, useEffect, useState } from 'react'
import { apiRequest, ApiError, getSessionToken, setSessionToken } from '@/services/api'
import type { HealthResponse, SystemInfoResponse } from '@/types/api'

export type ConnectionState = 'checking' | 'connected' | 'pairing_required' | 'disconnected'

export interface ToastItem {
  id: string
  type: 'success' | 'error' | 'info' | 'warning'
  title: string
  description?: string
}

interface EngineContextValue {
  connectionState: ConnectionState
  health: HealthResponse | null
  systemInfo: SystemInfoResponse | null
  theme: 'dark' | 'light'
  toggleTheme: () => void
  setTheme: (theme: 'dark' | 'light') => void
  refreshEngine: () => Promise<void>
  pairingModalOpen: boolean
  setPairingModalOpen: (open: boolean) => void
  downloadModalOpen: boolean
  setDownloadModalOpen: (open: boolean) => void
  isDesktopMode: boolean
  toasts: ToastItem[]
  pushToast: (toast: Omit<ToastItem, 'id'>) => void
  dismissToast: (id: string) => void
}

const EngineContext = createContext<EngineContextValue | undefined>(undefined)

export const EngineProvider: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const [connectionState, setConnectionState] = useState<ConnectionState>('checking')
  const [health, setHealth] = useState<HealthResponse | null>(null)
  const [systemInfo, setSystemInfo] = useState<SystemInfoResponse | null>(null)
  const [pairingModalOpen, setPairingModalOpen] = useState(false)
  const [downloadModalOpen, setDownloadModalOpen] = useState(false)
  const [toasts, setToasts] = useState<ToastItem[]>([])
  const [theme, setThemeState] = useState<'dark' | 'light'>(() => {
    const saved = localStorage.getItem('decode_vision_theme')
    return saved === 'light' ? 'light' : 'dark'
  })

  const isDesktopMode = Boolean(window.decodeDesktop?.isDesktop)

  useEffect(() => {
    const root = document.documentElement
    if (theme === 'dark') {
      root.classList.add('dark')
    } else {
      root.classList.remove('dark')
    }
    localStorage.setItem('decode_vision_theme', theme)
  }, [theme])

  const pushToast = useCallback((toast: Omit<ToastItem, 'id'>) => {
    const id = `${Date.now()}_${Math.random().toString(36).slice(2, 7)}`
    setToasts((prev) => [...prev.slice(-4), { ...toast, id }])
    setTimeout(() => {
      setToasts((prev) => prev.filter((t) => t.id !== id))
    }, 5000)
  }, [])

  const dismissToast = useCallback((id: string) => {
    setToasts((prev) => prev.filter((t) => t.id !== id))
  }, [])

  const refreshEngine = useCallback(async () => {
    try {
      const h = await apiRequest<HealthResponse>('/health', { skipAuth: true, timeoutMs: 4000 })
      setHealth(h)

      // Check session token authorization
      const token = getSessionToken()
      if (!token) {
        setSystemInfo(null)
        setConnectionState('pairing_required')
        return
      }

      try {
        const info = await apiRequest<SystemInfoResponse>('/system/info', { timeoutMs: 6000 })
        setSystemInfo(info)
        setConnectionState('connected')
      } catch (err) {
        if (err instanceof ApiError && err.status === 401) {
          if (!isDesktopMode) setSessionToken(null)
          setSystemInfo(null)
          setConnectionState('pairing_required')
        } else {
          setConnectionState('disconnected')
        }
      }
    } catch {
      setHealth(null)
      setSystemInfo(null)
      setConnectionState('disconnected')
    }
  }, [isDesktopMode])

  useEffect(() => {
    void refreshEngine()
    const interval = setInterval(() => {
      void refreshEngine()
    }, 12000)
    return () => clearInterval(interval)
  }, [refreshEngine])

  const setTheme = useCallback(
    (next: 'dark' | 'light') => {
      setThemeState(next)
      if (connectionState === 'connected') {
        void apiRequest('/settings', {
          method: 'PATCH',
          body: JSON.stringify({ theme: next }),
        }).catch(() => {})
      }
    },
    [connectionState]
  )

  const toggleTheme = useCallback(() => {
    setTheme(theme === 'dark' ? 'light' : 'dark')
  }, [setTheme, theme])

  return (
    <EngineContext.Provider
      value={{
        connectionState,
        health,
        systemInfo,
        theme,
        toggleTheme,
        setTheme,
        refreshEngine,
        pairingModalOpen,
        setPairingModalOpen,
        downloadModalOpen,
        setDownloadModalOpen,
        isDesktopMode,
        toasts,
        pushToast,
        dismissToast,
      }}
    >
      {children}
    </EngineContext.Provider>
  )
}

export function useEngine(): EngineContextValue {
  const ctx = useContext(EngineContext)
  if (!ctx) throw new Error('useEngine must be used inside EngineProvider')
  return ctx
}
