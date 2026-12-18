import React, { useState } from 'react'
import { NavLink, Outlet, useNavigate } from 'react-router-dom'
import {
  Activity,
  ChevronDown,
  ChevronRight,
  Cpu,
  Dna,
  Download,
  FileText,
  FlaskConical,
  Hash,
  Info,
  KeyRound,
  LayoutDashboard,
  Menu,
  Moon,
  Search,
  Settings,
  Sparkles,
  Sun,
  Type,
  UserPlus,
  Users,
  Wifi,
  WifiOff,
  X,
} from 'lucide-react'
import { useEngine } from '@/store/EngineContext'
import { BrandLogo } from '@/components/ui/BrandLogo'
import { Badge, Button, ToastContainer, cn } from '@/components/ui/Primitives'
import { DownloadDesktopModal, LocalPairingModal } from '@/components/ui/ConnectionModals'

interface NavGroupProps {
  title: string
  icon: React.ReactNode
  defaultOpen?: boolean
  children: React.ReactNode
}

const NavGroup: React.FC<NavGroupProps> = ({ title, icon, defaultOpen = true, children }) => {
  const [open, setOpen] = useState(defaultOpen)
  return (
    <div className="space-y-1">
      <button
        type="button"
        onClick={() => setOpen((o) => !o)}
        className="flex w-full items-center justify-between rounded-lg px-3 py-2 text-xs font-semibold uppercase tracking-wider text-ink-secondary hover:bg-surface-elevated hover:text-ink-primary"
      >
        <span className="flex items-center gap-2">
          {icon}
          {title}
        </span>
        {open ? <ChevronDown className="h-3.5 w-3.5" /> : <ChevronRight className="h-3.5 w-3.5" />}
      </button>
      {open && <div className="space-y-0.5 pl-3">{children}</div>}
    </div>
  )
}

const SideLink: React.FC<{ to: string; icon: React.ReactNode; label: string; onNavigate?: () => void }> = ({
  to,
  icon,
  label,
  onNavigate,
}) => (
  <NavLink
    to={to}
    end={to === '/'}
    onClick={onNavigate}
    className={({ isActive }) =>
      cn(
        'flex items-center gap-2.5 rounded-lg px-3 py-2 text-sm font-medium transition-colors',
        isActive
          ? 'bg-cyan-500/15 text-accent-cyan border border-cyan-500/30'
          : 'text-ink-secondary hover:bg-surface-elevated hover:text-ink-primary'
      )
    }
  >
    {icon}
    <span>{label}</span>
  </NavLink>
)

export const DashboardLayout: React.FC = () => {
  const {
    connectionState,
    health,
    systemInfo,
    theme,
    toggleTheme,
    setPairingModalOpen,
    setDownloadModalOpen,
    isDesktopMode,
  } = useEngine()
  const navigate = useNavigate()
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false)

  const closeMobile = () => setMobileMenuOpen(false)

  const renderSidebarLinks = () => (
    <nav aria-label="Primary Sidebar Navigation" className="flex-1 space-y-4 overflow-y-auto px-3 py-4">
      <SideLink to="/" icon={<LayoutDashboard className="h-4 w-4" />} label="Overview" onNavigate={closeMobile} />

      <NavGroup title="Handwriting DNA" icon={<Dna className="h-4 w-4 text-accent-violet" />}>
        <SideLink to="/dna/register" icon={<UserPlus className="h-4 w-4" />} label="Register Writer" onNavigate={closeMobile} />
        <SideLink to="/dna/profiles" icon={<Users className="h-4 w-4" />} label="Writer Profiles" onNavigate={closeMobile} />
        <SideLink to="/dna/train" icon={<Activity className="h-4 w-4" />} label="Train Model" onNavigate={closeMobile} />
        <SideLink to="/dna/check" icon={<Search className="h-4 w-4" />} label="Check Writing DNA" onNavigate={closeMobile} />
      </NavGroup>

      <NavGroup title="Text & Character" icon={<Sparkles className="h-4 w-4 text-accent-cyan" />}>
        <SideLink to="/recognition/digit" icon={<Hash className="h-4 w-4" />} label="Digit Recognition" onNavigate={closeMobile} />
        <SideLink to="/recognition/character" icon={<Type className="h-4 w-4" />} label="Character Recognition" onNavigate={closeMobile} />
        <SideLink to="/recognition/text" icon={<FileText className="h-4 w-4" />} label="Word & Text Recognition" onNavigate={closeMobile} />
      </NavGroup>

      <div className="pt-2 border-t space-y-1">
        <SideLink to="/toolkit" icon={<FlaskConical className="h-4 w-4" />} label="Toolkit Labs" onNavigate={closeMobile} />
        <SideLink to="/about" icon={<Info className="h-4 w-4" />} label="Developers & About" onNavigate={closeMobile} />
        <SideLink to="/settings" icon={<Settings className="h-4 w-4" />} label="Settings" onNavigate={closeMobile} />
      </div>
    </nav>
  )

  const gpuLabel =
    health?.execution_mode === 'CUDA'
      ? `CUDA · ${health.gpu_name?.replace('NVIDIA GeForce ', '') || 'NVIDIA GPU'}`
      : 'CPU Mode'

  return (
    <div className="flex h-screen w-full overflow-hidden bg-surface-canvas text-ink-primary">
      {/* Desktop Sidebar */}
      <aside className="hidden lg:flex w-64 shrink-0 flex-col border-r bg-surface-sidebar">
        <div className="flex h-16 items-center border-b px-4">
          <BrandLogo />
        </div>
        {renderSidebarLinks()}
        <div className="border-t p-3 text-[11px] text-ink-muted flex items-center justify-between">
          <span>Decode Vision</span>
          <span className="font-mono">v{health?.version || '1.0.0'}</span>
        </div>
      </aside>

      {/* Mobile Drawer */}
      {mobileMenuOpen && (
        <div className="fixed inset-0 z-40 flex lg:hidden">
          <div className="fixed inset-0 bg-black/60" onClick={closeMobile} />
          <aside className="relative z-50 flex w-72 flex-col bg-surface-sidebar border-r">
            <div className="flex h-16 items-center justify-between border-b px-4">
              <BrandLogo />
              <button type="button" onClick={closeMobile} className="p-1 text-ink-secondary">
                <X className="h-5 w-5" />
              </button>
            </div>
            {renderSidebarLinks()}
          </aside>
        </div>
      )}

      {/* Main Column */}
      <div className="flex flex-1 flex-col overflow-hidden">
        {/* Top Navigation Bar */}
        <header className="flex h-16 shrink-0 items-center justify-between border-b bg-surface-sidebar/95 px-4 lg:px-6 backdrop-blur">
          <div className="flex items-center gap-3">
            <button
              type="button"
              aria-label="Open navigation menu"
              onClick={() => setMobileMenuOpen(true)}
              className="rounded-lg border p-2 text-ink-secondary lg:hidden"
            >
              <Menu className="h-4 w-4" />
            </button>
            <div className="lg:hidden">
              <BrandLogo compact />
            </div>
            <div className="hidden sm:flex items-center gap-2 text-xs text-ink-secondary">
              <span className="font-semibold text-ink-primary">Decode Vision</span>
              <span>·</span>
              <span>Local AI Computer Vision Laboratory</span>
            </div>
          </div>

          <div className="flex items-center gap-2">
            {/* Engine Connection Status */}
            {connectionState === 'connected' ? (
              <Badge tone="emerald">
                <Wifi className="h-3 w-3" /> Engine Connected
              </Badge>
            ) : connectionState === 'pairing_required' ? (
              <button type="button" onClick={() => setPairingModalOpen(true)}>
                <Badge tone="amber" className="cursor-pointer hover:bg-amber-500/25">
                  <KeyRound className="h-3 w-3" /> Authorize Session
                </Badge>
              </button>
            ) : (
              <button type="button" onClick={() => setPairingModalOpen(true)}>
                <Badge tone="red" className="cursor-pointer hover:bg-red-500/25">
                  <WifiOff className="h-3 w-3" /> Engine Offline
                </Badge>
              </button>
            )}

            {/* GPU / CPU Execution Badge */}
            <Badge tone={health?.execution_mode === 'CUDA' ? 'cyan' : 'neutral'} className="hidden md:inline-flex">
              <Cpu className="h-3 w-3" /> {gpuLabel}
            </Badge>

            {/* Download Desktop button in website mode */}
            {!isDesktopMode && (
              <Button
                variant="outline"
                size="sm"
                className="hidden sm:inline-flex"
                onClick={() => setDownloadModalOpen(true)}
              >
                <Download className="h-3.5 w-3.5" /> Windows App
              </Button>
            )}

            <button
              type="button"
              aria-label="Toggle theme"
              onClick={toggleTheme}
              className="rounded-lg border bg-surface-elevated p-2 text-ink-secondary hover:text-ink-primary"
              title={theme === 'dark' ? 'Switch to light mode' : 'Switch to dark mode'}
            >
              {theme === 'dark' ? <Sun className="h-4 w-4" /> : <Moon className="h-4 w-4" />}
            </button>

            <button
              type="button"
              aria-label="Settings"
              onClick={() => navigate('/settings')}
              className="rounded-lg border bg-surface-elevated p-2 text-ink-secondary hover:text-ink-primary"
            >
              <Settings className="h-4 w-4" />
            </button>

            <span className="hidden xl:inline-block rounded-md border bg-surface-elevated px-2 py-1 font-mono text-[11px] text-ink-muted">
              v{systemInfo?.version || health?.version || '1.0.0'}
            </span>
          </div>
        </header>

        {/* Connection Banner when disconnected or unpaired */}
        {connectionState !== 'connected' && connectionState !== 'checking' && (
          <div className="border-b bg-amber-500/10 px-4 py-2.5 text-xs flex flex-wrap items-center justify-between gap-2">
            <div className="text-amber-200">
              {connectionState === 'pairing_required'
                ? 'Local AI Engine is running on 127.0.0.1. Authorize this browser session to access local AI features.'
                : 'Local AI Engine (127.0.0.1:8765) is not detected. Start the local engine or install Decode Vision for Windows.'}
            </div>
            <div className="flex items-center gap-2">
              <Button size="sm" onClick={() => setPairingModalOpen(true)}>
                {connectionState === 'pairing_required' ? 'Pair Session' : 'Connection Guide'}
              </Button>
              {!isDesktopMode && (
                <Button size="sm" variant="outline" onClick={() => setDownloadModalOpen(true)}>
                  Download Windows App
                </Button>
              )}
            </div>
          </div>
        )}

        {/* Routed Page Content */}
        <main className="flex-1 overflow-y-auto p-4 lg:p-6">
          <div className="mx-auto max-w-7xl">
            <Outlet />
          </div>
        </main>
      </div>

      <LocalPairingModal />
      <DownloadDesktopModal />
      <ToastContainer />
    </div>
  )
}
