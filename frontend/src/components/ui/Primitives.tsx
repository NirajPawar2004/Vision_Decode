import React from 'react'
import { clsx } from 'clsx'
import { twMerge } from 'tailwind-merge'
import { AlertTriangle, CheckCircle2, Info, X, XCircle } from 'lucide-react'
import { useEngine } from '@/store/EngineContext'

export function cn(...inputs: Array<string | undefined | false | null>) {
  return twMerge(clsx(inputs))
}

export const Card: React.FC<React.HTMLAttributes<HTMLDivElement>> = ({ className, children, ...props }) => (
  <div
    className={cn(
      'rounded-xl border bg-surface-card p-5 shadow-sm transition-colors',
      className
    )}
    {...props}
  >
    {children}
  </div>
)

type ButtonVariant = 'primary' | 'secondary' | 'outline' | 'danger' | 'ghost'

export const Button: React.FC<
  React.ButtonHTMLAttributes<HTMLButtonElement> & {
    variant?: ButtonVariant
    size?: 'sm' | 'md' | 'lg'
  }
> = ({ variant = 'primary', size = 'md', className, children, ...props }) => {
  const styles: Record<ButtonVariant, string> = {
    primary:
      'bg-accent-cyan text-slate-950 font-semibold hover:bg-cyan-300 disabled:opacity-50',
    secondary:
      'bg-accent-blue text-white font-semibold hover:bg-blue-500 disabled:opacity-50',
    outline:
      'border bg-surface-elevated text-ink-primary hover:border-accent-cyan/60 disabled:opacity-50',
    danger:
      'bg-red-500/15 border border-red-500/40 text-red-400 hover:bg-red-500/25 disabled:opacity-50',
    ghost: 'text-ink-secondary hover:bg-surface-elevated hover:text-ink-primary disabled:opacity-50',
  }
  const sizes = {
    sm: 'px-3 py-1.5 text-xs rounded-lg',
    md: 'px-4 py-2 text-sm rounded-lg',
    lg: 'px-5 py-2.5 text-sm rounded-xl',
  }
  return (
    <button
      className={cn(
        'inline-flex items-center justify-center gap-2 transition-colors focus:outline-none focus:ring-2 focus:ring-accent-cyan/60 cursor-pointer disabled:cursor-not-allowed',
        styles[variant],
        sizes[size],
        className
      )}
      {...props}
    >
      {children}
    </button>
  )
}

export const Badge: React.FC<{
  tone?: 'cyan' | 'blue' | 'violet' | 'emerald' | 'amber' | 'red' | 'neutral'
  children: React.ReactNode
  className?: string
}> = ({ tone = 'neutral', children, className }) => {
  const map = {
    cyan: 'bg-cyan-500/15 text-cyan-400 border-cyan-500/30',
    blue: 'bg-blue-500/15 text-blue-400 border-blue-500/30',
    violet: 'bg-violet-500/15 text-violet-400 border-violet-500/30',
    emerald: 'bg-emerald-500/15 text-emerald-400 border-emerald-500/30',
    amber: 'bg-amber-500/15 text-amber-400 border-amber-500/30',
    red: 'bg-red-500/15 text-red-400 border-red-500/30',
    neutral: 'bg-surface-elevated text-ink-secondary border-slate-500/20',
  }
  return (
    <span
      className={cn(
        'inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-xs font-medium',
        map[tone],
        className
      )}
    >
      {children}
    </span>
  )
}

export const ProgressBar: React.FC<{ value: number; className?: string }> = ({ value, className }) => (
  <div className={cn('h-2 w-full overflow-hidden rounded-full bg-surface-elevated', className)}>
    <div
      className="h-full rounded-full bg-gradient-to-r from-accent-cyan via-accent-blue to-accent-violet transition-all duration-300"
      style={{ width: `${Math.max(0, Math.min(100, value))}%` }}
    />
  </div>
)

export const SkeletonBlock: React.FC<{ className?: string }> = ({ className }) => (
  <div className={cn('animate-pulse rounded-lg bg-surface-elevated', className)} />
)

export const EmptyState: React.FC<{
  icon: React.ReactNode
  title: string
  description: string
  action?: React.ReactNode
}> = ({ icon, title, description, action }) => (
  <div className="flex flex-col items-center justify-center rounded-xl border border-dashed p-10 text-center">
    <div className="mb-3 flex h-12 w-12 items-center justify-center rounded-xl bg-surface-elevated text-accent-cyan">
      {icon}
    </div>
    <h3 className="text-sm font-semibold text-ink-primary">{title}</h3>
    <p className="mt-1 max-w-md text-xs text-ink-secondary">{description}</p>
    {action && <div className="mt-4">{action}</div>}
  </div>
)

export const ErrorAlert: React.FC<{ title?: string; message: string; hint?: string }> = ({
  title = 'Operation Error',
  message,
  hint,
}) => (
  <div
    role="alert"
    className="flex items-start gap-3 rounded-xl border border-red-500/40 bg-red-500/10 p-4 text-sm text-red-300"
  >
    <AlertTriangle className="mt-0.5 h-5 w-5 shrink-0 text-red-400" />
    <div>
      <div className="font-semibold text-red-200">{title}</div>
      <div className="mt-0.5 text-xs text-red-300/90">{message}</div>
      {hint && <div className="mt-1 text-xs text-red-200/80">Hint: {hint}</div>}
    </div>
  </div>
)

export const ToastContainer: React.FC = () => {
  const { toasts, dismissToast } = useEngine()
  if (toasts.length === 0) return null

  return (
    <div className="fixed bottom-4 right-4 z-50 flex flex-col gap-2 max-w-sm">
      {toasts.map((t) => (
        <div
          key={t.id}
          className="flex items-start gap-3 rounded-xl border bg-surface-card p-3.5 shadow-xl"
        >
          {t.type === 'success' && <CheckCircle2 className="h-5 w-5 shrink-0 text-emerald-400" />}
          {t.type === 'error' && <XCircle className="h-5 w-5 shrink-0 text-red-400" />}
          {t.type === 'warning' && <AlertTriangle className="h-5 w-5 shrink-0 text-amber-400" />}
          {t.type === 'info' && <Info className="h-5 w-5 shrink-0 text-accent-cyan" />}
          <div className="flex-1 text-xs">
            <div className="font-semibold text-ink-primary">{t.title}</div>
            {t.description && <div className="mt-0.5 text-ink-secondary">{t.description}</div>}
          </div>
          <button
            type="button"
            aria-label="Dismiss notification"
            onClick={() => dismissToast(t.id)}
            className="text-ink-muted hover:text-ink-primary"
          >
            <X className="h-4 w-4" />
          </button>
        </div>
      ))}
    </div>
  )
}
