import React from 'react'

export const BrandLogo: React.FC<{ compact?: boolean }> = ({ compact = false }) => {
  return (
    <div className="flex items-center gap-3 select-none">
      <svg
        width={compact ? 32 : 36}
        height={compact ? 32 : 36}
        viewBox="0 0 64 64"
        fill="none"
        aria-hidden="true"
        className="shrink-0"
      >
        <rect width="64" height="64" rx="14" fill="#060911" />
        <rect x="3" y="3" width="58" height="58" rx="11" stroke="#1E293B" strokeWidth="2" />
        <path d="M14 22V14H22" stroke="#22D3EE" strokeWidth="3.2" strokeLinecap="round" strokeLinejoin="round" />
        <path d="M42 14H50V22" stroke="#22D3EE" strokeWidth="3.2" strokeLinecap="round" strokeLinejoin="round" />
        <path d="M14 42V50H22" stroke="#3B82F6" strokeWidth="3.2" strokeLinecap="round" strokeLinejoin="round" />
        <path d="M42 50H50V42" stroke="#8B5CF6" strokeWidth="3.2" strokeLinecap="round" strokeLinejoin="round" />
        <path
          d="M18 37C22 25 26 24 29 33C32 42 36 22 41 28C43.5 31 45 34 47 31"
          stroke="#22D3EE"
          strokeWidth="3.2"
          strokeLinecap="round"
          strokeLinejoin="round"
        />
        <circle cx="29" cy="33" r="2.8" fill="#3B82F6" />
        <circle cx="41" cy="28" r="2.8" fill="#8B5CF6" />
      </svg>
      {!compact && (
        <div className="leading-tight">
          <div className="text-[11px] font-semibold uppercase tracking-[0.16em] text-accent-cyan">
            Decode Labs
          </div>
          <div className="text-base font-bold tracking-tight text-ink-primary">
            Decode Vision
          </div>
        </div>
      )}
    </div>
  )
}
