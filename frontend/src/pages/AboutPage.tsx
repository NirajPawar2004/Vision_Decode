import React from 'react'
import { ExternalLink, Layers, Shield, Sparkles } from 'lucide-react'
import { Badge, Card } from '@/components/ui/Primitives'

const DEVELOPERS = [
  { name: 'Niraj Pawar', initials: 'NP' },
  { name: 'Sathirani Middya', initials: 'SM' },
  { name: 'Aachal Singh', initials: 'AS' },
]

export const AboutPage: React.FC = () => {
  const repoUrl = import.meta.env.VITE_GITHUB_REPO_URL || 'https://github.com/NirajPawar2004/Vision_Decode'

  return (
    <div className="space-y-6">
      <Card className="space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <div className="text-xs font-bold uppercase tracking-[0.2em] text-accent-cyan">
              DECODE LABS
            </div>
            <h1 className="mt-1 text-2xl font-bold text-ink-primary">Decode Vision</h1>
            <p className="text-xs font-medium text-accent-violet">
              AI &amp; Computer Vision · Version 1.0.0
            </p>
          </div>
          <a
            href={repoUrl}
            target="_blank"
            rel="noreferrer"
            className="inline-flex items-center gap-2 rounded-lg border bg-surface-elevated px-3 py-2 text-xs font-semibold text-ink-primary hover:border-accent-cyan/60"
          >
            GitHub Repository <ExternalLink className="h-3.5 w-3.5" />
          </a>
        </div>

        <div className="rounded-xl border bg-surface-elevated p-4">
          <div className="text-xs uppercase tracking-wider text-ink-muted">University Major Project</div>
          <div className="mt-1 text-base font-semibold text-ink-primary">
            &ldquo;Handwriting Recognition: A Computer Vision Approach for Efficient Text Classification&rdquo;
          </div>
        </div>
      </Card>

      {/* Developers */}
      <Card className="space-y-4">
        <h2 className="text-base font-bold text-ink-primary">Developers</h2>
        <div className="grid gap-4 sm:grid-cols-3">
          {DEVELOPERS.map((dev) => (
            <div
              key={dev.name}
              className="flex items-center gap-3.5 rounded-xl border bg-surface-elevated p-4"
            >
              <div className="flex h-12 w-12 shrink-0 items-center justify-center rounded-full bg-gradient-to-br from-cyan-500/25 to-violet-500/25 border border-cyan-500/30 font-mono text-sm font-bold text-accent-cyan">
                {dev.initials}
              </div>
              <div className="font-semibold text-ink-primary">{dev.name}</div>
            </div>
          ))}
        </div>
      </Card>

      {/* Motivation & Details */}
      <div className="grid gap-5 lg:grid-cols-2">
        <Card className="space-y-3 text-sm text-ink-secondary">
          <h2 className="text-base font-bold text-ink-primary flex items-center gap-2">
            <Sparkles className="h-4 w-4 text-accent-cyan" /> Why We Built Decode Vision
          </h2>
          <p>
            Decode Vision was developed to explore the practical applications of artificial intelligence,
            computer vision and deep learning in handwriting analysis.
          </p>
          <p>
            The project aims to recognize handwritten characters and text, identify distinctive writing
            patterns among registered writers and provide accessible computer vision tools for educational
            experimentation.
          </p>
          <p>
            It combines traditional image processing with modern deep learning techniques while prioritizing
            local computation, privacy and offline accessibility.
          </p>
        </Card>

        <Card className="space-y-3 text-xs text-ink-secondary">
          <h2 className="text-base font-bold text-ink-primary flex items-center gap-2">
            <Layers className="h-4 w-4 text-accent-violet" /> Architecture &amp; Technology Stack
          </h2>
          <ul className="space-y-1.5 list-disc pl-4">
            <li><strong className="text-ink-primary">Frontend:</strong> React, TypeScript, Vite, Tailwind CSS, Recharts, TanStack Query, HTML5 Pointer Canvas</li>
            <li><strong className="text-ink-primary">Backend:</strong> Python 3.12, FastAPI, Uvicorn, Pydantic, SQLAlchemy, SQLite WAL</li>
            <li><strong className="text-ink-primary">AI &amp; CV:</strong> PyTorch (CUDA 12.8 SM120 / CPU), Torchvision ResNet-18, MNIST DigitNet, EMNIST52 CharacterNet, TrOCR, RapidOCR, OpenCV, Scikit-learn</li>
            <li><strong className="text-ink-primary">Desktop:</strong> Electron Shell + PyInstaller One-Dir AI Engine + Inno Setup Windows Installer</li>
          </ul>
        </Card>
      </div>

      <div className="grid gap-5 lg:grid-cols-3 text-xs text-ink-secondary">
        <Card className="space-y-2">
          <Badge tone="cyan">Methodology</Badge>
          <h3 className="text-sm font-bold text-ink-primary">Two Primary AI Features + Toolkit Labs</h3>
          <p>
            15-stage CV preprocessing feeds page-level split ResNet-18 metric embeddings and HOG+LBP SVM baselines
            for Handwriting DNA with open-set rejection, alongside dedicated CNN &amp; Transformer HTR models.
          </p>
        </Card>

        <Card className="space-y-2">
          <Badge tone="amber">Limitations</Badge>
          <h3 className="text-sm font-bold text-ink-primary">Scientific Scope &amp; Constraints</h3>
          <p>
            English handwriting is supported initially. Isolated characters face intrinsic overlap (O/0, I/l, S/5, Z/2).
            Static scans do not measure physical pen pressure or stroke velocity.
          </p>
        </Card>

        <Card className="space-y-2">
          <Badge tone="emerald">Privacy &amp; Ethics</Badge>
          <h3 className="text-sm font-bold text-ink-primary flex items-center gap-1.5">
            <Shield className="h-3.5 w-3.5 text-emerald-400" /> Consented Educational Use Only
          </h3>
          <p>
            All handwriting data stays strictly on the user&apos;s machine (loopback 127.0.0.1). Handwriting DNA provides
            probabilistic similarity estimates and must never be treated as forensic certainty.
          </p>
        </Card>
      </div>
    </div>
  )
}
