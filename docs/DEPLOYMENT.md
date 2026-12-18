# Decode Vision — Deployment Guide (GitHub & Netlify)

## 1. GitHub Repository Setup
All private handwriting datasets, SQLite databases, `.env` secrets, virtual environments, and large binary model weights are excluded via `.gitignore`.

```powershell
git status
git branch -M main
git remote add origin https://github.com/<username>/decode-vision.git
git push -u origin main
```

## 2. Netlify Frontend Deployment
`netlify.toml` at the repository root configures Netlify automatically:
- `base = "frontend"`
- `command = "npm run build"`
- `publish = "dist"`
- SPA fallback redirect (`/* -> /index.html`, status `200`)
- Strict security headers (`X-Frame-Options`, `X-Content-Type-Options`, `CSP` permitting `127.0.0.1` loopback connections)

Set non-secret public build environment variables in Netlify:
- `VITE_LOCAL_API_URL=http://127.0.0.1:8765/api/v1`
- `VITE_GITHUB_REPO_URL=https://github.com/<username>/decode-vision`
- `VITE_GITHUB_RELEASES_URL=https://github.com/<username>/decode-vision/releases/latest`

## 3. GitHub Releases (Windows Installer)
1. Build backend, desktop shell, and Inno Setup installer:
   ```powershell
   powershell -ExecutionPolicy Bypass -File scripts/release.ps1 -Edition CUDA
   ```
2. Publish release `v1.0.0` attaching the installer `.exe`, any `.bin` slices, and `SHA256SUMS-*.txt`.
