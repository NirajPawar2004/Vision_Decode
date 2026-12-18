const { app, BrowserWindow, dialog, session } = require('electron')
const { spawn, execFileSync } = require('child_process')
const crypto = require('crypto')
const fs = require('fs')
const http = require('http')
const net = require('net')
const path = require('path')

const APP_VERSION = '1.0.0'
let mainWindow = null
let splashWindow = null
let backendProcess = null
let staticServer = null
let activePort = 8765
let isQuitting = false

const DESKTOP_TOKEN = crypto.randomBytes(32).toString('hex')

// Enforce single instance and support decodevision:// protocol launches
const gotLock = app.requestSingleInstanceLock()
if (!gotLock) {
  app.quit()
} else {
  app.on('second-instance', () => {
    if (mainWindow) {
      if (mainWindow.isMinimized()) mainWindow.restore()
      mainWindow.focus()
    }
  })
}

if (process.defaultApp && process.argv.length >= 2) {
  app.setAsDefaultProtocolClient('decodevision', process.execPath, [path.resolve(process.argv[1])])
} else {
  app.setAsDefaultProtocolClient('decodevision')
}

function findAvailablePort(startPort = 8765, endPort = 8785) {
  return new Promise((resolve, reject) => {
    let port = startPort
    const tryNext = () => {
      if (port > endPort) {
        reject(new Error('No open local loopback port available between 8765 and 8785.'))
        return
      }
      const srv = net.createServer()
      srv.unref()
      srv.on('error', () => {
        port += 1
        tryNext()
      })
      srv.listen(port, '127.0.0.1', () => {
        const chosen = port
        srv.close(() => resolve(chosen))
      })
    }
    tryNext()
  })
}

function resolveFrontendDistDir() {
  const packaged = path.join(process.resourcesPath, 'frontend')
  if (fs.existsSync(path.join(packaged, 'index.html'))) return packaged
  return path.resolve(__dirname, '..', '..', 'frontend', 'dist')
}

function resolveBackendLaunch() {
  const packagedExe = path.join(process.resourcesPath, 'backend', 'DecodeVisionEngine.exe')
  if (fs.existsSync(packagedExe)) {
    return { command: packagedExe, args: [], cwd: path.dirname(packagedExe) }
  }
  const repoRoot = path.resolve(__dirname, '..', '..')
  const venvPy = path.join(repoRoot, 'backend', '.venv', 'Scripts', 'python.exe')
  const script = path.join(repoRoot, 'backend', 'run_server.py')
  const pyCmd = fs.existsSync(venvPy) ? venvPy : 'python'
  return { command: pyCmd, args: [script], cwd: path.join(repoRoot, 'backend') }
}

function startLocalStaticFrontendServer(distDir) {
  const mimeMap = {
    '.html': 'text/html; charset=utf-8',
    '.js': 'application/javascript; charset=utf-8',
    '.css': 'text/css; charset=utf-8',
    '.svg': 'image/svg+xml',
    '.png': 'image/png',
    '.ico': 'image/x-icon',
    '.woff': 'font/woff',
    '.woff2': 'font/woff2',
    '.json': 'application/json',
  }

  return new Promise((resolve, reject) => {
    const server = http.createServer((req, res) => {
      const reqPath = (req.url || '/').split('?')[0]
      let rel = reqPath === '/' ? 'index.html' : reqPath.replace(/^\/+/, '')
      let filePath = path.join(distDir, rel)
      if (!filePath.startsWith(distDir) || !fs.existsSync(filePath) || fs.statSync(filePath).isDirectory()) {
        filePath = path.join(distDir, 'index.html')
      }
      const ext = path.extname(filePath).toLowerCase()
      res.writeHead(200, {
        'Content-Type': mimeMap[ext] || 'application/octet-stream',
        'X-Content-Type-Options': 'nosniff',
      })
      fs.createReadStream(filePath).pipe(res)
    })
    server.on('error', reject)
    server.listen(0, '127.0.0.1', () => {
      staticServer = server
      const addr = server.address()
      resolve(`http://127.0.0.1:${addr.port}`)
    })
  })
}

function waitForBackendHealth(port, timeoutMs = 45000) {
  const start = Date.now()
  return new Promise((resolve, reject) => {
    const check = () => {
      if (Date.now() - start > timeoutMs) {
        reject(new Error('Decode Vision Local AI Engine did not respond within timeout.'))
        return
      }
      const req = http.get(`http://127.0.0.1:${port}/api/v1/health`, (res) => {
        if (res.statusCode === 200) {
          res.resume()
          resolve()
        } else {
          res.resume()
          setTimeout(check, 400)
        }
      })
      req.on('error', () => setTimeout(check, 400))
      req.setTimeout(2000, () => {
        req.destroy()
        setTimeout(check, 400)
      })
    }
    check()
  })
}

function startBackendProcess(port, frontendOrigin) {
  const launch = resolveBackendLaunch()
  const env = {
    ...process.env,
    DECODE_VISION_HOST: '127.0.0.1',
    DECODE_VISION_PORT: String(port),
    DECODE_VISION_DESKTOP_TOKEN: DESKTOP_TOKEN,
    DECODE_VISION_ALLOWED_ORIGINS: frontendOrigin,
    DECODE_VISION_ENV: app.isPackaged ? 'desktop' : 'development',
  }

  backendProcess = spawn(launch.command, [...launch.args, '--host', '127.0.0.1', '--port', String(port)], {
    cwd: launch.cwd,
    env,
    windowsHide: true,
    stdio: 'ignore',
  })

  backendProcess.on('exit', (code) => {
    if (!isQuitting && mainWindow) {
      dialog.showErrorBox(
        'Decode Vision Engine Stopped',
        `The local AI engine exited unexpectedly (code ${code}). Please restart Decode Vision.`
      )
    }
  })
}

function stopBackendProcess() {
  isQuitting = true
  if (staticServer) {
    try {
      staticServer.close()
    } catch {
      // ignore
    }
    staticServer = null
  }
  if (backendProcess && backendProcess.pid) {
    try {
      if (process.platform === 'win32') {
        execFileSync('taskkill', ['/PID', String(backendProcess.pid), '/T', '/F'], {
          stdio: 'ignore',
          windowsHide: true,
        })
      } else {
        backendProcess.kill('SIGTERM')
      }
    } catch {
      // process already terminated
    }
    backendProcess = null
  }
}

async function createDesktopApp() {
  const iconPath = path.resolve(__dirname, '..', 'resources', 'icon.png')

  splashWindow = new BrowserWindow({
    width: 460,
    height: 360,
    frame: false,
    resizable: false,
    transparent: false,
    backgroundColor: '#060911',
    icon: fs.existsSync(iconPath) ? iconPath : undefined,
    webPreferences: {
      nodeIntegration: false,
      contextIsolation: true,
      sandbox: true,
    },
  })
  await splashWindow.loadFile(path.resolve(__dirname, '..', 'resources', 'loading.html'))

  try {
    activePort = await findAvailablePort(8765, 8785)
    process.env.DECODE_VISION_PORT = String(activePort)
    process.env.DECODE_VISION_DESKTOP_TOKEN = DESKTOP_TOKEN
    process.env.DECODE_VISION_VERSION = APP_VERSION

    const distDir = resolveFrontendDistDir()
    if (!fs.existsSync(path.join(distDir, 'index.html'))) {
      throw new Error(`Bundled frontend not found at ${distDir}`)
    }
    const frontendUrl = await startLocalStaticFrontendServer(distDir)

    startBackendProcess(activePort, frontendUrl)
    await waitForBackendHealth(activePort, 60000)

    // Apply restrictive CSP for local desktop renderer
    session.defaultSession.webRequest.onHeadersReceived((details, callback) => {
      callback({
        responseHeaders: {
          ...details.responseHeaders,
          'Content-Security-Policy': [
            `default-src 'self' ${frontendUrl}; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data: blob: http://127.0.0.1:${activePort}; font-src 'self' data:; connect-src 'self' ${frontendUrl} http://127.0.0.1:${activePort} ws://127.0.0.1:${activePort};`,
          ],
        },
      })
    })

    mainWindow = new BrowserWindow({
      width: 1400,
      height: 900,
      minWidth: 1024,
      minHeight: 700,
      show: false,
      title: 'Decode Vision — Decode Labs',
      backgroundColor: '#060911',
      icon: fs.existsSync(iconPath) ? iconPath : undefined,
      webPreferences: {
        preload: path.resolve(__dirname, '..', 'preload', 'preload.js'),
        nodeIntegration: false,
        contextIsolation: true,
        sandbox: true,
      },
    })

    mainWindow.setMenuBarVisibility(false)
    await mainWindow.loadURL(frontendUrl)
    mainWindow.show()
    if (splashWindow && !splashWindow.isDestroyed()) {
      splashWindow.close()
      splashWindow = null
    }
  } catch (err) {
    if (splashWindow && !splashWindow.isDestroyed()) {
      splashWindow.close()
    }
    dialog.showErrorBox(
      'Decode Vision Startup Failed',
      `Could not start Decode Vision offline workspace:\n\n${err.message}`
    )
    stopBackendProcess()
    app.quit()
  }
}

app.whenReady().then(createDesktopApp)

app.on('before-quit', () => {
  stopBackendProcess()
})

app.on('window-all-closed', () => {
  stopBackendProcess()
  app.quit()
})
