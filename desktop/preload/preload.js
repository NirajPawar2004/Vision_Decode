const { contextBridge } = require('electron')

const apiPort = process.env.DECODE_VISION_PORT || '8765'
const sessionToken = process.env.DECODE_VISION_DESKTOP_TOKEN || ''
const appVersion = process.env.DECODE_VISION_VERSION || '1.0.0'

contextBridge.exposeInMainWorld('decodeDesktop', {
  isDesktop: true,
  getApiBaseUrl: () => `http://127.0.0.1:${apiPort}/api/v1`,
  getSessionToken: () => sessionToken,
  getAppVersion: () => appVersion,
})
