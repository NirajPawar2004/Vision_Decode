export {}

declare global {
  interface Window {
    decodeDesktop?: {
      isDesktop: boolean
      getApiBaseUrl: () => string
      getSessionToken: () => string
      getAppVersion: () => string
    }
  }
}
