import React from 'react'
import { BrowserRouter, Navigate, Route, Routes } from 'react-router-dom'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { EngineProvider } from '@/store/EngineContext'
import { DashboardLayout } from '@/layouts/DashboardLayout'
import { OverviewPage } from '@/pages/OverviewPage'
import { RegisterWriterPage } from '@/pages/dna/RegisterWriterPage'
import { WriterProfilesPage } from '@/pages/dna/WriterProfilesPage'
import { TrainModelPage } from '@/pages/dna/TrainModelPage'
import { CheckDnaPage } from '@/pages/dna/CheckDnaPage'
import { DigitRecognitionPage } from '@/pages/recognition/DigitRecognitionPage'
import { CharacterRecognitionPage } from '@/pages/recognition/CharacterRecognitionPage'
import { TextRecognitionPage } from '@/pages/recognition/TextRecognitionPage'
import { ToolkitLabsPage } from '@/pages/ToolkitLabsPage'
import { AboutPage } from '@/pages/AboutPage'
import { SettingsPage } from '@/pages/SettingsPage'

const queryClient = new QueryClient()

export const AppRoutes: React.FC = () => (
  <Routes>
    <Route element={<DashboardLayout />}>
      <Route path="/" element={<OverviewPage />} />
      <Route path="/dna/register" element={<RegisterWriterPage />} />
      <Route path="/dna/profiles" element={<WriterProfilesPage />} />
      <Route path="/dna/train" element={<TrainModelPage />} />
      <Route path="/dna/check" element={<CheckDnaPage />} />
      <Route path="/recognition/digit" element={<DigitRecognitionPage />} />
      <Route path="/recognition/character" element={<CharacterRecognitionPage />} />
      <Route path="/recognition/text" element={<TextRecognitionPage />} />
      <Route path="/toolkit" element={<ToolkitLabsPage />} />
      <Route path="/about" element={<AboutPage />} />
      <Route path="/settings" element={<SettingsPage />} />
      <Route path="*" element={<Navigate to="/" replace />} />
    </Route>
  </Routes>
)

export const App: React.FC = () => {
  return (
    <QueryClientProvider client={queryClient}>
      <EngineProvider>
        <BrowserRouter>
          <AppRoutes />
        </BrowserRouter>
      </EngineProvider>
    </QueryClientProvider>
  )
}

export default App
