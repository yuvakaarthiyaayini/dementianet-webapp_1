import axios from 'axios'

const API_BASE_URL = import.meta.env.VITE_API_BASE_URL || 'http://localhost:8000'

export const api = axios.create({
  baseURL: API_BASE_URL,
  timeout: 60000,
})

export async function getHealth() {
  const { data } = await api.get('/health')
  return data
}

export async function getModelInfo() {
  const { data } = await api.get('/model-info')
  return data
}

export async function submitAudioForPrediction(file, onUploadProgress, filename) {
  const formData = new FormData()
  // Uploaded Files already carry a name; recorded Blobs don't, so the
  // caller (the microphone recording card) supplies one explicitly.
  if (filename) {
    formData.append('audio_file', file, filename)
  } else {
    formData.append('audio_file', file)
  }

  const { data } = await api.post('/predict', formData, {
    headers: { 'Content-Type': 'multipart/form-data' },
    onUploadProgress: (evt) => {
      if (onUploadProgress && evt.total) {
        onUploadProgress(Math.round((evt.loaded * 100) / evt.total))
      }
    },
  })
  return data
}

export async function getAssessment(assessmentId) {
  const { data } = await api.get(`/assessment/${assessmentId}`)
  return data
}

export function getReportDownloadUrl(assessmentId) {
  return `${API_BASE_URL}/report/${assessmentId}/download`
}

export async function getReportMeta(assessmentId) {
  const { data } = await api.get(`/report/${assessmentId}`)
  return data
}
