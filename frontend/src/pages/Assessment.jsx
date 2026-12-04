import { useCallback, useRef, useState } from 'react'
import { useNavigate } from 'react-router-dom'
import {
  UploadCloud, FileAudio, X, Loader2, AlertCircle,
  Mic, Square, Pause, Play, RotateCcw, Trash2,
} from 'lucide-react'
import StatusBadge from '../components/StatusBadge.jsx'
import DisclaimerBanner from '../components/DisclaimerBanner.jsx'
import { submitAudioForPrediction } from '../services/api.js'
import { useAudioRecorder, formatElapsed } from '../hooks/useAudioRecorder.js'

const ACCEPTED_TYPES = [
  'audio/wav', 'audio/x-wav', 'audio/mpeg', 'audio/mp3', 'audio/flac', 'audio/x-flac',
  'audio/mp4', 'audio/x-m4a', 'audio/m4a', 'audio/webm', 'audio/ogg',
]
const ACCEPTED_EXT = ['.wav', '.mp3', '.flac', '.m4a', '.webm', '.ogg']
const MAX_SIZE_MB = 25

function formatBytes(bytes) {
  if (!bytes) return '0 B'
  const units = ['B', 'KB', 'MB', 'GB']
  const i = Math.floor(Math.log(bytes) / Math.log(1024))
  return `${(bytes / Math.pow(1024, i)).toFixed(1)} ${units[i]}`
}

function validateFile(file) {
  const ext = '.' + file.name.split('.').pop().toLowerCase()
  const typeOk = ACCEPTED_TYPES.includes(file.type) || ACCEPTED_EXT.includes(ext)
  if (!typeOk) return 'Unsupported file format. Please upload WAV, MP3, FLAC, M4A, or WebM.'
  if (file.size > MAX_SIZE_MB * 1024 * 1024) return `File exceeds the ${MAX_SIZE_MB}MB size limit.`
  return null
}

/* ---------------------------------------------------------------------- *
 * Card 1: Record Your Voice — microphone input via the MediaRecorder API *
 * ---------------------------------------------------------------------- */
function RecordCard({ active, onAudioReady, onCleared, disabled }) {
  const {
    recordingState, elapsedMs, audioBlob, audioUrl, error,
    startRecording, pauseRecording, resumeRecording, stopRecording, discardRecording,
  } = useAudioRecorder()

  // Surface the finished recording to the parent as soon as it's ready.
  const lastBlobRef = useRef(null)
  if (audioBlob && audioBlob !== lastBlobRef.current) {
    lastBlobRef.current = audioBlob
    onAudioReady(audioBlob, audioUrl)
  }

  const handleDiscard = () => {
    lastBlobRef.current = null
    discardRecording()
    onCleared()
  }

  const isRecording = recordingState === 'recording'
  const isPaused = recordingState === 'paused'
  const isDone = recordingState === 'stopped'

  return (
    <div className={`card ${active ? 'ring-2 ring-teal-500/60' : ''}`}>
      <div className="flex items-center gap-3">
        <span className="w-11 h-11 rounded-xl bg-navy-900 text-teal-400 flex items-center justify-center shrink-0">
          <Mic size={22} />
        </span>
        <div>
          <h3 className="font-semibold text-navy-900">Record Your Voice</h3>
          <p className="text-xs text-gray-400">Speak directly into your device's microphone.</p>
        </div>
      </div>

      <p className="text-sm text-gray-500 mt-4">
        Click Start Recording and speak naturally for a few seconds. You can pause, resume,
        and listen back before submitting.
      </p>

      {!isDone && (
        <div className="mt-5 flex items-center gap-3">
          {!isRecording && !isPaused && (
            <button
              onClick={() => { handleDiscard(); startRecording() }}
              disabled={disabled}
              className="btn-teal"
            >
              <Mic size={16} /> Start Recording
            </button>
          )}

          {(isRecording || isPaused) && (
            <>
              <span className="font-mono text-lg text-navy-900 tabular-nums">
                {formatElapsed(elapsedMs)}
              </span>
              {isRecording ? (
                <button onClick={pauseRecording} className="btn-secondary !px-4 !py-2 text-sm">
                  <Pause size={15} /> Pause
                </button>
              ) : (
                <button onClick={resumeRecording} className="btn-secondary !px-4 !py-2 text-sm">
                  <Play size={15} /> Resume
                </button>
              )}
              <button onClick={stopRecording} className="btn-primary !px-4 !py-2 text-sm">
                <Square size={14} /> Stop
              </button>
            </>
          )}
        </div>
      )}

      {recordingState === 'requesting-permission' && (
        <p className="text-sm text-gray-400 mt-3 flex items-center gap-2">
          <Loader2 className="animate-spin" size={14} /> Requesting microphone permission…
        </p>
      )}

      {isDone && (
        <div className="mt-5">
          <audio src={audioUrl} controls className="w-full" />
          <div className="mt-4 flex gap-3">
            <button onClick={() => { handleDiscard(); startRecording() }} className="btn-secondary !px-4 !py-2 text-sm">
              <RotateCcw size={15} /> Record Again
            </button>
            <button onClick={handleDiscard} className="btn-secondary !px-4 !py-2 text-sm !text-red-600 hover:!bg-red-50">
              <Trash2 size={15} /> Delete
            </button>
          </div>
        </div>
      )}

      {error && (
        <div className="mt-4 flex items-start gap-2 text-sm text-red-700 bg-red-50 border border-red-100 rounded-xl p-3">
          <AlertCircle size={15} className="shrink-0 mt-0.5" /> {error}
        </div>
      )}
    </div>
  )
}

/* ---------------------------------------------------------------------- *
 * Card 2: Upload Audio — existing file-upload functionality, preserved   *
 * ---------------------------------------------------------------------- */
function UploadCard({ active, onAudioReady, onCleared, disabled }) {
  const inputRef = useRef(null)
  const [file, setFile] = useState(null)
  const [audioUrl, setAudioUrl] = useState(null)
  const [duration, setDuration] = useState(null)
  const [dragActive, setDragActive] = useState(false)
  const [error, setError] = useState(null)

  const handleFile = useCallback((selected) => {
    setError(null)
    const validationError = validateFile(selected)
    if (validationError) {
      setError(validationError)
      return
    }
    const url = URL.createObjectURL(selected)
    setFile(selected)
    setAudioUrl(url)
    onAudioReady(selected, url)
  }, [onAudioReady])

  const onInputChange = (e) => {
    if (e.target.files?.[0]) handleFile(e.target.files[0])
  }

  const onDrop = (e) => {
    e.preventDefault()
    setDragActive(false)
    if (e.dataTransfer.files?.[0]) handleFile(e.dataTransfer.files[0])
  }

  const removeFile = () => {
    setFile(null)
    setAudioUrl(null)
    setDuration(null)
    setError(null)
    if (inputRef.current) inputRef.current.value = ''
    onCleared()
  }

  return (
    <div className={`card ${active ? 'ring-2 ring-teal-500/60' : ''}`}>
      <div className="flex items-center gap-3">
        <span className="w-11 h-11 rounded-xl bg-navy-900 text-teal-400 flex items-center justify-center shrink-0">
          <UploadCloud size={22} />
        </span>
        <div>
          <h3 className="font-semibold text-navy-900">Upload Audio</h3>
          <p className="text-xs text-gray-400">Choose an existing recording from your device.</p>
        </div>
      </div>

      <p className="text-sm text-gray-500 mt-4">
        Prefer not to record live? Upload a WAV, MP3, FLAC, M4A, or WebM file instead.
      </p>

      {!file && (
        <div
          onDragOver={(e) => { e.preventDefault(); setDragActive(true) }}
          onDragLeave={() => setDragActive(false)}
          onDrop={onDrop}
          onClick={() => !disabled && inputRef.current?.click()}
          className={`mt-5 border-2 border-dashed rounded-xl text-center py-10 transition-colors cursor-pointer
            ${disabled ? 'opacity-50 cursor-not-allowed' : ''}
            ${dragActive ? 'border-teal-500 bg-teal-50' : 'border-gray-200 hover:border-softblue-500'}`}
        >
          <UploadCloud className="mx-auto text-navy-700" size={30} />
          <p className="mt-3 text-sm font-medium text-navy-900">Drag & drop, or click to browse</p>
          <p className="text-xs text-gray-400 mt-1">Max {MAX_SIZE_MB}MB</p>
          <input
            ref={inputRef}
            type="file"
            accept=".wav,.mp3,.flac,.m4a,.webm,.ogg,audio/*"
            className="hidden"
            disabled={disabled}
            onChange={onInputChange}
          />
        </div>
      )}

      {file && (
        <div className="mt-5">
          <div className="flex items-start gap-3">
            <FileAudio className="text-navy-700 shrink-0 mt-0.5" size={20} />
            <div className="min-w-0 flex-1">
              <p className="text-sm font-medium text-navy-900 truncate">{file.name}</p>
              <p className="text-xs text-gray-400">
                {formatBytes(file.size)}{duration !== null && ` • ${duration.toFixed(1)}s`}
              </p>
            </div>
          </div>
          <audio
            src={audioUrl}
            controls
            className="w-full mt-3"
            onLoadedMetadata={(e) => setDuration(e.target.duration)}
          />
          <div className="mt-4 flex gap-3">
            <button onClick={() => inputRef.current?.click()} className="btn-secondary !px-4 !py-2 text-sm">
              Replace File
            </button>
            <button onClick={removeFile} className="btn-secondary !px-4 !py-2 text-sm !text-red-600 hover:!bg-red-50">
              <X size={15} /> Remove
            </button>
            <input
              ref={inputRef}
              type="file"
              accept=".wav,.mp3,.flac,.m4a,.webm,.ogg,audio/*"
              className="hidden"
              onChange={onInputChange}
            />
          </div>
        </div>
      )}

      {error && (
        <div className="mt-4 flex items-start gap-2 text-sm text-red-700 bg-red-50 border border-red-100 rounded-xl p-3">
          <AlertCircle size={15} className="shrink-0 mt-0.5" /> {error}
        </div>
      )}
    </div>
  )
}

/* ---------------------------------------------------------------------- *
 * Page: both input methods feed into the same /predict submission flow  *
 * ---------------------------------------------------------------------- */
export default function Assessment() {
  const navigate = useNavigate()

  // source: { type: 'recording' | 'upload', data: Blob|File, url: string }
  const [source, setSource] = useState(null)
  const [status, setStatus] = useState('waiting') // waiting|uploading|received|processing|completed|error
  const [progress, setProgress] = useState(0)
  const [error, setError] = useState(null)

  const onRecordingReady = (blob, url) => {
    setSource({ type: 'recording', data: blob, url })
    setStatus('received')
    setError(null)
  }
  const onUploadReady = (file, url) => {
    setSource({ type: 'upload', data: file, url })
    setStatus('received')
    setError(null)
  }
  const clearSource = () => {
    setSource(null)
    setStatus('waiting')
    setProgress(0)
    setError(null)
  }

  const startAnalysis = async () => {
    if (!source) return
    setError(null)
    setStatus('uploading')
    setProgress(0)

    try {
      const isRecording = source.type === 'recording'
      const filename = isRecording
        ? `recording-${Date.now()}.${(source.data.type.split('/')[1] || 'webm').split(';')[0]}`
        : undefined

      const result = await submitAudioForPrediction(
        source.data,
        (pct) => {
          setProgress(pct)
          if (pct >= 100) setStatus('processing')
        },
        filename,
      )
      setStatus('completed')
      navigate(`/results/${result.id}`)
    } catch (err) {
      console.error(err)
      setStatus('error')
      setError(
        err?.response?.data?.detail ||
        'Something went wrong while submitting the audio. Please try again.'
      )
    }
  }

  const busy = status === 'uploading' || status === 'processing'

  return (
    <div className="section max-w-4xl">
      <h1 className="text-3xl font-bold text-navy-900">Get Started</h1>
      <p className="text-gray-500 mt-2">
        Provide a speech recording using either method below, then run it through the
        DementiaNet research pipeline.
      </p>

      <div className="mt-6">
        <StatusBadge status={status} />
      </div>

      <div className="grid md:grid-cols-2 gap-6 mt-6">
        <RecordCard
          active={source?.type === 'recording'}
          disabled={busy || source?.type === 'upload'}
          onAudioReady={onRecordingReady}
          onCleared={clearSource}
        />
        <UploadCard
          active={source?.type === 'upload'}
          disabled={busy || source?.type === 'recording'}
          onAudioReady={onUploadReady}
          onCleared={clearSource}
        />
      </div>

      {source?.type === 'recording' && (
        <p className="text-xs text-gray-400 mt-3">
          Upload is disabled while a recording is active — delete the recording to switch methods.
        </p>
      )}
      {source?.type === 'upload' && (
        <p className="text-xs text-gray-400 mt-3">
          Recording is disabled while a file is selected — remove the file to switch methods.
        </p>
      )}

      {status === 'uploading' && (
        <div className="mt-5">
          <div className="h-2 rounded-full bg-gray-100 overflow-hidden">
            <div className="h-full bg-teal-500 transition-all duration-150" style={{ width: `${progress}%` }} />
          </div>
          <p className="text-xs text-gray-400 mt-1">{progress}% uploaded</p>
        </div>
      )}
      {status === 'processing' && (
        <div className="mt-5 flex items-center gap-2 text-sm text-amber-700">
          <Loader2 className="animate-spin" size={16} />
          Processing audio and running experimental analysis…
        </div>
      )}

      <div className="mt-6">
        <button
          onClick={startAnalysis}
          disabled={!source || busy}
          className="btn-teal"
        >
          {busy ? <><Loader2 className="animate-spin" size={16} /> Analyzing…</> : 'Start Analysis'}
        </button>
        {!source && <p className="text-xs text-gray-400 mt-2">Record or upload audio to continue.</p>}
      </div>

      {error && (
        <div className="mt-4 flex items-start gap-2 text-sm text-red-700 bg-red-50 border border-red-100 rounded-xl p-4">
          <AlertCircle size={16} className="shrink-0 mt-0.5" />
          {error}
        </div>
      )}

      <div className="mt-8">
        <DisclaimerBanner compact />
      </div>
    </div>
  )
}
