import { useCallback, useRef, useState } from 'react'

/**
 * Wraps the browser MediaRecorder API for a simple record / pause /
 * resume / stop flow, producing a Blob + object URL the caller can
 * preview and submit, exactly like an uploaded File.
 *
 * Returned `recordingState`:
 *   'idle' | 'requesting-permission' | 'recording' | 'paused' | 'stopped' | 'error'
 */
export function useAudioRecorder() {
  const [recordingState, setRecordingState] = useState('idle')
  const [elapsedMs, setElapsedMs] = useState(0)
  const [audioBlob, setAudioBlob] = useState(null)
  const [audioUrl, setAudioUrl] = useState(null)
  const [error, setError] = useState(null)

  const mediaRecorderRef = useRef(null)
  const streamRef = useRef(null)
  const chunksRef = useRef([])
  const timerRef = useRef(null)
  const startTimeRef = useRef(0)
  const pausedAccumRef = useRef(0)

  const pickMimeType = () => {
    const candidates = [
      'audio/webm;codecs=opus',
      'audio/webm',
      'audio/mp4',
      'audio/ogg;codecs=opus',
    ]
    if (typeof MediaRecorder === 'undefined') return null
    return candidates.find((t) => MediaRecorder.isTypeSupported?.(t)) || ''
  }

  const stopTimer = () => {
    if (timerRef.current) {
      clearInterval(timerRef.current)
      timerRef.current = null
    }
  }

  const releaseStream = () => {
    streamRef.current?.getTracks().forEach((t) => t.stop())
    streamRef.current = null
  }

  const startRecording = useCallback(async () => {
    setError(null)
    setAudioBlob(null)
    setAudioUrl(null)
    setElapsedMs(0)
    pausedAccumRef.current = 0

    if (typeof navigator === 'undefined' || !navigator.mediaDevices?.getUserMedia) {
      setError('Audio recording is not supported in this browser.')
      setRecordingState('error')
      return
    }
    if (typeof MediaRecorder === 'undefined') {
      setError('MediaRecorder is not supported in this browser. Please upload a file instead.')
      setRecordingState('error')
      return
    }

    setRecordingState('requesting-permission')

    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true })
      streamRef.current = stream

      const mimeType = pickMimeType()
      const recorder = mimeType
        ? new MediaRecorder(stream, { mimeType })
        : new MediaRecorder(stream)

      chunksRef.current = []

      recorder.ondataavailable = (e) => {
        if (e.data && e.data.size > 0) chunksRef.current.push(e.data)
      }

      recorder.onerror = () => {
        setError('A recording error occurred. Please try again.')
        setRecordingState('error')
        stopTimer()
        releaseStream()
      }

      recorder.onstop = () => {
        stopTimer()
        const blob = new Blob(chunksRef.current, { type: recorder.mimeType || 'audio/webm' })
        if (blob.size === 0) {
          setError('The recording was empty. Please try again and speak for a few seconds.')
          setRecordingState('error')
          releaseStream()
          return
        }
        setAudioBlob(blob)
        setAudioUrl(URL.createObjectURL(blob))
        setRecordingState('stopped')
        releaseStream()
      }

      mediaRecorderRef.current = recorder
      recorder.start()
      startTimeRef.current = Date.now()
      setRecordingState('recording')

      timerRef.current = setInterval(() => {
        setElapsedMs(pausedAccumRef.current + (Date.now() - startTimeRef.current))
      }, 200)
    } catch (err) {
      releaseStream()
      if (err?.name === 'NotAllowedError' || err?.name === 'PermissionDeniedError') {
        setError('Microphone permission was denied. Please allow microphone access and try again.')
      } else if (err?.name === 'NotFoundError') {
        setError('No microphone was found on this device.')
      } else {
        setError('Unable to access the microphone. Please try again.')
      }
      setRecordingState('error')
    }
  }, [])

  const pauseRecording = useCallback(() => {
    const recorder = mediaRecorderRef.current
    if (recorder && recorder.state === 'recording' && typeof recorder.pause === 'function') {
      recorder.pause()
      pausedAccumRef.current = elapsedMs
      stopTimer()
      setRecordingState('paused')
    }
  }, [elapsedMs])

  const resumeRecording = useCallback(() => {
    const recorder = mediaRecorderRef.current
    if (recorder && recorder.state === 'paused' && typeof recorder.resume === 'function') {
      recorder.resume()
      startTimeRef.current = Date.now()
      timerRef.current = setInterval(() => {
        setElapsedMs(pausedAccumRef.current + (Date.now() - startTimeRef.current))
      }, 200)
      setRecordingState('recording')
    }
  }, [])

  const stopRecording = useCallback(() => {
    const recorder = mediaRecorderRef.current
    if (recorder && (recorder.state === 'recording' || recorder.state === 'paused')) {
      recorder.stop()
    }
  }, [])

  const discardRecording = useCallback(() => {
    stopTimer()
    releaseStream()
    if (audioUrl) URL.revokeObjectURL(audioUrl)
    setAudioBlob(null)
    setAudioUrl(null)
    setElapsedMs(0)
    setError(null)
    setRecordingState('idle')
  }, [audioUrl])

  return {
    recordingState,
    elapsedMs,
    audioBlob,
    audioUrl,
    error,
    startRecording,
    pauseRecording,
    resumeRecording,
    stopRecording,
    discardRecording,
  }
}

export function formatElapsed(ms) {
  const totalSeconds = Math.floor(ms / 1000)
  const minutes = Math.floor(totalSeconds / 60)
  const seconds = totalSeconds % 60
  return `${String(minutes).padStart(2, '0')}:${String(seconds).padStart(2, '0')}`
}
