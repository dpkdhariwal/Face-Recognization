import { useCallback, useEffect, useRef, useState } from 'react'
import * as tf from '@tensorflow/tfjs'
import * as faceDetection from '@tensorflow-models/face-detection'
import * as faceLandmarksDetection from '@tensorflow-models/face-landmarks-detection'
import { Camera, Check, CircleHelp, Cpu, Info, ScanFace, ShieldCheck, Sparkles, UserRound } from 'lucide-react'

type Face = faceLandmarksDetection.Face
type Descriptor = number[]

// Eye-distance normalization makes the descriptor much less sensitive to how
// close the user is to the camera than bounding-box normalization does.
const MATCH_THRESHOLD = 0.16

function descriptor(face: Face): Descriptor {
  const points = face.keypoints
  // Stable MediaPipe Face Mesh landmarks: inner/outer eye corners.
  const leftEye = points[133] && points[33] ? {
    x: (points[133].x + points[33].x) / 2,
    y: (points[133].y + points[33].y) / 2,
  } : points[0]
  const rightEye = points[362] && points[263] ? {
    x: (points[362].x + points[263].x) / 2,
    y: (points[362].y + points[263].y) / 2,
  } : points[points.length - 1]
  const centerX = (leftEye.x + rightEye.x) / 2
  const centerY = (leftEye.y + rightEye.y) / 2
  const scale = Math.max(Math.hypot(rightEye.x - leftEye.x, rightEye.y - leftEye.y), 1)
  return points.flatMap((point) => [(point.x - centerX) / scale, (point.y - centerY) / scale])
}

function distance(a: Descriptor, b: Descriptor): number {
  const length = Math.min(a.length, b.length)
  let sum = 0
  for (let index = 0; index < length; index += 1) sum += (a[index] - b[index]) ** 2
  return Math.sqrt(sum / length)
}

export default function App() {
  const videoRef = useRef<HTMLVideoElement>(null)
  const canvasRef = useRef<HTMLCanvasElement>(null)
  const faceDetectorRef = useRef<faceDetection.FaceDetector | null>(null)
  const detectorRef = useRef<faceLandmarksDetection.FaceLandmarksDetector | null>(null)
  const streamRef = useRef<MediaStream | null>(null)
  const enrolledRef = useRef<Descriptor | null>(null)
  const animationRef = useRef<number | null>(null)
  const processingRef = useRef(false)
  const loopIdRef = useRef(0)
  const [modelStatus, setModelStatus] = useState('Loading model')
  const [cameraStatus, setCameraStatus] = useState('Camera is off')
  const [recognition, setRecognition] = useState('Waiting for a face')
  const [confidence, setConfidence] = useState(0)
  const [faceCount, setFaceCount] = useState(0)
  const [isRunning, setIsRunning] = useState(false)
  const [isEnrolled, setIsEnrolled] = useState(false)
  const [notice, setNotice] = useState('Start the camera to begin scanning.')

  useEffect(() => {
    let cancelled = false
    async function loadModel() {
      await tf.ready()
      const faceDetector = await faceDetection.createDetector(
        faceDetection.SupportedModels.MediaPipeFaceDetector,
        { runtime: 'tfjs', maxFaces: 1 },
      )
      const detector = await faceLandmarksDetection.createDetector(
        faceLandmarksDetection.SupportedModels.MediaPipeFaceMesh,
        { runtime: 'tfjs', refineLandmarks: true, maxFaces: 1 },
      )
      if (!cancelled) {
        faceDetectorRef.current = faceDetector
        detectorRef.current = detector
        setModelStatus('TensorFlow.js ready')
      }
      else faceDetector.dispose()
    }
    loadModel().catch(() => setModelStatus('Model failed to load'))
    return () => {
      cancelled = true
      faceDetectorRef.current?.dispose()
      detectorRef.current?.dispose()
    }
  }, [])

  const drawFrame = useCallback(async (loopId: number) => {
    if (loopId !== loopIdRef.current) return
    const video = videoRef.current
    const canvas = canvasRef.current
    const faceDetector = faceDetectorRef.current
    const detector = detectorRef.current
    if (!video || !canvas || !faceDetector || !detector || video.readyState < 2) {
      animationRef.current = requestAnimationFrame(() => void drawFrame(loopId))
      return
    }
    if (processingRef.current) {
      animationRef.current = requestAnimationFrame(() => void drawFrame(loopId))
      return
    }
    processingRef.current = true
    canvas.width = video.videoWidth
    canvas.height = video.videoHeight
    const context = canvas.getContext('2d')
    if (!context) {
      processingRef.current = false
      return
    }
    let detectedFaces: faceDetection.Face[]
    try {
      detectedFaces = await faceDetector.estimateFaces(video, { flipHorizontal: false })
    } catch {
      processingRef.current = false
      if (loopId === loopIdRef.current) setNotice('Face detection failed. Try restarting the camera.')
      return
    }
    processingRef.current = false
    if (loopId !== loopIdRef.current) return
    context.clearRect(0, 0, canvas.width, canvas.height)
    setFaceCount(detectedFaces.length)
    if (detectedFaces[0]) {
      const face = detectedFaces[0]
      const box = face.box
      const landmarkFaces = await detector.estimateFaces(video, { flipHorizontal: false })
      const current = landmarkFaces[0] ? descriptor(landmarkFaces[0]) : null
      if (!current) {
        animationRef.current = requestAnimationFrame(() => void drawFrame(loopId))
        return
      }
      const matchDistance = enrolledRef.current ? distance(current, enrolledRef.current) : Number.POSITIVE_INFINITY
      const similarity = enrolledRef.current ? Math.max(0, 1 - matchDistance / MATCH_THRESHOLD) : 0
      const matched = Boolean(enrolledRef.current && matchDistance < MATCH_THRESHOLD)
      setConfidence(Math.round((enrolledRef.current ? similarity : 0) * 100))
      setRecognition(enrolledRef.current ? (matched ? 'Match found · Local profile' : 'Unknown face') : 'Face detected')
      context.strokeStyle = matched ? '#63e6be' : '#7c8cff'
      context.lineWidth = 3
      context.strokeRect(box.xMin, box.yMin, box.width, box.height)
      context.fillStyle = matched ? '#63e6be' : '#7c8cff'
      context.font = '600 14px Inter, sans-serif'
      context.fillText(matched ? 'MATCH' : enrolledRef.current ? 'UNKNOWN' : 'FACE', box.xMin + 10, box.yMin - 10)
    } else {
      setRecognition('Waiting for a face')
      setConfidence(0)
    }
    animationRef.current = requestAnimationFrame(() => void drawFrame(loopId))
  }, [])

  async function toggleCamera() {
    if (isRunning) {
      loopIdRef.current += 1
      if (animationRef.current) cancelAnimationFrame(animationRef.current)
      streamRef.current?.getTracks().forEach((track) => track.stop())
      if (videoRef.current) videoRef.current.srcObject = null
      setIsRunning(false)
      setFaceCount(0)
      setRecognition('Waiting for a face')
      setConfidence(0)
      setCameraStatus('Camera is off')
      setNotice('Camera paused. Your enrolled profile stays on this device.')
      return
    }
    if (!detectorRef.current) return setNotice('The TensorFlow.js model is still loading.')
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: 'user', width: 1280, height: 720 }, audio: false })
      streamRef.current = stream
      if (videoRef.current) {
        const video = videoRef.current
        video.srcObject = stream
        await video.play()
        if (video.videoWidth === 0) {
          await new Promise<void>((resolve, reject) => {
            const onLoaded = () => {
              video.removeEventListener('loadedmetadata', onLoaded)
              resolve()
            }
            video.addEventListener('loadedmetadata', onLoaded, { once: true })
            window.setTimeout(() => {
              video.removeEventListener('loadedmetadata', onLoaded)
              reject(new Error('Camera video metadata did not load'))
            }, 5000)
          })
        }
      }
      setIsRunning(true)
      setCameraStatus('Live camera')
      setNotice('Look at the camera, then enroll this face as a local profile.')
      loopIdRef.current += 1
      void drawFrame(loopIdRef.current)
    } catch (error) {
      streamRef.current?.getTracks().forEach((track) => track.stop())
      streamRef.current = null
      const name = error instanceof DOMException ? error.name : ''
      setNotice(name === 'NotAllowedError'
        ? 'Camera permission was blocked. Allow camera access, then try again.'
        : name === 'NotFoundError'
          ? 'No camera was found. Connect a webcam, then try again.'
          : 'Camera could not start. Check browser permissions and try again.')
    }
  }

  async function enrollFace() {
    const video = videoRef.current
    if (!video || !detectorRef.current || !isRunning) return setNotice('Start the camera before enrolling a profile.')
    let faces: Face[]
    try {
      faces = await detectorRef.current.estimateFaces(video, { flipHorizontal: false })
    } catch {
      return setNotice('Face detection failed. Try restarting the camera.')
    }
    if (!faces[0]) return setNotice('No face found. Move into the frame and try again.')
    // Average a few samples so a blink or a small head movement does not
    // become the only representation of the enrolled face.
    const samples = [descriptor(faces[0])]
    for (let sample = 0; sample < 2; sample += 1) {
      await new Promise<void>((resolve) => requestAnimationFrame(() => resolve()))
      const nextFaces = await detectorRef.current!.estimateFaces(video, { flipHorizontal: false })
      if (nextFaces[0]) samples.push(descriptor(nextFaces[0]))
    }
    enrolledRef.current = samples[0].map((_, index) => samples.reduce((sum, item) => sum + item[index], 0) / samples.length)
    setIsEnrolled(true)
    setNotice('Profile enrolled locally. Matching never leaves this browser tab.')
  }

  useEffect(() => () => streamRef.current?.getTracks().forEach((track) => track.stop()), [])

  return (
    <main className="app-shell">
      <header className="topbar">
        <div className="brand"><span className="brand-mark"><ScanFace size={21} /></span><span>Tensor<span className="accent">Face</span></span></div>
        <div className="topbar-note"><span className="pulse" /> Browser-only demo <span className="divider" /> v0.1</div>
      </header>
      <section className="hero">
        <div className="eyebrow"><Sparkles size={15} /> TensorFlow.js playground</div>
        <h1>Recognize faces.<br /><em>Respect privacy.</em></h1>
        <p className="hero-copy">A minimal, local-first starter for building face recognition experiences with your webcam and TensorFlow.js.</p>
        <div className="hero-actions"><button className="primary-button" onClick={() => void toggleCamera()}><Camera size={18} /> {isRunning ? 'Stop camera' : 'Start camera'}</button><span className="permission"><ShieldCheck size={15} /> Nothing is uploaded</span></div>
      </section>
      <section className="workspace-grid">
        <div className="camera-card">
          <div className="card-top"><span className="live-label"><span className={isRunning ? 'live-dot' : 'idle-dot'} /> {cameraStatus}</span><span className="model-label"><Cpu size={14} /> {modelStatus}</span></div>
          <div className="camera-stage"><video ref={videoRef} muted playsInline /><canvas ref={canvasRef} /><div className="corner top-left" /><div className="corner top-right" /><div className="corner bottom-left" /><div className="corner bottom-right" />{!isRunning && <div className="empty-camera"><div className="camera-icon"><Camera size={28} /></div><strong>Camera preview</strong><span>Start your camera to detect a face</span></div>}</div>
          <div className="camera-footer"><span><span className="green-dot" /> {faceCount ? `${faceCount} face${faceCount > 1 ? 's' : ''} in frame` : 'No face in frame'}</span><span>1280 × 720</span></div>
        </div>
        <aside className="side-column">
          <div className="status-card"><div className="section-kicker">Recognition status <Info size={14} /></div><div className="recognition-row"><div className="avatar"><UserRound size={25} /></div><div><strong>{recognition}</strong><span>{isEnrolled ? 'Comparing with enrolled profile' : 'No profile enrolled yet'}</span></div><div className="confidence"><b>{confidence}%</b><span>confidence</span></div></div><div className="progress"><span style={{ width: `${confidence}%` }} /></div></div>
          <div className="enroll-card"><div className="section-kicker">Local profile</div><h2>Train the demo</h2><p>Enroll one face to see the local matcher identify it in real time.</p><button className="secondary-button" onClick={() => void enrollFace()}><Check size={17} /> {isEnrolled ? 'Re-enroll current face' : 'Enroll this face'}</button><div className="privacy-note"><ShieldCheck size={15} /><span>Landmarks are held in memory only and cleared on refresh.</span></div></div>
          <div className="how-card"><div className="section-kicker">How it works</div><div className="step"><span>01</span><div><strong>Detect</strong><small>MediaPipe Face Mesh finds landmarks.</small></div></div><div className="step"><span>02</span><div><strong>Enroll</strong><small>A normalized descriptor stays local.</small></div></div><div className="step"><span>03</span><div><strong>Match</strong><small>Live landmarks are compared on-device.</small></div></div></div>
        </aside>
      </section>
      <footer><span><CircleHelp size={15} /> {notice}</span><span>Built with TensorFlow.js · No server required</span></footer>
    </main>
  )
}
