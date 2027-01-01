import { useCallback, useEffect, useRef, useState } from 'react'
import * as tf from '@tensorflow/tfjs'
import * as faceDetection from '@tensorflow-models/face-detection'
import * as faceLandmarksDetection from '@tensorflow-models/face-landmarks-detection'
import { Camera, Check, CircleHelp, Cpu, Info, ScanFace, ShieldCheck, Sparkles, Target, Trash2, UserRound } from 'lucide-react'

type Face = faceLandmarksDetection.Face
type Descriptor = number[]
type EnrolledUser = { id: string; name: string; descriptor: Descriptor; createdAt: number }

const USERS_STORAGE_KEY = 'tensorface-enrolled-users'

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
  const selectedUserRef = useRef<EnrolledUser | null>(null)
  const descriptorHistoryRef = useRef<Descriptor[]>([])
  const animationRef = useRef<number | null>(null)
  const processingRef = useRef(false)
  const loopIdRef = useRef(0)
  const [modelStatus, setModelStatus] = useState('Loading model')
  const [cameraStatus, setCameraStatus] = useState('Camera is off')
  const [recognition, setRecognition] = useState('Waiting for a face')
  const [confidence, setConfidence] = useState(0)
  const [faceCount, setFaceCount] = useState(0)
  const [isRunning, setIsRunning] = useState(false)
  const [userName, setUserName] = useState('')
  const [users, setUsers] = useState<EnrolledUser[]>(() => {
    try {
      const stored = localStorage.getItem(USERS_STORAGE_KEY)
      return stored ? JSON.parse(stored) as EnrolledUser[] : []
    } catch {
      return []
    }
  })
  const [selectedUserId, setSelectedUserId] = useState<string | null>(null)
  const [notice, setNotice] = useState('Start the camera to begin scanning.')

  selectedUserRef.current = users.find((user) => user.id === selectedUserId) ?? null

  useEffect(() => {
    try {
      localStorage.setItem(USERS_STORAGE_KEY, JSON.stringify(users))
    } catch {
      setNotice('Browser storage is unavailable. Profiles cannot be saved after refresh.')
    }
  }, [users])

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
    loadModel().catch(() => {
      setModelStatus('Model failed to load')
      setNotice('Face model failed to load. Refresh the page and try again.')
    })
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
      let landmarkFaces: Face[]
      try {
        landmarkFaces = await detector.estimateFaces(video, { flipHorizontal: false })
      } catch {
        if (loopId === loopIdRef.current) setNotice('Landmark detection failed. Keep the camera steady and try again.')
        animationRef.current = requestAnimationFrame(() => void drawFrame(loopId))
        return
      }
      const current = landmarkFaces[0] ? descriptor(landmarkFaces[0]) : null
      if (!current) {
        animationRef.current = requestAnimationFrame(() => void drawFrame(loopId))
        return
      }
      descriptorHistoryRef.current = [...descriptorHistoryRef.current.slice(-4), current]
      const selectedUser = selectedUserRef.current
      const matchDistance = selectedUser ? distance(current, selectedUser.descriptor) : Number.POSITIVE_INFINITY
      const similarity = selectedUser ? Math.max(0, 1 - matchDistance / MATCH_THRESHOLD) : 0
      const matched = Boolean(selectedUser && matchDistance < MATCH_THRESHOLD)
      setConfidence(Math.round((selectedUser ? similarity : 0) * 100))
      setRecognition(selectedUser ? (matched ? `Match found · ${selectedUser.name}` : 'Unknown face') : 'Face detected')
      context.strokeStyle = matched ? '#63e6be' : '#7c8cff'
      context.lineWidth = 3
      context.strokeRect(box.xMin, box.yMin, box.width, box.height)
      context.fillStyle = matched ? '#63e6be' : '#7c8cff'
      context.font = '600 14px Inter, sans-serif'
      const overlayLabel = selectedUser ? (matched ? selectedUser.name : `UNKNOWN · ${selectedUser.name}`) : 'FACE'
      context.fillText(overlayLabel, box.xMin + 10, box.yMin - 10)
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
      descriptorHistoryRef.current = []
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

  function makeUserId() {
    return typeof crypto.randomUUID === 'function' ? crypto.randomUUID() : `${Date.now()}-${Math.random()}`
  }

  function selectUser(user: EnrolledUser) {
    setSelectedUserId(user.id)
    setRecognition(`Detecting ${user.name}`)
    setConfidence(0)
    setNotice(`Looking for ${user.name} in the camera.`)
  }

  function deleteUser(id: string) {
    const user = users.find((item) => item.id === id)
    setUsers((current) => current.filter((item) => item.id !== id))
    if (selectedUserId === id) {
      setSelectedUserId(null)
      setRecognition('Face detected')
      setConfidence(0)
    }
    if (user) setNotice(`${user.name} removed from this browser.`)
  }

  async function enrollFace() {
    const video = videoRef.current
    if (!video || !detectorRef.current || !isRunning) return setNotice('Start the camera before enrolling a profile.')
    const name = userName.trim()
    if (!name) return setNotice('Enter a name before enrolling this face.')
    setNotice(`Capturing ${name}'s face. Hold still for a moment...`)
    const startedAt = Date.now()
    while (descriptorHistoryRef.current.length === 0 && Date.now() - startedAt < 2500) {
      await new Promise<void>((resolve) => window.setTimeout(resolve, 100))
    }
    const samples = descriptorHistoryRef.current
    if (samples.length === 0) return setNotice('No face landmarks captured. Center your face and try again.')
    // Average recent live samples so a blink or a small head movement does
    // not become the only representation of the enrolled face.
    const enrolledDescriptor = samples[0].map((_, index) => samples.reduce((sum, item) => sum + item[index], 0) / samples.length)
    const newUser: EnrolledUser = { id: makeUserId(), name, descriptor: enrolledDescriptor, createdAt: Date.now() }
    const nextUsers = [...users, newUser]
    try {
      localStorage.setItem(USERS_STORAGE_KEY, JSON.stringify(nextUsers))
    } catch {
      return setNotice('Could not save this profile. Browser storage may be blocked or full.')
    }
    setUsers(nextUsers)
    setSelectedUserId(newUser.id)
    setUserName('')
    setNotice(`${name} enrolled locally. Matching never leaves this browser.`)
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
          <div className="status-card"><div className="section-kicker">Recognition status <Info size={14} /></div><div className="recognition-row"><div className="avatar"><UserRound size={25} /></div><div><strong>{recognition}</strong><span>{selectedUserRef.current ? `Comparing with ${selectedUserRef.current.name}` : 'Select an enrolled user to detect'}</span></div><div className="confidence"><b>{confidence}%</b><span>confidence</span></div></div><div className="progress"><span style={{ width: `${confidence}%` }} /></div></div>
          <div className="enroll-card"><div className="section-kicker">Local profiles</div><h2>Enroll a user</h2><p>Save face landmarks locally, then select a user to detect them.</p><input className="name-input" value={userName} onChange={(event) => setUserName(event.target.value)} placeholder="User name" aria-label="User name" /><button className="secondary-button" onClick={() => void enrollFace()}><Check size={17} /> Enroll this face</button><div className="user-list">{users.length === 0 ? <small className="empty-users">No enrolled users yet.</small> : users.map((user) => <div className={`user-item${selectedUserId === user.id ? ' selected' : ''}`} key={user.id}><div className="user-info"><UserRound size={15} /><strong>{user.name}</strong></div><div className="user-actions"><button className="detect-button" onClick={() => selectUser(user)}><Target size={14} /> Detect</button><button className="delete-button" onClick={() => deleteUser(user.id)} aria-label={`Delete ${user.name}`}><Trash2 size={14} /></button></div></div>)}</div><div className="privacy-note"><ShieldCheck size={15} /><span>Profiles are stored in this browser only.</span></div></div>
          <div className="how-card"><div className="section-kicker">How it works</div><div className="step"><span>01</span><div><strong>Detect</strong><small>MediaPipe Face Mesh finds landmarks.</small></div></div><div className="step"><span>02</span><div><strong>Enroll</strong><small>A normalized descriptor stays local.</small></div></div><div className="step"><span>03</span><div><strong>Match</strong><small>Live landmarks are compared on-device.</small></div></div></div>
        </aside>
      </section>
      <footer><span><CircleHelp size={15} /> {notice}</span><span>Built with TensorFlow.js · No server required</span></footer>
    </main>
  )
}
