import {
  Mic, MicOff, Upload, Waves, Scissors, VolumeX, SlidersHorizontal,
  AudioLines, BarChart3, Activity, Gauge, Timer, PauseCircle,
  BrainCircuit, Cpu, Network, TreePine, GitBranch, Boxes, Layers3,
  Workflow, Code2, Server, Database,
} from 'lucide-react'
import TechCard from '../components/TechCard.jsx'
import DisclaimerBanner from '../components/DisclaimerBanner.jsx'

const audioInput = [
  { icon: Mic, title: 'Live Microphone Recording', description: 'Users can record speech directly in the browser using the MediaRecorder API, with live timer, pause/resume, and playback before submission.', status: 'implemented' },
  { icon: Upload, title: 'Audio File Upload', description: 'Users can upload an existing recording (WAV, MP3, FLAC, M4A, WebM) with drag-and-drop, preview, and replace support.', status: 'implemented' },
]

const preprocessing = [
  { icon: Waves, title: 'Stereo to Mono Conversion', description: 'Downmixing multi-channel audio to a single channel before analysis.', status: 'planned' },
  { icon: SlidersHorizontal, title: 'Resampling', description: 'Standardizing all input audio to a consistent sample rate expected by the model.', status: 'planned' },
  { icon: VolumeX, title: 'Noise Reduction', description: 'Suppressing background noise to improve the reliability of extracted features.', status: 'planned' },
  { icon: Gauge, title: 'Audio Normalization', description: 'Normalizing volume levels across recordings from different devices and environments.', status: 'planned' },
  { icon: Scissors, title: 'Audio Segmentation', description: 'Splitting longer recordings into analysis-ready segments.', status: 'planned' },
  { icon: MicOff, title: 'Silence Detection & Handling', description: 'Detecting and trimming leading/trailing silence and long pauses.', status: 'planned' },
]

const features = [
  { icon: AudioLines, title: 'MFCC', description: 'Mel-Frequency Cepstral Coefficients — a standard representation of the short-term power spectrum of speech.', status: 'planned' },
  { icon: BarChart3, title: 'Mel Spectrogram', description: 'A time-frequency representation of audio on the perceptually-scaled mel frequency axis.', status: 'planned' },
  { icon: Activity, title: 'Log-Mel Spectrogram', description: 'Log-scaled mel spectrogram, commonly used as input to deep learning audio models.', status: 'planned' },
  { icon: Waves, title: 'Pitch', description: 'Fundamental frequency of speech, relevant to prosody and vocal characteristics.', status: 'planned' },
  { icon: SlidersHorizontal, title: 'Jitter', description: 'Cycle-to-cycle variation in pitch period, a voice-quality acoustic measure.', status: 'planned' },
  { icon: Gauge, title: 'Shimmer', description: 'Cycle-to-cycle variation in amplitude, another voice-quality acoustic measure.', status: 'planned' },
  { icon: Timer, title: 'Speaking Rate', description: 'Rate of speech production, a paralinguistic feature studied in cognitive-speech research.', status: 'planned' },
  { icon: PauseCircle, title: 'Pause Duration', description: 'Duration and frequency of pauses within speech, relevant to fluency analysis.', status: 'planned' },
]

const dlModels = [
  { icon: BrainCircuit, title: 'WavLM', description: 'Self-supervised speech representation model explored for feature embedding extraction.', status: 'experimental' },
  { icon: Network, title: 'Wav2Vec2', description: 'Self-supervised speech model producing contextual audio representations.', status: 'experimental' },
  { icon: Layers3, title: 'HuBERT', description: 'Self-supervised model learning hidden units from speech for downstream tasks.', status: 'experimental' },
  { icon: Cpu, title: 'Whisper', description: 'Speech model usable for transcription-derived linguistic features, where relevant.', status: 'experimental' },
]

const mlModels = [
  { icon: TreePine, title: 'Random Forest', description: 'Ensemble of decision trees, a baseline classifier under evaluation.', status: 'experimental' },
  { icon: TreePine, title: 'Extra Trees', description: 'Extremely randomized trees ensemble, explored as an alternative baseline.', status: 'experimental' },
  { icon: GitBranch, title: 'CatBoost', description: 'Gradient boosting classifier being evaluated for tabular acoustic features.', status: 'experimental' },
  { icon: GitBranch, title: 'LightGBM', description: 'Gradient boosting framework under evaluation for efficiency on extracted features.', status: 'experimental' },
  { icon: Boxes, title: 'Support Vector Machine', description: 'Margin-based classifier explored as a baseline comparison model.', status: 'experimental' },
]

const stack = [
  { icon: Code2, title: 'React', description: 'Frontend UI library powering every page of this application.', status: 'implemented' },
  { icon: Workflow, title: 'Vite', description: 'Build tool and dev server for the frontend.', status: 'implemented' },
  { icon: Code2, title: 'JavaScript', description: 'Primary language for all frontend logic.', status: 'implemented' },
  { icon: Server, title: 'Python', description: 'Backend language for the FastAPI application.', status: 'implemented' },
  { icon: Server, title: 'FastAPI', description: 'Backend framework serving the health, model-info, predict, assessment, and report endpoints.', status: 'implemented' },
  { icon: Database, title: 'SQLite / SQLAlchemy', description: 'Current data layer for assessment records, with a documented path to PostgreSQL.', status: 'implemented' },
  { icon: BrainCircuit, title: 'TensorFlow', description: 'Deep learning framework planned for future model training/inference.', status: 'planned' },
  { icon: BrainCircuit, title: 'PyTorch', description: 'Deep learning framework planned for future model training/inference.', status: 'planned' },
  { icon: AudioLines, title: 'Librosa', description: 'Audio feature extraction library planned for the preprocessing pipeline.', status: 'planned' },
  { icon: Boxes, title: 'Scikit-learn', description: 'Classical ML library planned for baseline classifiers.', status: 'planned' },
  { icon: Workflow, title: 'GitHub Pages', description: 'Static hosting target for the deployed frontend.', status: 'implemented' },
]

function Section({ title, subtitle, items }) {
  return (
    <section className="mb-16">
      <h2 className="text-2xl font-bold text-navy-900">{title}</h2>
      {subtitle && <p className="text-gray-500 mt-1 mb-6 max-w-2xl">{subtitle}</p>}
      <div className="grid sm:grid-cols-2 lg:grid-cols-3 gap-5 mt-6">
        {items.map((item) => (
          <TechCard key={item.title} {...item} />
        ))}
      </div>
    </section>
  )
}

function PipelineDiagram() {
  const steps = [
    'Audio Input (mic / upload)',
    'Audio Validation',
    'Audio Preprocessing',
    'Feature Extraction',
    'Trained ML / DL Model',
    'Model Prediction',
    'Results Display',
  ]
  return (
    <div className="card bg-navy-950 border-navy-800 overflow-x-auto">
      <div className="flex items-center gap-2 min-w-max">
        {steps.map((step, i) => (
          <div key={step} className="flex items-center gap-2">
            <div className="px-4 py-3 rounded-xl bg-navy-900 border border-navy-700 text-sm text-gray-200 whitespace-nowrap">
              {step}
            </div>
            {i < steps.length - 1 && <span className="text-teal-500">→</span>}
          </div>
        ))}
      </div>
      <p className="text-xs text-gray-400 mt-4">
        Audio-processing workflow — current build implements input, validation, and a mock
        prediction step; preprocessing, feature extraction, and the trained model are under
        active research and development.
      </p>
    </div>
  )
}

export default function Technology() {
  return (
    <div className="section max-w-5xl">
      <h1 className="text-3xl font-bold text-navy-900">Technology</h1>
      <p className="text-gray-500 mt-3 max-w-2xl leading-relaxed">
        The technical architecture and technologies behind DementiaNet — clearly separating
        what is implemented today from what is experimental or planned for future research.
      </p>

      <div className="mt-8">
        <PipelineDiagram />
      </div>

      <div className="mt-16">
        <Section
          title="A. Audio Input"
          subtitle="How users provide speech recordings to the platform."
          items={audioInput}
        />
        <Section
          title="B. Audio Preprocessing"
          subtitle="Techniques used or planned to prepare raw audio for analysis."
          items={preprocessing}
        />
        <Section
          title="C. Feature Extraction"
          subtitle="Acoustic and paralinguistic features planned for the research pipeline."
          items={features}
        />
        <Section
          title="D. Deep Learning Models"
          subtitle="Speech representation models explored in the research."
          items={dlModels}
        />
        <Section
          title="E. Machine Learning Models"
          subtitle="Classification algorithms explored or planned for the screening estimate."
          items={mlModels}
        />

        <section className="mb-16">
          <h2 className="text-2xl font-bold text-navy-900">F. Model Prediction</h2>
          <p className="text-gray-500 mt-1 mb-6 max-w-2xl">
            How processed audio and extracted features become a result.
          </p>
          <div className="card">
            <p className="text-sm text-gray-600 leading-relaxed">
              Once audio has been validated, preprocessed, and converted into feature vectors
              or learned embeddings, it is passed to a trained classifier, which outputs a
              research screening estimate and, where a calibration method has genuinely been
              applied, a calibrated probability. In the current build, this step is served by
              a mock prediction module (<code>inference_service.py</code>) that returns a
              clearly labeled demonstration result while the real model is developed separately.
            </p>
          </div>
        </section>

        <Section
          title="G. Technology Stack"
          subtitle="Technologies used in this project today, versus those planned for future model work."
          items={stack}
        />
      </div>

      <DisclaimerBanner />
    </div>
  )
}
