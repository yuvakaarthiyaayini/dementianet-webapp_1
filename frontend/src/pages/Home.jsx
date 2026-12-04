import { Link } from 'react-router-dom'
import {
  Upload, Cpu, FlaskConical, FileBarChart, Waves,
  BrainCircuit, Layers, SlidersHorizontal, ShieldCheck, ArrowRight
} from 'lucide-react'
import WaveformVisual from '../components/WaveformVisual.jsx'
import DisclaimerBanner from '../components/DisclaimerBanner.jsx'

const steps = [
  { icon: Upload, title: 'Upload Audio', desc: 'Submit a short voice recording in WAV, MP3, or FLAC format through a secure upload flow.' },
  { icon: Waves, title: 'Audio Processing', desc: 'The recording is validated, temporarily stored, and prepared for feature extraction.' },
  { icon: Cpu, title: 'AI-Based Analysis', desc: 'An inference pipeline (mock in this build) analyzes acoustic and speech-derived features.' },
  { icon: FileBarChart, title: 'Research Results', desc: 'An experimental screening estimate is generated and presented on the results dashboard.' },
]

const techItems = [
  { icon: Waves, title: 'Acoustic Feature Extraction', desc: 'Pitch, jitter, shimmer, pause patterns and spectral characteristics — planned for the research pipeline.' },
  { icon: SlidersHorizontal, title: 'Paralinguistic Analysis', desc: 'Non-lexical speech characteristics such as rhythm and articulation, under active research.' },
  { icon: BrainCircuit, title: 'Machine Learning', desc: 'Classical ML approaches are being explored as a baseline for screening estimates.' },
  { icon: Layers, title: 'Deep Learning Embeddings', desc: 'Learned speech representations are a planned research direction, not yet integrated.' },
  { icon: FlaskConical, title: 'Model Calibration & Evaluation', desc: 'Calibration and evaluation methodology will be documented once a real model is integrated.' },
]

export default function Home() {
  return (
    <div>
      {/* Hero */}
      <section className="bg-gradient-to-b from-navy-900 to-navy-950 text-white">
        <div className="section grid md:grid-cols-2 gap-12 items-center !py-24">
          <div>
            <span className="badge bg-teal-500/10 text-teal-400 mb-6">
              Experimental Research Platform
            </span>
            <h1 className="text-4xl md:text-5xl font-extrabold leading-tight tracking-tight">
              Understanding Cognitive Health Through Voice Intelligence
            </h1>
            <p className="mt-6 text-gray-300 text-lg leading-relaxed">
              DementiaNet is an AI-assisted research initiative exploring speech and
              acoustic biomarkers for experimental dementia screening.
            </p>
            <div className="mt-8 flex flex-wrap gap-4">
              <Link to="/assessment" className="btn-teal">
                Start Assessment <ArrowRight size={18} />
              </Link>
              <Link to="/research" className="btn-secondary !bg-transparent !text-white !border-white/20 hover:!bg-white/5">
                Explore Research
              </Link>
            </div>
          </div>
          <WaveformVisual />
        </div>
      </section>

      {/* About */}
      <section className="section">
        <div className="max-w-3xl">
          <h2 className="text-3xl font-bold text-navy-900">About DementiaNet</h2>
          <p className="mt-4 text-gray-600 leading-relaxed">
            Voice carries far more than words — subtle acoustic and linguistic patterns
            in how we speak may reflect underlying cognitive processes. DementiaNet
            investigates whether speech and acoustic characteristics, analyzed through
            machine learning, could support early, research-driven exploration of
            cognitive health signals.
          </p>
          <p className="mt-4 text-gray-600 leading-relaxed">
            This platform provides the infrastructure for that research: a secure way
            to collect voice recordings, run them through an analysis pipeline, and
            present structured, transparent results for research purposes.
          </p>
        </div>
      </section>

      {/* How it works */}
      <section className="bg-white border-y border-gray-100">
        <div className="section">
          <h2 className="text-3xl font-bold text-navy-900 mb-12 text-center">How It Works</h2>
          <div className="grid md:grid-cols-4 gap-6">
            {steps.map((s, i) => (
              <div key={s.title} className="card text-center">
                <div className="w-12 h-12 mx-auto rounded-xl bg-navy-900 text-teal-400 flex items-center justify-center mb-4">
                  <s.icon size={22} />
                </div>
                <div className="text-xs font-semibold text-teal-600 mb-1">STEP {i + 1}</div>
                <h3 className="font-semibold text-navy-900">{s.title}</h3>
                <p className="text-sm text-gray-500 mt-2 leading-relaxed">{s.desc}</p>
              </div>
            ))}
          </div>
        </div>
      </section>

      {/* Technology */}
      <section className="section">
        <h2 className="text-3xl font-bold text-navy-900 mb-2 text-center">Technology</h2>
        <p className="text-gray-500 text-center max-w-2xl mx-auto mb-12">
          Capabilities marked as planned are part of the research roadmap and are not
          yet active in the current build of this platform.
        </p>
        <div className="grid md:grid-cols-3 gap-6">
          {techItems.map((t) => (
            <div key={t.title} className="card">
              <div className="w-10 h-10 rounded-lg bg-softblue-50 text-navy-700 flex items-center justify-center mb-4">
                <t.icon size={20} />
              </div>
              <h3 className="font-semibold text-navy-900">{t.title}</h3>
              <p className="text-sm text-gray-500 mt-2 leading-relaxed">{t.desc}</p>
              <span className="badge bg-gray-100 text-gray-500 mt-4">Planned</span>
            </div>
          ))}
        </div>
      </section>

      {/* Disclaimer */}
      <section className="section !py-12">
        <DisclaimerBanner />
      </section>
    </div>
  )
}
