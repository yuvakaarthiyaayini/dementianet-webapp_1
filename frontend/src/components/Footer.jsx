import { Link } from 'react-router-dom'
import { AudioWaveform } from 'lucide-react'

export default function Footer() {
  return (
    <footer className="bg-navy-950 text-gray-300 mt-auto">
      <div className="max-w-6xl mx-auto px-6 py-14 grid grid-cols-2 md:grid-cols-4 gap-8">
        <div className="col-span-2">
          <div className="flex items-center gap-2 font-bold text-white text-lg mb-3">
            <AudioWaveform className="text-teal-500" size={20} />
            DementiaNet
          </div>
          <p className="text-sm text-gray-400 max-w-sm">
            An experimental research initiative exploring speech and acoustic
            biomarkers for dementia screening research. Not a medical device.
          </p>
        </div>

        <div>
          <h4 className="text-white font-semibold mb-3 text-sm">Project</h4>
          <ul className="space-y-2 text-sm text-gray-400">
            <li><Link to="/about" className="hover:text-white">About</Link></li>
            <li><Link to="/technology" className="hover:text-white">Technology</Link></li>
            <li><Link to="/research" className="hover:text-white">Research</Link></li>
            <li><Link to="/assessment" className="hover:text-white">Get Started</Link></li>
          </ul>
        </div>

        <div>
          <h4 className="text-white font-semibold mb-3 text-sm">Legal</h4>
          <ul className="space-y-2 text-sm text-gray-400">
            <li><Link to="/research" className="hover:text-white">Privacy Policy</Link></li>
            <li><Link to="/research" className="hover:text-white">Disclaimer</Link></li>
            <li><Link to="/contact" className="hover:text-white">Contact</Link></li>
          </ul>
        </div>
      </div>

      <div className="border-t border-white/10 py-6 text-center text-xs text-gray-500 px-6">
        © {new Date().getFullYear()} DementiaNet Research Project. Experimental
        prototype — not clinically validated. Not affiliated with any medical institution
        unless explicitly stated.
      </div>
    </footer>
  )
}
