// Decorative abstract waveform used on the hero section. Pure SVG, no
// external assets, themed with the app's navy / teal palette.
export default function WaveformVisual({ className = '' }) {
  const bars = [14, 26, 40, 60, 80, 54, 70, 46, 30, 58, 72, 40, 24, 50, 66, 36, 20, 44, 28, 16]
  return (
    <div className={`card bg-navy-950 border-navy-800 ${className}`}>
      <div className="flex items-end justify-between gap-1 h-40">
        {bars.map((h, i) => (
          <div
            key={i}
            className="flex-1 rounded-full bg-gradient-to-t from-teal-600 to-softblue-500/70"
            style={{ height: `${h}%`, opacity: 0.55 + (i % 5) * 0.09 }}
          />
        ))}
      </div>
      <div className="flex justify-between items-center mt-4 text-xs text-gray-400">
        <span>Acoustic signal — illustrative only</span>
        <span className="text-teal-400 font-medium">Research use</span>
      </div>
    </div>
  )
}
