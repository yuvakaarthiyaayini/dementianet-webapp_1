import { useState } from 'react'
import { Link, NavLink } from 'react-router-dom'
import { AudioWaveform, Menu, X } from 'lucide-react'

const links = [
  { to: '/', label: 'Home' },
  { to: '/about', label: 'About' },
  { to: '/technology', label: 'Technology' },
  { to: '/research', label: 'Research' },
  { to: '/contact', label: 'Contact' },
]

export default function Navbar() {
  const [open, setOpen] = useState(false)

  return (
    <header className="sticky top-0 z-40 bg-white/90 backdrop-blur border-b border-gray-100">
      <div className="max-w-6xl mx-auto px-6 h-16 flex items-center justify-between">
        <Link to="/" className="flex items-center gap-2 font-bold text-navy-900 text-lg">
          <span className="w-8 h-8 rounded-lg bg-navy-900 flex items-center justify-center">
            <AudioWaveform className="w-4.5 h-4.5 text-teal-500" size={18} />
          </span>
          DementiaNet
        </Link>

        <nav className="hidden md:flex items-center gap-8 text-sm font-medium text-gray-600">
          {links.map((l, i) => (
            <NavLink
              key={l.label + i}
              to={l.to}
              className={({ isActive }) =>
                `hover:text-navy-900 transition-colors ${isActive ? 'text-navy-900' : ''}`
              }
            >
              {l.label}
            </NavLink>
          ))}
        </nav>

        <div className="hidden md:block">
          <Link to="/assessment" className="btn-primary !px-5 !py-2.5 text-sm">
            Get Started
          </Link>
        </div>

        <button
          className="md:hidden p-2 text-navy-900"
          onClick={() => setOpen(!open)}
          aria-label="Toggle menu"
        >
          {open ? <X size={22} /> : <Menu size={22} />}
        </button>
      </div>

      {open && (
        <div className="md:hidden border-t border-gray-100 bg-white px-6 py-4 flex flex-col gap-4 text-sm font-medium text-gray-700">
          {links.map((l, i) => (
            <Link key={l.label + i} to={l.to} onClick={() => setOpen(false)}>{l.label}</Link>
          ))}
          <Link to="/assessment" className="btn-primary text-sm justify-center" onClick={() => setOpen(false)}>
            Get Started
          </Link>
        </div>
      )}
    </header>
  )
}
