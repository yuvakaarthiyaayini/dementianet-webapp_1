/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{js,jsx}'],
  theme: {
    extend: {
      colors: {
        navy: {
          950: '#0a1628',
          900: '#0f1f38',
          800: '#152a4a',
          700: '#1d3a63',
          600: '#27497d',
        },
        teal: {
          500: '#14b8a6',
          600: '#0d9488',
        },
        softblue: {
          50: '#f0f6ff',
          100: '#dbe9ff',
          500: '#5b8def',
        }
      },
      fontFamily: {
        sans: ['Inter', 'ui-sans-serif', 'system-ui', 'sans-serif']
      },
      boxShadow: {
        card: '0 1px 2px 0 rgba(15, 31, 56, 0.06), 0 1px 3px 0 rgba(15, 31, 56, 0.08)'
      }
    },
  },
  plugins: [],
}
