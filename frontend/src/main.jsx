import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import './index.css'
import App from './App.jsx'
import { BRAND } from './brand'

for (const [key, value] of Object.entries({ '--accent': BRAND.colours.primary, '--background': BRAND.colours.background, '--text': BRAND.colours.text, '--secondary-accent': BRAND.colours.secondary })) {
  document.documentElement.style.setProperty(key, value)
}
document.title = BRAND.productName
document.querySelector('meta[name="description"]')?.setAttribute('content', BRAND.description)

createRoot(document.getElementById('root')).render(
  <StrictMode>
    <App />
  </StrictMode>,
)
