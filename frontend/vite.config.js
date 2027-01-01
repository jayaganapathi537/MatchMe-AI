import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'
import { BRAND } from './src/brand.js'

// https://vite.dev/config/
export default defineConfig({
  devtools: false,
  plugins: [react(), {
    name: 'consumer-brand-metadata',
    transformIndexHtml(html) {
      return html.replaceAll('%BRAND_NAME%', BRAND.productName)
        .replaceAll('%BRAND_DESCRIPTION%', BRAND.description)
        .replaceAll('%BRAND_PRIMARY%', BRAND.colours.primary)
    },
  }],
})
