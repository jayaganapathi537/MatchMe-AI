# Match Me! frontend

The React/Vite consumer interface for the **Skin AI** academic technical project.

**match me!** — Your colours. Your style. Your match.

Match Me! is provisional pending trademark and domain clearance. This rebrand does not rename technical packages, model paths or datasets.

Consumer identity is centralized in `src/brand.js`. The app and palette export use this configuration; Vite injects its title, description and primary colour into HTML metadata. `public/favicon.svg` is an original MM! monogram using the same brand palette.

From the project root run `npm --prefix frontend run dev`, `npm --prefix frontend run build`, or `npm --prefix frontend run lint`. Start the local FastAPI server separately as described in the root README. Existing camera, analysis, feedback, palette, catalogue and outfit workflows remain available.
