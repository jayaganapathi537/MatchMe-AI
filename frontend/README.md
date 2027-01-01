# Match Me! frontend

The React/Vite consumer interface for the **Skin AI** academic technical project.

**match me!** — Your colours. Your style. Your match.

Match Me! is provisional pending trademark and domain clearance. This rebrand does not rename technical packages, model paths or datasets.

Consumer identity is centralized in `src/brand.js`. The app and palette export use this configuration; Vite injects its title, description and primary colour into HTML metadata. `public/favicon.svg` is an original MM! monogram using the same brand palette.

From the project root run `npm --prefix frontend run dev`, `npm --prefix frontend run build`, or `npm --prefix frontend run lint`. Start the local FastAPI server separately as described in the root README. Existing camera, analysis, feedback, palette, catalogue and outfit workflows remain available.

## Multi-page editorial redesign

React Router now provides Home, Analysis, Palette, Discover, Outfit Studio,
Profile and About routes. `src/state/` keeps confirmed profiles/preferences only
in memory; photographs remain scoped to the analysis page and clear on exit.
Refresh clears the profile rather than persisting sensitive data. The existing API now supports opt-in genuine frozen MobileNet inference and
explicit profile confirmation/correction. Manual mode remains the default. See
[current UI validation](../docs/UI_REFINEMENT.md) and
[local academic model setup](../docs/ML_INTEGRATION.md).

Design uses locally bundled Playfair Display/Manrope, Lucide icons and shared CSS
variables. The Home photograph is an external public Pexels asset with source/author credits; fictional
catalogue garments use labelled original colour illustrations. The production
host must support history fallback for direct React Router URLs.
