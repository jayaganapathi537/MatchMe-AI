
import { useEffect, useState } from "react";
import "./App.css";
import { BRAND } from "./brand";
import FeedbackForm from "./FeedbackForm";
import OutfitSuggestions from "./OutfitSuggestions";
import ShopColours from "./ShopColours";
import CameraCapture from "./CameraCapture";
import PaletteDownload from "./PaletteDownload";

const API = "http://127.0.0.1:8000";

const SKIN_TONES = [
  "#F6EDE4",
  "#F3E7DB",
  "#F7EAD0",
  "#EADABA",
  "#D7BD96",
  "#A07E56",
  "#825C43",
  "#604134",
  "#3A312A",
  "#292420",
];

function SkinToneSelector({
  value,
  onChange,
  modelAvailable,
  disabled,
}) {
  return (
    <fieldset className="tone-selector" disabled={disabled}>
      <legend>Skin tone</legend>

      <div className="tone-grid">
        {SKIN_TONES.map((colour, index) => {
          const level = String(index + 1);
          const selected = value === level;

          return (
            <label
              key={level}
              className={`tone-option ${
                selected ? "selected" : ""
              }`}
            >
              <input
                type="radio"
                name="skin-tone"
                value={level}
                checked={selected}
                onChange={() => onChange(level)}
              />

              <span
                className="tone-circle"
                style={{ backgroundColor: colour }}
              >
                {selected && (
                  <span className="selected-check" aria-hidden="true">
                    ✓
                  </span>
                )}
              </span>

              <span>MST-{level}</span>
            </label>
          );
        })}
      </div>

      {modelAvailable && (
        <label className="automatic-option">
          <input
            type="radio"
            name="skin-tone"
            value=""
            checked={value === ""}
            onChange={() => onChange("")}
          />
          Automatic detection
        </label>
      )}

      <small className="tone-hint">
        Select the reference colour closest to your skin's
        appearance. Screen colours are approximate.
      </small>
    </fieldset>
  );
}

function Palette({ colours }) {
  const [copied, setCopied] = useState("");
  const [copyError, setCopyError] = useState("");

  async function copyColour(hex) {
    try {
      await navigator.clipboard.writeText(hex);
      setCopied(hex);
      setCopyError("");
    } catch {
      setCopyError("Unable to copy. Select the HEX code manually.");
    }
  }

  return (
    <>
      <div className="palette">
        {colours.map((colour) => (
          <article className="colour-card" key={colour.hex}>
            <button
              type="button"
              className="swatch"
              style={{ backgroundColor: colour.hex }}
              onClick={() => copyColour(colour.hex)}
              aria-label={`Copy ${colour.name} ${colour.hex}`}
              title="Copy HEX code"
            />

            <div className="colour-info">
              <strong>{colour.name}</strong>

              <small>
                {copied === colour.hex
                  ? `Copied ${colour.hex}`
                  : colour.hex}
              </small>
            </div>
          </article>
        ))}
      </div>

      {copyError && (
        <p className="error" role="alert">
          {copyError}
        </p>
      )}
    </>
  );
}

export default function App() {
  const [outfitAvailable, setOutfitAvailable] = useState(false);
  const [camera, setCamera] = useState(false);
  const [visualize, setVisualize] = useState(false);
  const [showRegions, setShowRegions] = useState(false);
  const [image, setImage] = useState(null);
  const [preview, setPreview] = useState("");
  const [mst, setMst] = useState("");
  const [undertone, setUndertone] = useState("");
  const [modelAvailable, setModelAvailable] = useState(false);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  useEffect(() => {
    let active = true;

    fetch(`${API}/api/health`)
      .then((response) => {
        if (!response.ok) {
          throw new Error("Server unavailable.");
        }

        return response.json();
      })
      .then((data) => {
        if (active) {
          setModelAvailable(data.model_file_available);
        }
      })
      .catch(() => {
        if (active) {
          setError("Unable to connect to the analysis server.");
        }
      });

    return () => {
      active = false;
    };
  }, []);

  useEffect(() => {
    return () => {
      if (preview) {
        URL.revokeObjectURL(preview);
      }
    };
  }, [preview]);

  function selectImage(event) {
    if (loading) return;

    setCamera(false);
    const file = event.target.files?.[0];

    setResult(null);
    setOutfitAvailable(false);
    setShowRegions(false);
    setError("");

    if (!file) {
      setImage(null);
      setPreview("");
      return;
    }

    const allowedTypes = [
      "image/jpeg",
      "image/png",
      "image/webp",
    ];

    if (!allowedTypes.includes(file.type)) {
      setError("Please select a JPG, PNG or WEBP image.");
      setImage(null);
      setPreview("");
      event.target.value = "";
      return;
    }

    if (file.size > 10 * 1024 * 1024) {
      setError("Please select an image under 10 MB.");
      setImage(null);
      setPreview("");
      event.target.value = "";
      return;
    }

    setImage(file);
    setPreview(URL.createObjectURL(file));
  }

  function changeMst(value) {
    setMst(value);
    setResult(null);
    setOutfitAvailable(false);
    setShowRegions(false);
    setError("");
  }

  function changeUndertone(event) {
    setUndertone(event.target.value);
    setResult(null);
    setOutfitAvailable(false);
    setShowRegions(false);
    setError("");
  }

  async function analyze(event) {
    event.preventDefault();

    if (loading) return;

    if (!image) {
      setError("Please select a photograph.");
      return;
    }

    if (!mst && !modelAvailable) {
      setError("Please select your skin tone manually.");
      return;
    }

    setLoading(true);
    setError("");
    setResult(null);
    setOutfitAvailable(false);
    setShowRegions(false);

    const formData = new FormData();

    formData.append("image", image);
    formData.append("visualize", String(visualize));

    if (mst) {
      formData.append("mst", mst);
    }

    if (undertone) {
      formData.append("undertone", undertone);
    }

    try {
      const response = await fetch(`${API}/api/analyze`, {
        method: "POST",
        body: formData,
      });

      const data = await response.json();

      if (!response.ok) {
        throw new Error(
          typeof data.detail === "string"
            ? data.detail
            : "Analysis could not be completed."
        );
      }

      setResult(data);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }

  const selectedTone = result
    ? Number(result.skin_profile.skin_tone.replace("MST-", ""))
    : null;

  return (
    <main className="container">
      <nav className="navbar">
        <a className="logo" href="/">
          {BRAND.wordmark}
        </a>

        <span className="nav-description">
          {BRAND.productName} · Personal colour analysis
        </span>
      </nav>

      <header className="hero">
        <h1>{BRAND.tagline}</h1>

        <p>
          Create a personalized clothing colour palette
          based on your skin tone and undertone.
        </p>
      </header>

      <section className="workspace">
        <div className="photo-panel">
          {preview ? (
            <>
              <img
                src={showRegions && result?.visualization ? result.visualization : preview}
                alt={showRegions ? "Skin sampling regions highlighted in green" : "Your selected photograph"}
                className="photo-preview"
              />

              <span className="photo-label">
                {showRegions ? "Skin sampling regions" : "Selected photograph"}
              </span>
            </>
          ) : (
            <div className="placeholder">
              <div className="placeholder-icon">＋</div>

              <h3>Upload your photo</h3>

              <p>
                Use a clear photograph taken in natural,
                even lighting.
              </p>

              <small>JPG, PNG or WEBP · Maximum 10 MB</small>
            </div>
          )}
        </div>

        <form className="controls" onSubmit={analyze} aria-busy={loading}>
          <h2>Create your colour profile</h2>

          {!modelAvailable && (
            <p className="notice">
              Manual skin tone selection is available.
              Automatic classification is not enabled. Research models remain
              separate and their real-world accuracy is unverified.
            </p>
          )}

          <p className="photo-guidance">Use even lighting, face forward and avoid filters.</p>
          <div className="camera-actions">
            <button type="button" disabled={loading} onClick={() => setCamera(false)}>Upload Photo</button>
            <button type="button" disabled={loading} onClick={() => { setResult(null); setShowRegions(false); setCamera(true); }}>{image?.name === "selfie.jpg" ? "Retake" : "Take Selfie"}</button>
          </div>
          {camera && <CameraCapture onCancel={() => setCamera(false)} onCapture={(file) => {
            setImage(file); setPreview(URL.createObjectURL(file)); setResult(null); setShowRegions(false); setError(""); setCamera(false);
          }} />}
          <label className="visualization-option">
            <input type="checkbox" checked={visualize} disabled={loading} onChange={(event) => { setVisualize(event.target.checked); setResult(null); setShowRegions(false); }} />
            Show skin sampling regions after analysis (optional)
          </label>
          {result?.visualization && <button type="button" className="view-toggle" aria-pressed={showRegions} onClick={() => setShowRegions(!showRegions)}>{showRegions ? "Show original photograph" : "Show skin regions"}</button>}
          <div className="form-group">
            <label htmlFor="photo">
              Your photograph
            </label>

            <label
              htmlFor="photo"
              className={`upload-button ${
                loading ? "disabled" : ""
              }`}
            >
              <span>{image ? "Change photograph" : "Choose photograph"}</span>
              <span aria-hidden="true">＋</span>
            </label>

            <input
              id="photo"
              className="file-input"
              type="file"
              accept="image/jpeg,image/png,image/webp"
              onChange={selectImage}
              disabled={loading}
            />

            {image && (
              <small className="filename">
                {image.name}
              </small>
            )}
          </div>

          <SkinToneSelector
            value={mst}
            modelAvailable={modelAvailable}
            disabled={loading}
            onChange={changeMst}
          />

          <div className="form-group">
            <label htmlFor="undertone">Undertone</label>

            <select
              id="undertone"
              value={undertone}
              disabled={loading}
              onChange={changeUndertone}
            >
              <option value="">
                Experimental estimation
              </option>

              <option value="warm">Warm</option>
              <option value="cool">Cool</option>
              <option value="neutral">Neutral</option>
            </select>
          </div>

          <button
            className="analyze-button"
            type="submit"
            disabled={loading || camera}
            aria-busy={loading}
          >
            {loading ? "Analysing your photo..." : "Discover my colours"}
          </button>
          {loading && <p role="status">Analysing your photograph on the local server…</p>}

          <p className="privacy-note">
            Your photograph is processed by the local analysis
            server and is not intentionally retained after analysis.
          </p>

          {error && (
            <p className="error" role="alert">
              {error}
            </p>
          )}
        </form>
      </section>

      {result && (
        <section className="results">
          <div className="section-heading">
            <h2>Your skin profile</h2>

            <span className="mode-label">
              {result.mode === "manual_tone"
                ? "Manual profile"
                : "AI-estimated profile"}
            </span>
          </div>

          <div className="profile">
            <article className="profile-card">
              <div
                className="profile-swatch"
                style={{
                  backgroundColor:
                    SKIN_TONES[selectedTone - 1] || "#E7E3D9",
                }}
              />

              <div>
                <small>Reference skin tone</small>

                <h3>{result.skin_profile.skin_tone}</h3>

                <p>
                  {result.skin_profile.tone_source.replaceAll("_", " ")}
                </p>
              </div>
            </article>

            <article className="profile-card">
              <div
                className={`undertone-swatch ${
                  result.skin_profile.undertone.undertone
                }`}
              />

              <div>
                <small>Undertone</small>

                <h3 className="capitalize">
                  {result.skin_profile.undertone.undertone}
                </h3>

                <p>
                  {result.skin_profile.undertone.source.replaceAll("_", " ")}
                </p>
              </div>
            </article>
          </div>

          {result.skin_profile.undertone.requires_confirmation && (
            <p className="notice">
              This undertone estimate is experimental.
              Please confirm or change it manually.
            </p>
          )}

          <div className="palette-section">
            <h2>Your recommended colours</h2>

            <p>{result.recommendation.explanation}</p>

            <Palette
              key={`recommended-${result.skin_profile.skin_tone}-${result.recommendation.undertone}`}
              colours={result.recommendation.recommended}
            />
          </div>

          <div className="palette-section">
            <h2>Alternative colours</h2>

            <Palette
              key={`alternatives-${result.skin_profile.skin_tone}-${result.recommendation.undertone}`}
              colours={result.recommendation.alternatives}
            />
          </div>
          <PaletteDownload
            key={`${result.skin_profile.skin_tone}-${result.skin_profile.undertone.undertone}`}
            result={result}
          />
          <ShopColours palette={result.recommendation.recommended} api={API} />
          <OutfitSuggestions palette={result.recommendation.recommended} api={API} onAvailabilityChange={setOutfitAvailable} />
          <FeedbackForm result={result} outfitAvailable={outfitAvailable} api={API} />
          <p className="recommendation-note">
            {result.recommendation.note}
          </p>
        </section>
      )}

      <footer className="footer">
        <strong>{BRAND.wordmark}</strong>

        <span>{BRAND.productName} · Powered by {BRAND.technicalProject}</span>
      </footer>
    </main>
  );
}
