import { useState } from "react";
import { BRAND } from "./brand";

export default function PaletteDownload({ result }) {
  const [status, setStatus] = useState("");
  const [exporting, setExporting] = useState(false);

  function downloadPalette() {
    if (exporting) return;
    setStatus("");
    setExporting(true);

    try {
      const canvas = document.createElement("canvas");

      canvas.width = 1080;
      canvas.height = 1350;

      const ctx = canvas.getContext("2d");

      if (!ctx) {
        throw new Error("Canvas is unavailable.");
      }

      const profile = result.skin_profile;
      const recommendation = result.recommendation;

      const undertone = profile.undertone.undertone;
      const formattedUndertone =
        undertone.charAt(0).toUpperCase() + undertone.slice(1);

      // Background
      ctx.fillStyle = BRAND.colours.background;
      ctx.fillRect(0, 0, 1080, 1350);

      // Brand
      ctx.fillStyle = BRAND.colours.text;
      ctx.font = "bold 42px Georgia";
      ctx.fillStyle = BRAND.colours.primary;
      ctx.fillText(BRAND.wordmark, 60, 90);

      ctx.font = "18px Arial";
      ctx.textAlign = "right";
      ctx.fillStyle = "#62665B";
      ctx.fillText("PERSONAL COLOUR PALETTE", 1020, 85);

      ctx.textAlign = "left";

      // Divider
      ctx.strokeStyle = "#D8D4CB";
      ctx.beginPath();
      ctx.moveTo(60, 120);
      ctx.lineTo(1020, 120);
      ctx.stroke();

      // Main heading
      ctx.fillStyle = BRAND.colours.text;
      ctx.font = "72px Georgia";
      ctx.fillText("Your colours.", 60, 220);

      // Skin profile
      ctx.font = "28px Arial";
      ctx.fillText(
        `Skin tone: ${profile.skin_tone} · Undertone: ${formattedUndertone}`,
        60,
        290
      );

      ctx.font = "21px Arial";
      ctx.fillStyle = "#62665B";

      const source =
        profile.tone_source === "user_selected"
          ? "Skin tone: manually selected"
          : "Skin tone: model estimated";

      ctx.fillText(source, 60, 325);

      ctx.fillText(
        profile.undertone.source === "user_selected"
          ? "Undertone: manually selected"
          : "Undertone: experimental estimate",
        60,
        355
      );

      // Recommended palette heading
      ctx.fillStyle = BRAND.colours.text;
      ctx.font = "30px Georgia";
      ctx.fillText("Recommended colours", 60, 415);

      // Recommended colour grid
      recommendation.recommended
        .slice(0, 6)
        .forEach((colour, index) => {
          const column = index % 3;
          const row = Math.floor(index / 3);

          const x = 60 + column * 330;
          const y = 450 + row * 265;

          ctx.fillStyle = colour.hex;
          ctx.fillRect(x, y, 300, 185);

          ctx.fillStyle = BRAND.colours.text;
          ctx.font = "bold 23px Arial";
          ctx.fillText(colour.name, x, y + 222, 300);

          ctx.fillStyle = "#62665B";
          ctx.font = "19px monospace";
          ctx.fillText(colour.hex, x, y + 249);
        });

      // Alternative colours
      ctx.fillStyle = BRAND.colours.text;
      ctx.font = "30px Georgia";
      ctx.fillText("Alternative colours", 60, 1010);

      recommendation.alternatives
        .slice(0, 2)
        .forEach((colour, index) => {
          const x = 60 + index * 495;
          const y = 1040;

          ctx.fillStyle = colour.hex;
          ctx.fillRect(x, y, 465, 110);

          ctx.fillStyle = BRAND.colours.text;
          ctx.font = "bold 23px Arial";
          ctx.fillText(colour.name, x, y + 145, 465);

          ctx.fillStyle = "#62665B";
          ctx.font = "19px monospace";
          ctx.fillText(colour.hex, x, y + 173);
        });

      // Footer
      ctx.strokeStyle = "#D8D4CB";
      ctx.beginPath();
      ctx.moveTo(60, 1250);
      ctx.lineTo(1020, 1250);
      ctx.stroke();

      ctx.fillStyle = "#62665B";
      ctx.font = "20px Arial";

      ctx.fillText(
        BRAND.tagline,
        60,
        1300
      );

      // Export PNG
      canvas.toBlob((blob) => {
        setExporting(false);
        if (!blob) {
          setStatus("Unable to export the palette.");
          return;
        }

        const url = URL.createObjectURL(blob);
        const link = document.createElement("a");

        link.href = url;
        link.download =
          `${BRAND.downloadPrefix}-${profile.skin_tone}-${undertone}.png`;

        document.body.appendChild(link);
        link.click();
        link.remove();

        setTimeout(() => {
          URL.revokeObjectURL(url);
        }, 1000);

        setStatus("Palette download started.");
      }, "image/png");
    } catch {
      setExporting(false);
      setStatus("Unable to export the palette. Please try again.");
    }
  }

  return (
    <div className="download-section">
      <div>
        <h3>Take your colours with you.</h3>
        <p>Save a 1080 × 1350 PNG with colour names and HEX codes. Your photograph is not included.</p>
      </div>

      <button
        type="button"
        className="download-button"
        onClick={downloadPalette}
        disabled={exporting}
        aria-busy={exporting}
      >
        {exporting ? "Preparing PNG…" : "Download palette PNG"}
      </button>

      {status && (
        <small className="download-status" role="status">
          {status}
        </small>
      )}
    </div>
  );
}