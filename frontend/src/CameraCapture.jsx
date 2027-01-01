import { useEffect, useRef, useState } from "react";
export default function CameraCapture({
  onCapture,
  onCancel
}) {
  const video = useRef(null);
  const stream = useRef(null);
  const [error, setError] = useState("");
  const [ready, setReady] = useState(false);
  const [capturing, setCapturing] = useState(false);
  const active = useRef(true);
  function stop() {
    stream.current?.getTracks().forEach(track => track.stop());
    stream.current = null;
  }
  useEffect(() => {
    active.current = true;
    let cancelled = false;
    async function start() {
      try {
        if (!navigator.mediaDevices?.getUserMedia) {
          throw new Error("Camera requires a supported browser on HTTPS or localhost. Please upload a photo.");
        }
        const media = await navigator.mediaDevices.getUserMedia({
          video: {
            facingMode: "user",
            width: {
              ideal: 1280
            },
            height: {
              ideal: 960
            }
          },
          audio: false
        });
        if (cancelled) {
          media.getTracks().forEach(track => track.stop());
          return;
        }
        stream.current = media;
        video.current.srcObject = media;
        await video.current.play();
      } catch (err) {
        stop();
        if (!cancelled) setError(err.name === "NotAllowedError" ? "Camera permission denied. Please allow camera access or upload a photo." : err.name === "NotFoundError" ? "No camera found. Please upload a photo." : "Unable to start camera. Please upload a photo. " + err.message);
      }
    }
    start();
    return () => {
      cancelled = true;
      active.current = false;
      stop();
    };
  }, []);
  function capture() {
    if (!ready || capturing) return;
    setCapturing(true);
    try {
      const canvas = document.createElement("canvas");
      canvas.width = video.current.videoWidth;
      canvas.height = video.current.videoHeight;
      canvas.getContext("2d").drawImage(video.current, 0, 0);
      stop();
      canvas.toBlob(blob => {
        if (!active.current) return;
        if (!blob) {
          setError("Capture failed. Cancel and try again or upload a photo.");
          setCapturing(false);
          return;
        }
        onCapture(new File([blob], "selfie.jpg", {
          type: "image/jpeg"
        }));
      }, "image/jpeg", 0.92);
    } catch {
      stop();
      setError("Capture failed. Cancel and try again or upload a photo.");
      setCapturing(false);
    }
  }
  return <section className="camera-capture" aria-label="Selfie camera">
    <div className="camera-viewfinder"><video ref={video} autoPlay muted playsInline onLoadedData={() => setReady(true)} aria-label="Live camera preview" /><div className="face-position-guide" aria-hidden="true"/><span className="camera-guide-label">Face forward · camera at eye level</span></div>
    {!ready && !error && <p role="status">Starting the camera. Your browser may ask for permission.</p>}
    {error && <p className="error" role="alert">{error}</p>}
    <div className="camera-actions">
      <button type="button" onClick={capture} disabled={!ready || capturing || !!error}>Capture</button>
      <button type="button" onClick={() => {
        stop();
        onCancel();
      }}>Cancel / Upload photo</button>
    </div>
  </section>;
}
