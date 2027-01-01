import { useRef, useState } from 'react';
const sourceLabel = source => source === 'user_corrected' ? 'user-corrected' : source === 'user_selected' ? 'manual' : source === 'model_prediction' ? 'model-predicted' : 'experimental';
export default function FeedbackForm({
  result,
  outfitAvailable,
  api
}) {
  const [values, setValues] = useState({
    helpful: '',
    skin_profile_rating: '',
    palette_rating: '',
    outfit_rating: '',
    reported_skin_tone: '',
    reported_undertone: '',
    comments: '',
    consent: false
  });
  const [state, setState] = useState({});
  const submission = useRef(null);
  const submissionId = useRef(null);
  const inFlight = useRef(false);
  const profile = result.skin_profile;
  function change(event) {
    setValues({
      ...values,
      [event.target.name]: event.target.type === 'checkbox' ? event.target.checked : event.target.value
    });
    submission.current = null;
    setState({});
  }
  async function submit(event) {
    event.preventDefault();
    if (inFlight.current || state.receipt) return;
    if (!values.consent || values.helpful === '' || !values.skin_profile_rating || !values.palette_rating) {
      setState({
        error: 'Please answer the required questions and explicitly consent before submitting.'
      });
      return;
    }
    if (!submission.current) {
      submissionId.current ??= crypto.randomUUID();
      const body = {
        submission_id: submissionId.current,
        consent: true,
        helpful: values.helpful === 'yes',
        skin_profile_rating: Number(values.skin_profile_rating),
        palette_rating: Number(values.palette_rating),
        skin_tone: profile.skin_tone,
        tone_source: sourceLabel(profile.tone_source),
        undertone: profile.undertone.undertone,
        undertone_source: sourceLabel(profile.undertone.source)
      };
      for (const key of ['reported_skin_tone', 'reported_undertone', 'comments']) if (values[key]) body[key] = values[key];
      if (outfitAvailable && values.outfit_rating) body.outfit_rating = Number(values.outfit_rating);
      if (profile.model_version) body.model_version = profile.model_version;
      submission.current = body;
    }
    inFlight.current = true;
    setState({
      loading: true
    });
    try {
      const response = await fetch(`${api}/api/feedback`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json'
        },
        body: JSON.stringify(submission.current)
      });
      if (!response.ok) throw new Error('Feedback could not be saved. Please retry.');
      const receipt = await response.json();
      setState({
        receipt
      });
    } catch (error) {
      setState({
        error: error.message
      });
    } finally {
      inFlight.current = false;
    }
  }
  function rating(name, label, required = true) {
    return <label>{label}<select name={name} value={values[name]} onChange={change} required={required}><option value="">{required ? 'Choose a rating' : 'Skip'}</option>{[1, 2, 3, 4, 5].map(n => <option key={n} value={n}>{n} / 5</option>)}</select></label>;
  }
  return <section className="shop-colours" aria-labelledby="feedback-heading">
    <h2 id="feedback-heading">Share optional feedback</h2>
    <p>Help evaluate this academic prototype. Feedback stays on this local server. Do not enter names, contact details or other identifying information in comments. Free text means feedback cannot be guaranteed anonymous.</p>
    <p>Skin tone: {profile.skin_tone} ({sourceLabel(profile.tone_source)}). Undertone: {profile.undertone.undertone} ({sourceLabel(profile.undertone.source)}). Manual selections are not successful ML predictions.</p>
    {state.receipt ? <p role="status">Feedback saved. Keep reference <strong>{state.receipt.reference_id}</strong> to request local deletion.</p> : <form onSubmit={submit} aria-busy={!!state.loading}>
      <fieldset className="product-filters" disabled={state.loading}><legend>Optional evaluation · ratings 1 (lowest) to 5 (highest)</legend>
        <label>Was the analysis helpful? (required)<select name="helpful" value={values.helpful} onChange={change} required><option value="">Choose</option><option value="yes">Yes</option><option value="no">No</option></select></label>
        {rating('skin_profile_rating', 'Skin profile satisfaction (required)')}
        {rating('palette_rating', 'Colour palette usefulness (required)')}
        {outfitAvailable && rating('outfit_rating', 'Outfit usefulness (optional)', false)}
        <label>Your reported skin tone (optional)<select name="reported_skin_tone" value={values.reported_skin_tone} onChange={change}><option value="">Skip</option>{Array.from({
              length: 10
            }, (_, i) => `MST-${i + 1}`).map(tone => <option key={tone}>{tone}</option>)}</select></label>
        <label>Your reported undertone (optional)<select name="reported_undertone" value={values.reported_undertone} onChange={change}><option value="">Skip</option>{['warm', 'cool', 'neutral', 'not sure'].map(tone => <option key={tone}>{tone}</option>)}</select></label>
        <label className="feedback-comments">Comments (optional, no identifying information)<textarea name="comments" maxLength={500} value={values.comments} onChange={change} /><small>{values.comments.length}/500 characters</small></label>
        <label className="feedback-consent"><input type="checkbox" name="consent" checked={values.consent} onChange={change} required />I consent to local storage of these profile values, sources, ratings and optional comments/corrections for academic product evaluation. No photograph is included.</label>
      </fieldset>
      <button className="download-button" type="submit" disabled={state.loading || !values.consent}>{state.loading ? 'Saving feedback…' : state.error ? 'Retry Feedback' : 'Submit Feedback'}</button>
      {state.loading && <p role="status">Saving your optional feedback locally…</p>}
      {state.error && <p className="error" role="alert">{state.error}</p>}
    </form>}
  </section>;
}
