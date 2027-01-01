import { useEffect, useLayoutEffect, useRef } from 'react';
import { useProfile } from './state/ProfileContext';
import GarmentVisual from './components/GarmentVisual';
const money = value => new Intl.NumberFormat('en-IN', {
  style: 'currency',
  currency: 'INR',
  maximumFractionDigits: 2
}).format(value);
export default function OutfitSuggestions({
  palette,
  api,
  onAvailabilityChange
}) {
  const {
    outfitPreferences: preferences,
    setOutfitPreferences: setPreferences,
    outfitState: state,
    setOutfitState: setState
  } = useProfile();
  const request = useRef(null);
  const key = JSON.stringify({
    palette,
    preferences
  });
  useLayoutEffect(() => () => {
    request.current?.abort();
    setState(previous => previous?.loading ? null : previous);
  }, [key, setState]);
  function change(event) {
    request.current?.abort();
    setPreferences({
      ...preferences,
      [event.target.name]: event.target.value
    });
    setState(null);
  }
  async function generate(event) {
    event.preventDefault();
    request.current?.abort();
    const controller = new AbortController();
    request.current = controller;
    setState({
      key,
      loading: true
    });
    const sizes = Object.fromEntries(['tops', 'bottoms', 'dresses', 'outerwear', 'accessories', 'footwear'].filter(category => preferences[category]).map(category => [category, preferences[category]]));
    const body = {
      palette,
      occasion: preferences.occasion,
      style: preferences.style,
      sizes
    };
    if (preferences.gender) body.gender = preferences.gender;
    if (preferences.max_budget !== '') body.max_budget = Number(preferences.max_budget);
    try {
      const response = await fetch(`${api}/api/products/outfits`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json'
        },
        body: JSON.stringify(body),
        signal: controller.signal
      });
      if (!response.ok) throw new Error('Unable to generate outfits. Check your preferences and try again.');
      const data = await response.json();
      if (!controller.signal.aborted) setState({
        key,
        loading: false,
        data
      });
    } catch (error) {
      if (!controller.signal.aborted) setState({
        key,
        loading: false,
        error: error.message
      });
    }
  }
  const current = state?.key === key ? state : null;
  const available = !!current?.data?.outfits?.length;
  useEffect(() => {
    onAvailabilityChange?.(available);
  }, [available, onAvailabilityChange]);
  return <section className="shop-colours" aria-labelledby="outfit-heading">
    <h2 id="outfit-heading">Outfit Ideas</h2>
    <p>Fictional demonstration garments and sample prices only. No items are available for purchase. Scores are styling heuristics, not scientifically validated suitability measurements.</p>
    <form onSubmit={generate}>
      <fieldset className="product-filters"><legend>Your outfit preferences</legend>
        <label>Occasion<select name="occasion" value={preferences.occasion} onChange={change}>{['any', 'casual', 'formal', 'work', 'festive'].map(value => <option key={value}>{value}</option>)}</select></label>
        <label>Style<select name="style" value={preferences.style} onChange={change}>{['any', 'classic', 'bold', 'muted'].map(value => <option key={value}>{value}</option>)}</select></label>
        <label>Maximum total budget (INR)<input type="number" name="max_budget" min="0" step="any" placeholder="No limit" value={preferences.max_budget} onChange={change} /></label>
        <label>Gender preference<select name="gender" value={preferences.gender} onChange={change}><option value="">Any</option>{['women', 'men', 'unisex'].map(value => <option key={value}>{value}</option>)}</select></label>
        {['tops', 'bottoms', 'dresses', 'outerwear', 'accessories'].map(category => <label key={category}>Size: {category}<input name={category} maxLength={30} placeholder={category === 'footwear' ? 'Optional, e.g. 38' : 'Optional, e.g. M or One size'} value={preferences[category]} onChange={change} /></label>)}
      </fieldset>
      <button className="download-button" type="submit" disabled={current?.loading}>{current?.loading ? 'Generating…' : current?.error ? 'Retry generating outfits' : current?.data?.outfits?.length ? 'Regenerate Outfits' : 'Generate Outfits'}</button>
    </form>
    <div aria-live="polite" aria-busy={!!current?.loading}>
      {current?.loading && <p role="status">Coordinating demonstration garments…</p>}
      {current?.error && <p className="error" role="alert">{current.error}</p>}
      {current?.data && <><p>{current.data.message}</p><div className="outfit-grid">{current.data.outfits.map(outfit => <article className="outfit-card" key={outfit.products.map(item => item.product_id).join('-')}>
        <small>FICTIONAL DEMONSTRATION OUTFIT</small><h3>{outfit.name}</h3>
        <ul>{outfit.products.map(item => <li key={item.product_id}><GarmentVisual product={item} /><div><strong>{item.name}</strong><br />{item.category} · {item.primary_colour_hex}<br />Sample price: {money(item.price)}</div></li>)}</ul>
        <strong>Sample total: {money(outfit.total_price)}</strong>
        <p>Primary colour: {outfit.primary_colour.hex}<br />Occasion: {outfit.occasion} · Style: {outfit.style}<br />Heuristic match score: {outfit.heuristic_match_score.toFixed(1)}/100</p>
        <p>{outfit.colour_harmony_explanation}</p>
      </article>)}</div></>}
    </div>
  </section>;
}
