export const API = 'http://127.0.0.1:8000';
export async function analyzePhoto({
  image,
  mst,
  undertone,
  visualize,
  signal,
  mode = 'manual'
}) {
  const body = new FormData();
  body.append('image', image);
  body.append('visualize', String(visualize));
  body.append('analysis_mode', mode);
  if (mst) body.append('mst', mst);
  if (undertone) body.append('undertone', undertone);
  let response;
  try {
    response = await fetch(`${API}/api/analyze`, {
      method: 'POST',
      body,
      signal
    });
  } catch (error) {
    if (error.name === 'AbortError') throw error;
    throw new Error('The local analysis server is unavailable. Start the backend and try again.', { cause: error });
  }
  let data;
  try {
    data = await response.json();
  } catch {
    throw new Error('The server returned an unexpected response. Please retry.');
  }
  if (!response.ok) {
    const error = new Error(typeof data.detail === 'string' ? data.detail : 'Please check your photograph and try again.');
    error.status = response.status;
    throw error;
  }
  return data;
}

export async function getModelStatus(signal) {
  let response;
  try { response = await fetch(`${API}/api/health`, { signal }); }
  catch(error) { if(error.name==='AbortError')throw error; throw new Error('Could not check the local model. Start the backend or use manual selection.',{cause:error}); }
  if (!response.ok) throw new Error('Could not check the local model. Manual selection remains available.');
  return response.json();
}
export async function confirmProfile(body, signal) {
  let response;
  try { response = await fetch(`${API}/api/profile/confirm`, { method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body),signal }); }
  catch(error) { if(error.name==='AbortError')throw error; throw new Error('The local server is unavailable. Start the backend and retry confirmation.',{cause:error}); }
  let data;
  try { data = await response.json(); } catch { throw new Error('The server returned an unexpected response. Retry confirmation.'); }
  if (!response.ok) throw new Error(typeof data.detail==='string'?data.detail:'Profile could not be confirmed. Please retry.');
  return data;
}
