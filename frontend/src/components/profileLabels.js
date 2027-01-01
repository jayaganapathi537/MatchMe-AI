export function sourceLabel(source) {
  return source === 'model_prediction' ? 'Experimental AI estimate, user confirmed' : source === 'user_corrected' ? 'User-corrected value' : source === 'experimental_image_heuristic' ? 'Experimental image suggestion, user confirmed' : 'Selected by you';
}
