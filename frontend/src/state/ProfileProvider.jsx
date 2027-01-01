import { useState } from 'react';
import { ProfileContext } from './ProfileContext';
const defaults = {
  occasion: 'any',
  style: 'any',
  max_budget: '',
  gender: '',
  tops: '',
  bottoms: '',
  dresses: '',
  outerwear: '',
  accessories: '',
  footwear: ''
};
export default function ProfileProvider({
  children
}) {
  const [result, setResult] = useState(null);
  const [outfitPreferences, updatePreferences] = useState(defaults);
  const [outfitState, setOutfitState] = useState(null);
  const [outfitAvailable, setOutfitAvailable] = useState(false);
  function confirm(profile) {
    // Deliberately omit photograph, visualization and numerical image features.
    setResult({
      success: true,
      mode: profile.mode,
      skin_profile: {
        skin_tone: profile.skin_profile.skin_tone,
        tone_source: profile.skin_profile.tone_source, model_version: profile.skin_profile.model_version, prediction_kind: profile.skin_profile.prediction_kind, uncertainty_note: profile.skin_profile.uncertainty_note,
        undertone: {
          undertone: profile.skin_profile.undertone.undertone,
          source: profile.skin_profile.undertone.source,
          requires_confirmation: profile.skin_profile.undertone.requires_confirmation
        }
      },
      recommendation: profile.recommendation
    });
    setOutfitState(null);
    setOutfitAvailable(false);
  }
  function setOutfitPreferences(next) {
    updatePreferences(next);
    setOutfitState(null);
    setOutfitAvailable(false);
  }
  function clear() {
    setResult(null);
    updatePreferences(defaults);
    setOutfitState(null);
    setOutfitAvailable(false);
  }
  return <ProfileContext.Provider value={{
    result,
    confirm,
    clear,
    outfitPreferences,
    setOutfitPreferences,
    outfitState,
    setOutfitState,
    outfitAvailable,
    setOutfitAvailable
  }}>{children}</ProfileContext.Provider>;
}
