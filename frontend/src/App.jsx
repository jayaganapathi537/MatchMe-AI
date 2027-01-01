import { BrowserRouter, Route, Routes } from 'react-router-dom';
import './App.css';
import ProfileProvider from './state/ProfileProvider';
import AppLayout from './layouts/AppLayout';
import Home from './pages/Home';
import Analysis from './pages/Analysis';
import { PalettePage, DiscoverPage, OutfitsPage, ProfilePage, AboutPage, NotFound } from './pages/Pages';
export default function App() {
  return <BrowserRouter><ProfileProvider><Routes><Route element={<AppLayout />}><Route index element={<Home />} /><Route path="analysis" element={<Analysis />} /><Route path="palette" element={<PalettePage />} /><Route path="discover" element={<DiscoverPage />} /><Route path="outfits" element={<OutfitsPage />} /><Route path="profile" element={<ProfilePage />} /><Route path="about" element={<AboutPage />} /><Route path="*" element={<NotFound />} /></Route></Routes></ProfileProvider></BrowserRouter>;
}
