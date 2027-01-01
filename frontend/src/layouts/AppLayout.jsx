import { useEffect, useRef, useState } from 'react';
import { Link, NavLink, Outlet, useLocation } from 'react-router-dom';
import { Menu, X, UserRound, ArrowUpRight } from 'lucide-react';
import { BRAND } from '../brand';
import { EDITORIAL_PHOTOS } from '../components/editorialPhotos';
const links = [['/analysis', 'Colour analysis'], ['/palette', 'My palette'], ['/discover', 'Discover'], ['/outfits', 'Outfit studio']];
export default function AppLayout() {
  const [open, setOpen] = useState(false);
  const menu = useRef(null);
  const location = useLocation();
  useEffect(() => {
    window.scrollTo(0, 0);
    document.querySelector('#main-content')?.focus({
      preventScroll: true
    });
    const title = links.find(([url]) => url === location.pathname)?.[1] || ({ '/profile': 'My profile', '/about': 'About' }[location.pathname]) || 'Page not found';
    document.title = location.pathname === '/' ? 'Match Me! — Your colours. Your style. Your match.' : `${title} · Match Me!`;
  }, [location.pathname]);
  useEffect(() => { const closeOnHistory = () => setOpen(false); window.addEventListener('popstate', closeOnHistory); return () => window.removeEventListener('popstate', closeOnHistory); }, []);
  useEffect(() => {
    if (!open) return;
    const close = e => {
      if (e.key === 'Escape') {
        setOpen(false);
        menu.current?.focus();
      }
    };
    document.addEventListener('keydown', close);
    return () => document.removeEventListener('keydown', close);
  }, [open]);
  return <><a className="skip-link" href="#main-content">Skip to content</a><header className="site-header"><Link className="wordmark" to="/" onClick={() => setOpen(false)}>{BRAND.wordmark}</Link><nav className="desktop-nav" aria-label="Main navigation">{links.map(([to, name]) => <NavLink key={to} to={to}>{name}</NavLink>)}</nav><div className="nav-end"><NavLink to="/about" className="about-nav">About</NavLink><NavLink to="/profile" className="profile-link" aria-label="My profile"><UserRound size={19} /><span>My profile</span></NavLink><button ref={menu} className="icon-button menu-toggle" aria-label={open ? 'Close navigation' : 'Open navigation'} aria-expanded={open} aria-controls="mobile-navigation" onClick={() => setOpen(!open)}>{open ? <X /> : <Menu />}</button></div>{open && <nav id="mobile-navigation" className="mobile-nav" aria-label="Mobile navigation">{[...links, ['/profile', 'My profile'], ['/about', 'About']].map(([to, name]) => <NavLink key={to} to={to} onClick={() => setOpen(false)}>{name}<ArrowUpRight size={18} /></NavLink>)}</nav>}</header><main id="main-content" tabIndex={-1} key={location.pathname}><Outlet /></main><footer className={`site-footer ${['/','/about'].includes(location.pathname)?'':'task-footer'}`}>
    <div className="footer-top">
      <div className="footer-brand"><Link className="wordmark" to="/">{BRAND.wordmark}</Link><p>Your colours. Your style. Your match.</p></div>
      <nav aria-label="Footer explore"><h2>Explore</h2><Link to="/analysis">Colour Analysis</Link><Link to="/palette">My Palette</Link><Link to="/discover">Discover Clothing</Link><Link to="/outfits">Outfit Studio</Link></nav>
      <nav aria-label="Footer information"><h2>Good to know</h2><Link to="/about">Methodology &amp; evaluation</Link><Link to="/about">Privacy &amp; data handling</Link><Link to="/profile">My profile &amp; preferences</Link><Link to="/about">About the academic project</Link></nav>
    </div>
    <div className="footer-bottom"><p>Skin AI · Non-commercial academic prototype.<br/>Optional experimental AI requires local configuration and user choice. Independent human-labelled accuracy remains unverified.</p><p>Fictional catalogue and demonstration prices.<br/>No live shopping or product availability.</p></div>
    <details className="footer-credits"><summary>Editorial photography &amp; credits</summary><p>Public stock imagery from <a href="https://www.pexels.com/license/" target="_blank" rel="noreferrer">Pexels</a>. Editorial use only; no endorsement or analysis result is implied. Images load externally; user photographs are processed only by the local analysis server.</p><ul>{Object.values(EDITORIAL_PHOTOS).map(photo=><li key={photo.source}><a href={photo.source} target="_blank" rel="noreferrer">{photo.author} — {photo.alt}</a></li>)}</ul></details>
  </footer></>;
}
