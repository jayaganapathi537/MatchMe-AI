import { useState } from 'react';
import { ArrowUpRight } from 'lucide-react';
import { Link } from 'react-router-dom';
import { ButtonLink } from '../components/UI';
import { EDITORIAL_PHOTOS as photos } from '../components/editorialPhotos';
import './Home.css';

function EditorialImage({ photo, priority = false }) {
  const [failed, setFailed] = useState(false);
  return <>
    <img src={photo.src} alt={photo.alt} style={{ objectPosition: photo.position, visibility: failed ? 'hidden' : undefined }} loading={priority ? 'eager' : 'lazy'} fetchPriority={priority ? 'high' : 'auto'} decoding="async" referrerPolicy="no-referrer" onError={() => setFailed(true)} />
    {failed && <span className="image-unavailable">Editorial photograph unavailable</span>}
  </>;
}

const destinations = [
  { to: '/analysis', title: 'Colour Analysis', text: 'Find your starting palette.', photo: photos.portrait },
  { to: '/discover', title: 'Discover Clothing', text: 'Explore your colours in clothing.', photo: photos.wardrobe },
  { to: '/outfits', title: 'Outfit Studio', text: 'Put your palette into practice.', photo: photos.studio },
];

export default function Home() {
  return <div className="home-refined">
    <section className="editorial-hero" aria-labelledby="home-title">
      <div className="hero-copy">
        <h1 id="home-title">Discover the colours that <em>complement you.</em></h1>
        <p className="lede">A personal palette. A more considered wardrobe. Explore the shades and combinations that feel like you.</p>
        <div className="hero-actions"><ButtonLink to="/analysis">Discover My Colours</ButtonLink><Link className="text-button" to="/palette">View my palette <ArrowUpRight size={16} aria-hidden="true" /></Link></div>
        <div className="hero-colour-note">
          <div aria-label="Illustrative colours, not a personal analysis">{['#243D32', '#B08B6E', '#E2CFAD', '#87917B', '#C68E80'].map(hex => <span key={hex} style={{ background: hex }} />)}</div>
          <p>Your profile is always yours to confirm or correct.</p>
        </div>
      </div>
      <figure className="hero-image"><EditorialImage photo={photos.hero} priority /></figure>
    </section>

    <section className="home-explore" aria-labelledby="explore-title">
      <div className="home-section-heading"><h2 id="explore-title">Make room for<br /><em>your own expression.</em></h2><Link className="text-button" to="/analysis">Start with colour analysis <ArrowUpRight size={16} aria-hidden="true" /></Link></div>
      <div className="home-feature-grid">{destinations.map(item => <Link className="home-feature" to={item.to} key={item.to}>
        <figure><EditorialImage photo={item.photo} /></figure>
        <div><h3>{item.title}</h3><ArrowUpRight size={21} aria-hidden="true" /><p>{item.text}</p></div>
      </Link>)}</div>
      <p className="home-demo-note">Clothing and outfit results use fictional demonstration garments and prices. Nothing is offered for purchase.</p>
    </section>
  </div>;
}
