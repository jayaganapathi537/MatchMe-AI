import { useState } from 'react';
import { ArrowUpRight } from 'lucide-react';
import GarmentVisual from './components/GarmentVisual';
import { Modal } from './components/UI';
const money = value => new Intl.NumberFormat('en-IN', {
  style: 'currency',
  currency: 'INR',
  maximumFractionDigits: 0
}).format(value);
export default function ProductCard({
  product
}) {
  const [open, setOpen] = useState(false);
  return <article className="product-card"><button className="product-open" onClick={() => setOpen(true)} aria-label={`View details for ${product.name}`}><GarmentVisual product={product} /><span className="product-open-icon"><ArrowUpRight size={18} /></span></button><div className="product-details"><small>{product.category} · Fictional catalogue</small><div className="product-title"><h3>{product.name}</h3><strong>{money(product.price)}</strong></div><p className="product-match"><span className="match-dot" style={{
          background: product.matched_palette_colour.hex
        }} />{product.matched_palette_colour.name} · {product.match_quality} match</p><code>{product.primary_colour_hex}</code></div>{open && <Modal title={product.name} onClose={() => setOpen(false)}><GarmentVisual product={product} /><p>Fictional demonstration garment · sample price {money(product.price)}. Not available for purchase.</p><p>{product.category} · {product.gender}<br />Sample sizes: {product.available_sizes.join(', ')}</p><p>Colour {product.primary_colour_hex}<br />Matched to {product.matched_palette_colour.name} ({product.matched_palette_colour.hex}) · {product.match_quality} · ΔE {product.delta_e.toFixed(2)}</p><p>{product.style_tags.join(' · ')}</p></Modal>}</article>;
}
