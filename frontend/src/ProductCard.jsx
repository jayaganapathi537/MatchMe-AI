export default function ProductCard({ product }) {
  return <article className="product-card">
    <div className="product-placeholder" style={{ backgroundColor: product.primary_colour_hex }} role="img" aria-label={`${product.name} colour placeholder ${product.primary_colour_hex}`}><span>Colour placeholder</span></div>
    <div className="product-details">
      <small>DEMONSTRATION · {product.category}</small>
      <h3>{product.name}</h3>
      <strong>Sample price: {new Intl.NumberFormat('en-IN', { style: 'currency', currency: 'INR', maximumFractionDigits: 0 }).format(product.price)}</strong>
      <p>{product.primary_colour_hex} · {product.gender}<br />Sample sizes: {product.available_sizes.join(', ')}</p>
      <p className="product-match"><span className="match-dot" style={{ backgroundColor: product.matched_palette_colour.hex }} />{product.matched_palette_colour.name} {product.matched_palette_colour.hex}<br />{product.match_quality} colour match · ΔE {product.delta_e.toFixed(2)}</p>
      <small>{product.style_tags.join(' · ')}</small>
    </div>
  </article>;
}
