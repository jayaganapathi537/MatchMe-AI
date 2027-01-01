import { Link } from 'react-router-dom';
import { Toast } from './UI';
import { useState } from 'react';
import { Copy, Check } from 'lucide-react';
export default function ColourSwatches({
  colours,
  compact = false
}) {
  const [message, setMessage] = useState('');
  const [copied, setCopied] = useState('');
  async function copy(hex) {
    try {
      await navigator.clipboard.writeText(hex);
      setCopied(hex);
      setMessage(`${hex} copied`);
    } catch {
      setMessage('Copy unavailable. Select the HEX code below the swatch.');
    }
  }
  return <><div className={`colour-report ${compact ? 'compact' : ''}`}>{colours.map(colour => <article key={colour.hex}><button className="large-swatch" style={{
          background: colour.hex
        }} onClick={() => copy(colour.hex)} aria-label={`Copy ${colour.name} ${colour.hex}`}><span>{copied === colour.hex ? <Check size={17} /> : <Copy size={17} />}</span></button><div className="swatch-caption"><strong>{colour.name}</strong><code>{colour.hex}</code><Link className="swatch-discover" to={`/discover?colour=${encodeURIComponent(colour.hex)}`}>Explore clothing</Link></div></article>)}</div><Toast message={message}/></>;
}
