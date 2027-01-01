import { useEffect, useRef } from 'react';
import { Link } from 'react-router-dom';
import { ArrowUpRight, X, ArrowRight, Check } from 'lucide-react';
export function ButtonLink({
  children,
  to,
  secondary = false,
  ...props
}) {
  return <Link to={to} className={`button ${secondary ? 'button-secondary' : ''}`} {...props}>{children}<ArrowUpRight size={17} aria-hidden="true" /></Link>;
}
export function PageHeading({
  eyebrow,
  title,
  children
}) {
  return <header className="page-heading"><p className="eyebrow">{eyebrow}</p><h1>{title}</h1>{children && <p className="lede">{children}</p>}</header>;
}
export function EmptyProfile() {
  return <section className="empty-state"><span className="section-number">A palette of your own</span><h2>Your next chapter starts with colour.</h2><p>Create and confirm a colour profile to explore your palette, clothing matches and coordinated outfits.</p><ButtonLink to="/analysis">Discover my colours</ButtonLink><small>Your profile stays in this tab. Refreshing clears it.</small></section>;
}
export function ErrorState({
  message,
  retry
}) {
  return <div className="error-state" role="alert"><p>{message}</p>{retry && <button className="text-button" onClick={retry}>Try again <ArrowRight size={16} /></button>}</div>;
}
export function Skeletons() {
  return <div className="product-grid skeleton-grid" role="status" aria-label="Loading demonstration garments">{Array.from({
      length: 6
    }, (_, i) => <div className="skeleton" key={i}><div /><span /><span /></div>)}</div>;
}
export function Modal({
  title,
  children,
  onClose
}) {
  const ref = useRef(null);
  const close = useRef(onClose);
  useEffect(() => {
    close.current = onClose;
  }, [onClose]);
  useEffect(() => {
    const previous = document.activeElement;
    const original = document.body.style.overflow;
    document.body.style.overflow = 'hidden';
    ref.current.querySelector('button')?.focus();
    function key(event) {
      if (event.key === 'Escape') close.current();
      if (event.key === 'Tab') {
        const items = [...ref.current.querySelectorAll('button,a[href],input,select,[tabindex="0"]')];
        const first = items[0],
          last = items.at(-1);
        if (event.shiftKey && document.activeElement === first) {
          event.preventDefault();
          last.focus();
        } else if (!event.shiftKey && document.activeElement === last) {
          event.preventDefault();
          first.focus();
        }
      }
    }
    document.addEventListener('keydown', key);
    return () => {
      document.body.style.overflow = original;
      document.removeEventListener('keydown', key);
      previous?.focus();
    };
  }, []);
  return <div className="modal-backdrop" onClick={event => {
    if (event.target === event.currentTarget) onClose();
  }}><section className="modal" ref={ref} role="dialog" aria-modal="true" aria-labelledby="modal-title"><button className="icon-button modal-close" aria-label="Close details" onClick={onClose}><X /></button><h2 id="modal-title">{title}</h2>{children}</section></div>;
}

export function Button({ children, secondary = false, className = '', type = 'button', ...props }) {
  return <button type={type} className={`button ${secondary ? 'button-secondary' : ''} ${className}`} {...props}>{children}</button>;
}
export function SelectField({ label, children, ...props }) {
  return <label className="field-label">{label}<select {...props}>{children}</select></label>;
}
export function StepIndicator({ steps, current }) {
  return <ol className="step-indicator" aria-label="Analysis steps">{steps.map((label,index) => <li key={label} aria-current={current === index+1 ? 'step' : undefined} className={current === index+1 ? 'current' : current > index+1 ? 'complete' : ''}><span>{current > index+1 ? <Check size={14}/> : index+1}</span>{label}</li>)}</ol>;
}
export function Toast({ message }) {
  return <p className="toast" role="status" aria-live="polite">{message}</p>;
}
