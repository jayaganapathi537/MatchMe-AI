import { useEffect, useState } from 'react';
import ProductFilters from './ProductFilters';
import ProductGrid from './ProductGrid';
import { Skeletons, Modal } from './components/UI';
export default function ShopColours({
  palette,
  api
}) {
  const [filters, setFilters] = useState({
    category: '',
    max_price: '',
    size: '',
    style: '',
    gender: ''
  });
  const [state, setState] = useState({
    loading: true,
    products: [],
    error: ''
  });
  const [retry, setRetry] = useState(0);
  const [filtersOpen,setFiltersOpen]=useState(false);
  const [sort, setSort] = useState('match');
  // The request key prevents stale products being shown while a new request starts.
  const requestKey = JSON.stringify({
    palette,
    filters,
    retry
  });
  useEffect(() => {
    const controller = new AbortController();
    const options = Object.fromEntries(Object.entries(filters).filter(([, value]) => value !== ''));
    if (options.max_price !== undefined) options.max_price = Number(options.max_price);
    async function match() {
      try {
        const response = await fetch(`${api}/api/products/match`, {
          method: 'POST',
          headers: {
            'Content-Type': 'application/json'
          },
          signal: controller.signal,
          body: JSON.stringify({
            palette,
            ...options
          })
        });
        if (!response.ok) throw new Error('Unable to load demonstration matches. Check your filters and try again.');
        const data = await response.json();
        if (!controller.signal.aborted) setState({
          key: requestKey,
          loading: false,
          products: data.products,
          error: ''
        });
      } catch (error) {
        if (!controller.signal.aborted) setState({
          key: requestKey,
          loading: false,
          products: [],
          error: error.message
        });
      }
    }
    match();
    return () => controller.abort();
  }, [api, palette, filters, retry, requestKey]);
  const pending = state.key !== requestKey || state.loading;
  const sorted = [...state.products].sort((a, b) => sort === 'low' ? a.price - b.price : sort === 'high' ? b.price - a.price : sort === 'name' ? a.name.localeCompare(b.name) : a.delta_e - b.delta_e);
  return <section className="shop-colours" aria-labelledby="shop-heading">
    <h2 id="shop-heading">Shop Your Colours</h2>
    <p>Explore fictional demonstration garments and sample INR prices. These items are not available for purchase. Swatches are labelled colour placeholders.</p>
    <p className="catalogue-note">Matches use your recommended palette. Colour-distance thresholds are provisional design choices, not validated fashion suitability measurements.</p>
    <div className="desktop-filters"><ProductFilters value={filters} onChange={setFilters} /></div><button className="button button-secondary filter-toggle" onClick={()=>setFiltersOpen(true)}>Refine filters</button>{filtersOpen&&<Modal title="Refine clothing" onClose={()=>setFiltersOpen(false)}><ProductFilters value={filters} onChange={setFilters}/><button className="button" onClick={()=>setFiltersOpen(false)}>Show matches</button></Modal>}<label className="sort-control">Sort by<select value={sort} onChange={e => setSort(e.target.value)}><option value="match">Closest colour</option><option value="low">Price: low to high</option><option value="high">Price: high to low</option><option value="name">Name: A–Z</option></select></label>
    <div aria-live="polite" aria-busy={pending}>
      {pending ? <Skeletons /> : state.error ? <><p className="error" role="alert">{state.error}</p><button type="button" className="view-toggle" onClick={() => setRetry(retry + 1)}>Try again</button></> : state.products.length ? <><p>{state.products.length} demonstration matches · closest colour first</p><ProductGrid products={sorted} /></> : <p>No garments match these filters within ΔE 15. Try a larger budget or reset filters.</p>}
    </div>
  </section>;
}
