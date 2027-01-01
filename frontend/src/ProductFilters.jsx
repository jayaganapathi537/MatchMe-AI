export default function ProductFilters({
  value,
  onChange
}) {
  function change(event) {
    onChange({
      ...value,
      [event.target.name]: event.target.value
    });
  }
  return <fieldset className="product-filters">
    <legend>Refine demonstration matches</legend>
    <label>Category<select name="category" value={value.category} onChange={change}><option value="">All categories</option>{['tops', 'bottoms', 'dresses', 'outerwear', 'accessories'].map(item => <option key={item}>{item}</option>)}</select></label>
    <label>Maximum sample price (INR)<input name="max_price" type="number" min="0" step="any" placeholder="Any budget" value={value.max_price} onChange={change} /></label>
    <label>Size<select name="size" value={value.size} onChange={change}><option value="">All sizes</option>{['XS', 'S', 'M', 'L', 'XL', 'One size'].map(item => <option key={item}>{item}</option>)}</select></label>
    <label>Style<select name="style" value={value.style} onChange={change}><option value="">All styles</option>{['casual', 'minimal', 'classic', 'relaxed', 'smart'].map(item => <option key={item}>{item}</option>)}</select></label>
    <label>Gender<select name="gender" value={value.gender} onChange={change}><option value="">All</option>{['women', 'men', 'unisex'].map(item => <option key={item}>{item}</option>)}</select></label>
    <button type="button" className="view-toggle" onClick={() => onChange({
      category: '',
      max_price: '',
      size: '',
      style: '',
      gender: ''
    })}>Reset filters</button>
  </fieldset>;
}
