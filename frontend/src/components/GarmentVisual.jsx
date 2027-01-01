export default function GarmentVisual({
  product
}) {
  const shapes = {
    tops: 'M62 46 89 34 111 34 138 46 158 83 136 96 125 76 125 162 75 162 75 76 64 96 42 83Z',
    bottoms: 'M68 35 132 35 139 164 111 164 100 82 89 164 61 164Z',
    dresses: 'M80 33 93 39 107 39 120 33 126 70 113 84 145 163 55 163 87 84 74 70Z',
    outerwear: 'M76 33 94 43 106 43 124 33 145 57 158 142 136 148 123 78 129 166 71 166 77 78 64 148 42 142 55 57Z',
    accessories: 'M61 77 139 77 148 155 52 155Z',
    footwear: 'M55 100 80 77 99 110 147 123 153 149 52 149Z'
  };
  const name=product.name.toLowerCase();
  const variant=product.category==='accessories'?(name.includes('scarf')?'scarf':name.includes('belt')?'belt':name.includes('hat')?'hat':'tote'):name.includes('skirt')?'skirt':product.category;
  const accessoryShapes={scarf:'M78 30 110 30 115 83 139 150 108 165 89 102 74 161 48 151 74 78Z',belt:'M38 83 162 83 162 111 38 111Z',hat:'M64 112 73 61 127 61 137 112 165 127 158 139 42 139 35 127Z',skirt:'M76 40 124 40 149 164 51 164Z'};
  return <div className="garment-visual" role="img" aria-label={`Demonstration illustration of ${product.name} in ${product.primary_colour_hex}`}><svg viewBox="0 0 200 200" aria-hidden="true"><ellipse cx="100" cy="176" rx="49" ry="5" fill="#262622" opacity=".06" /><path d={accessoryShapes[variant] || shapes[product.category] || shapes.tops} fill={product.primary_colour_hex} stroke="#262622" strokeOpacity=".16" strokeWidth="1.2" strokeLinejoin="round" />{variant === 'tote' ? <path d="M78 78V60a22 22 0 0 1 44 0v18" fill="none" stroke={product.primary_colour_hex} strokeWidth="8" /> : variant==='belt'?<rect x="91" y="79" width="22" height="36" fill="none" stroke="#62645b" strokeWidth="4"/>: <path d="M100 45v105" stroke="#fff" strokeOpacity=".15" fill="none" />}</svg><span>Demonstration illustration</span></div>;
}
