const tones = [
  "#F6EDE4",
  "#F3E7DB",
  "#F7EAD0",
  "#EADABA",
  "#D7BD96",
  "#A07E56",
  "#825C43",
  "#604134",
  "#3A312A",
  "#292420",
];

export default function SkinToneSelector({
  value,
  onChange,
  modelAvailable,
  disabled
}) {
  return (
    <fieldset className="tone-selector" disabled={disabled}>
      <legend>Skin tone</legend>

      <div className="tone-grid">
        {tones.map((colour, index) => {
          const level = String(index + 1);

          return (
            <label
              key={level}
              className={`tone-option ${
                value === level ? "selected" : ""
              }`}
            >
              <input
                type="radio"
                name="skin-tone"
                value={level}
                checked={value === level}
                onChange={() => onChange(level)}
              />

              <span
                className="tone-circle"
                style={{ backgroundColor: colour }}
              >
                {value === level && (
                  <span aria-hidden="true">✓</span>
                )}
              </span>

              <span>MST-{level}</span>
            </label>
          );
        })}
      </div>

      {modelAvailable && (
        <label className="automatic-option">
          <input
            type="radio"
            name="skin-tone"
            value=""
            checked={value === ""}
            onChange={() => onChange("")}
          />
          Automatic detection
        </label>
      )}

      <small className="tone-hint">
        Select a reference colour closest to your
        skin's appearance.
      </small>
    </fieldset>
  );
}