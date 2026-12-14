const MONTHS = [
  "January", "February", "March", "April", "May", "June",
  "July", "August", "September", "October", "November", "December",
];

/** "2016-05" -> "May 2016". Anything else is returned unchanged. */
export function monthName(value: string): string {
  const match = /^(\d{4})-(\d{2})/.exec(value);
  if (!match) return value;
  const name = MONTHS[Number(match[2]) - 1];
  return name ? `${name} ${match[1]}` : value;
}

/** 169 -> "14 yr 1 mo". */
export function tenure(months: number | null): string {
  if (months === null) return "Not recorded";
  const years = Math.floor(months / 12);
  const rest = months % 12;
  if (years === 0) return `${rest} mo`;
  return rest === 0 ? `${years} yr` : `${years} yr ${rest} mo`;
}

export function ms(value: number | null): string {
  return value === null ? "–" : `${value.toFixed(1)} ms`;
}

export function signed(value: number, digits = 3): string {
  const text = Math.abs(value).toFixed(digits);
  if (Number(text) === 0) return text;
  return `${value > 0 ? "+" : "−"}${text}`;
}
