/**
 * The backend counts offsets in Unicode code points; JavaScript strings are indexed by UTF-16
 * code units, which differ once a character outside the BMP (an emoji, a rare CJK ideograph) appears.
 */
export function toUtf16Index(text: string, codePointIndex: number): number {
  let seen = 0;
  for (let index = 0; index < text.length; index += 1) {
    if (seen === codePointIndex) return index;
    seen += 1;
    if ((text.codePointAt(index) ?? 0) > 0xffff) index += 1;
  }
  return text.length;
}

/** `before[highlight]after`, with the highlight range given in code points. */
export function splitForHighlight(
  text: string,
  start: number,
  end: number,
): { before: string; highlight: string; after: string } {
  const from = toUtf16Index(text, start);
  const to = toUtf16Index(text, end);
  return { before: text.slice(0, from), highlight: text.slice(from, to), after: text.slice(to) };
}
