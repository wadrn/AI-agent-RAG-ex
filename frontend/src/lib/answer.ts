export type AnswerPart = { kind: "text"; text: string } | { kind: "citation"; n: number; valid: boolean };

const MARKER = /\[\[(\d{1,3})\]\]/g;
const UNFINISHED = /\[{1,2}\d{0,3}\]?$/;

/**
 * Splits an answer into text and citation markers. While streaming, a marker that is still
 * arriving is held back so the reader never sees a dangling "[[1" flicker.
 */
export function splitAnswer(answer: string, sourceCount: number, streaming = false): AnswerPart[] {
  const visible = streaming ? answer.replace(UNFINISHED, "") : answer;
  const parts: AnswerPart[] = [];
  let last = 0;
  for (const match of visible.matchAll(MARKER)) {
    const at = match.index ?? 0;
    if (at > last) parts.push({ kind: "text", text: visible.slice(last, at) });
    const n = Number(match[1]);
    parts.push({ kind: "citation", n, valid: n >= 1 && n <= sourceCount });
    last = at + match[0].length;
  }
  if (last < visible.length) parts.push({ kind: "text", text: visible.slice(last) });
  return parts;
}

export const STAGE_LABELS: Record<string, string> = {
  rewrite: "正在把追问改写成检索词…",
  retrieve: "正在检索…",
};
