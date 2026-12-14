/**
 * Примітиви графіків: осі, сітка, підказка, легенда.
 *
 * Чому власні, а не бібліотека. Графіків одинадцять, форм серед них чотири, і
 * кожна проста. Бібліотека принесла б свою палітру та свою типографіку, які
 * довелося б перевизначати в кожному виклику, — а кольори тут уже перевірені
 * на контраст і розрізненність для порушень кольоросприйняття, і цю перевірку
 * треба зберегти, а не обходити.
 *
 * Три правила, спільні для всіх графіків нижче:
 *
 *  * одна вісь значень на графік. Дві величини різного масштабу — це два
 *    графіки, а не дві шкали в одному;
 *  * сітка й осі — тонкі й приглушені: вони службові, читають дані;
 *  * підпис належності ніколи не тримається лише на кольорі: є або легенда,
 *    або підпис просто біля позначки.
 */
import { useId, useState } from 'react';

/** Слоти категорійної палітри — у фіксованому порядку, не по колу. */
export const SERIES = ['var(--s1)', 'var(--s2)', 'var(--s3)', 'var(--s4)',
  'var(--s5)', 'var(--s6)', 'var(--s7)', 'var(--s8)'];

export function seriesColour(i: number): string {
  return SERIES[i] ?? 'var(--ink-muted)';
}

/** Послідовна шкала однієї барви: світле — близько до нуля, темне — максимум. */
const BLUE = ['#eef5fe', '#cce3fd', '#9dc8f7', '#6aabf1', '#338ced',
  '#2370cd', '#1757ac', '#0f4a96', '#0e3d7e'];

export function sequential(t: number): string {
  if (!Number.isFinite(t)) return 'var(--surface-2)';
  const i = Math.max(0, Math.min(BLUE.length - 1,
    Math.round(t * (BLUE.length - 1))));
  return BLUE[i]!;
}

/** Текст на плитці: білий лише там, де плитка достатньо темна. */
export function onFill(t: number): string {
  return t > 0.55 ? '#ffffff' : 'var(--ink)';
}

/** Розбіжна шкала для величин зі знаком: синій — плюс, червоний — мінус. */
export function diverging(t: number): string {
  if (!Number.isFinite(t)) return 'var(--surface-2)';
  const k = Math.max(-1, Math.min(1, t));
  if (Math.abs(k) < 0.02) return '#efefef';
  const ramp = k > 0
    ? ['#cce3fd', '#9dc8f7', '#519ced', '#2370cd', '#0f4a96']
    : ['#fbdada', '#f4b0b0', '#ec8080', '#dc4c4d', '#b32a2b'];
  const i = Math.min(ramp.length - 1,
    Math.floor(Math.abs(k) * ramp.length));
  return ramp[i]!;
}

export interface Box { w: number; h: number; l: number; r: number; t: number; b: number; }

export const BOX: Box = { w: 720, h: 300, l: 54, r: 16, t: 14, b: 38 };

export function scaleLinear(domain: [number, number], range: [number, number]) {
  const [d0, d1] = domain;
  const [r0, r1] = range;
  const span = d1 - d0 || 1;
  return (v: number) => r0 + ((v - d0) / span) * (r1 - r0);
}

/** «Гарні» поділки: крок 1, 2 або 5 на десятковий порядок. */
export function ticks(min: number, max: number, count = 5): number[] {
  if (!Number.isFinite(min) || !Number.isFinite(max) || min === max) return [min];
  const raw = (max - min) / count;
  const mag = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 5, 10].map((m) => m * mag)
    .find((s) => s >= raw) ?? 10 * mag;
  const out: number[] = [];
  for (let v = Math.ceil(min / step) * step; v <= max + 1e-9; v += step) {
    out.push(Math.round(v / step) * step);
  }
  return out;
}

export function fmt(v: number | null | undefined, digits = 2): string {
  if (v === null || v === undefined || !Number.isFinite(v)) return '—';
  return v.toFixed(digits);
}

/** Рамка графіка: заголовок, підпис, сам малюнок і таблиця для доступності. */
export function Figure({ caption, source, hint, children, table }: {
  caption: string;
  source?: string;
  hint?: string;
  children: React.ReactNode;
  table?: React.ReactNode;
}) {
  const [open, setOpen] = useState(false);
  return (
    <figure className="fig">
      <figcaption>
        <span className="fig-cap">{caption}</span>
        {source && <code className="fig-src">{source}</code>}
      </figcaption>
      {hint && <p className="fig-hint">{hint}</p>}
      <div className="fig-body">{children}</div>
      {table && (
        <>
          <button type="button" className="btn small ghost fig-toggle"
                  onClick={() => setOpen((v) => !v)}
                  aria-expanded={open}>
            {open ? 'Hide the numbers' : 'Show the numbers'}
          </button>
          {open && <div className="scroll fig-table">{table}</div>}
        </>
      )}
    </figure>
  );
}

/** Легенда. Для двох і більше рядів обов'язкова. */
export function Legend({ items }: { items: { label: string; colour: string }[] }) {
  if (items.length < 2) return null;
  return (
    <ul className="legend">
      {items.map((it) => (
        <li key={it.label}>
          <span className="swatch" style={{ background: it.colour }}
                aria-hidden="true" />
          {it.label}
        </li>
      ))}
    </ul>
  );
}

/** Підказка при наведенні — шар поверх SVG, у координатах графіка. */
export function useTip() {
  const [tip, setTip] = useState<
    { x: number; y: number; lines: string[] } | null>(null);
  const id = useId();
  const node = tip === null ? null : (
    <div className="fig-tip" role="status" id={id}
         style={{ left: `${tip.x}px`, top: `${tip.y}px` }}>
      {tip.lines.map((l, i) => (
        <span key={i} className={i === 0 ? 'k' : ''}>{l}</span>
      ))}
    </div>
  );
  return { show: setTip, hide: () => setTip(null), node };
}

/** Горизонтальна сітка з підписами осі значень. */
export function YAxis({ box, scale, values, format = (v: number) => fmt(v, 2) }: {
  box: Box; scale: (v: number) => number; values: number[];
  format?: (v: number) => string;
}) {
  return (
    <g aria-hidden="true">
      {values.map((v) => (
        <g key={v}>
          <line x1={box.l} x2={box.w - box.r} y1={scale(v)} y2={scale(v)}
                className="fig-grid" />
          <text x={box.l - 8} y={scale(v)} dy="0.32em" textAnchor="end"
                className="fig-tick">{format(v)}</text>
        </g>
      ))}
    </g>
  );
}
