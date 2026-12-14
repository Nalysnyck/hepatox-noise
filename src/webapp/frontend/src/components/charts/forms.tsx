/**
 * Форми графіків: матриця, стовпці, лінії, точки з інтервалом.
 *
 * Форму добирає робота, яку виконує число, а не звичка. Частка спільних
 * сполук між наборами — це матриця, бо питання двовимірне. Внесок ознаки —
 * горизонтальні стовпці, бо порівнюються довгі підписи. Залежність від рівня
 * шуму — лінія, бо вісь х впорядкована. Оцінка з інтервалом — точка з вусами,
 * бо невизначеність є частиною відповіді, а не приміткою до неї.
 */
import {
  BOX, Legend, YAxis, diverging, fmt, onFill, scaleLinear, sequential,
  seriesColour, ticks, useTip,
} from './primitives';

// ------------------------------------------------------------------ матриця

export function Matrix({ rows, cols, values, counts, unit = '', short }: {
  rows: string[]; cols: string[]; values: (number | null)[][];
  counts?: number[][]; unit?: string;
  short?: (s: string) => string;
}) {
  const tip = useTip();
  const flat = values.flat().filter((v): v is number => v !== null);
  const max = Math.max(...flat, 1);
  const cell = Math.max(34, Math.min(64, 520 / Math.max(cols.length, 1)));
  const label = (s: string) => (short ? short(s) : s);
  return (
    <div className="fig-matrix-wrap">
      {tip.node}
      <table className="fig-matrix">
        <thead>
          <tr>
            <th />
            {cols.map((c) => (
              <th key={c} scope="col" title={c}>
                <span className="rot">{label(c)}</span>
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((r, i) => (
            <tr key={r}>
              <th scope="row" title={r}>{label(r)}</th>
              {cols.map((c, j) => {
                const v = values[i]?.[j] ?? null;
                const t = v === null ? NaN : v / max;
                return (
                  <td key={c} style={{ width: cell, height: cell }}>
                    <span
                      className="fig-cell"
                      style={{ background: sequential(t), color: onFill(t) }}
                      onMouseEnter={(e) => tip.show({
                        x: e.clientX, y: e.clientY,
                        lines: [`${r} → ${c}`,
                          `${fmt(v, 1)} ${unit}`.trim(),
                          counts ? `${counts[i]?.[j] ?? 0} examples` : ''].filter(Boolean),
                      })}
                      onMouseLeave={tip.hide}
                    >
                      {v === null ? '—' : v.toFixed(0)}
                    </span>
                  </td>
                );
              })}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

// -------------------------------------------------- горизонтальні стовпці

export function BarsH({ rows, valueLabel, digits = 3, from = 0, marker,
                       hideLabels = false }: {
  rows: { label: string; value: number; note?: string }[];
  valueLabel?: string; digits?: number;
  /** Початок шкали. Нуль годиться не всюди: коли всі значення лежать коло
   *  0,9, стовпці від нуля однакові на вигляд, і різниця, яка тут і є
   *  результатом, зникає. */
  from?: number;
  /** Орієнтир на шкалі — наприклад номінальне покриття. */
  marker?: { at: number; label: string };
  hideLabels?: boolean;
}) {
  const vals = rows.map((r) => r.value).concat(marker ? [marker.at] : []);
  const max = Math.max(...vals, from + 1e-9);
  const span = max - from || 1e-9;
  const pct = (v: number) => Math.max(0, Math.min(100, ((v - from) / span) * 100));
  return (
    <div className={`fig-barsh${hideLabels ? ' no-labels' : ''}`} role="img"
         aria-label={valueLabel ?? 'contribution by feature'}>
      {rows.map((r) => (
        <div className="row" key={r.label}>
          {!hideLabels && <code className="lbl" title={r.label}>{r.label}</code>}
          <div className="track">
            {marker && (
              <span className="mark" style={{ left: `${pct(marker.at)}%` }}
                    title={marker.label} />
            )}
            <span className="bar" style={{ width: `${pct(r.value)}%` }}
                  title={r.note ?? undefined} />
          </div>
          <span className="val">{r.value.toFixed(digits)}</span>
        </div>
      ))}
      {(valueLabel || marker) && (
        <div className="axis-note">
          {valueLabel}{marker ? ` · ${marker.label}` : ''}
          {from > 0 ? ` · scale starts at ${from}` : ''}
        </div>
      )}
    </div>
  );
}

// -------------------------------------------------------- згруповані стовпці

export function GroupedBars({ groups, series, value, colourOf, format, target }: {
  groups: string[];
  series: string[];
  value: (group: string, s: string) => number | null;
  colourOf?: (s: string, i: number) => string;
  format?: (v: number) => string;
  target?: { op: string; value: number | number[] } | null;
}) {
  const tip = useTip();
  const box = { ...BOX, h: 260 };
  const all = groups.flatMap((g) => series.map((s) => value(g, s)))
    .filter((v): v is number => v !== null && Number.isFinite(v));
  const band = target && typeof target.value !== 'number'
    ? target.value as number[] : null;
  const hi = Math.max(...all, band ? band[1]! : -Infinity,
    typeof target?.value === 'number' ? target.value : -Infinity);
  const lo = Math.min(0, ...all);
  const y = scaleLinear([lo, hi * 1.08], [box.h - box.b, box.t]);
  const gw = (box.w - box.l - box.r) / Math.max(groups.length, 1);
  const bw = Math.min(42, (gw - 14) / Math.max(series.length, 1));
  const fm = format ?? ((v: number) => fmt(v, 3));
  return (
    <>
      <Legend items={series.map((s, i) => ({
        label: s, colour: colourOf?.(s, i) ?? seriesColour(i) }))} />
      <div className="fig-svg">
        {tip.node}
        <svg viewBox={`0 0 ${box.w} ${box.h}`} role="img">
          <YAxis box={box} scale={y} values={ticks(lo, hi * 1.08)}
                 format={fm} />
          {band && (
            <rect x={box.l} width={box.w - box.l - box.r}
                  y={y(band[1]!)} height={Math.abs(y(band[0]!) - y(band[1]!))}
                  className="fig-target-band" />
          )}
          {typeof target?.value === 'number' && (
            <line x1={box.l} x2={box.w - box.r}
                  y1={y(target.value)} y2={y(target.value)}
                  className="fig-target-line" />
          )}
          {groups.map((g, gi) => (
            <g key={g}>
              {series.map((s, si) => {
                const v = value(g, s);
                if (v === null || !Number.isFinite(v)) return null;
                const x = box.l + gi * gw + (gw - bw * series.length) / 2
                  + si * bw;
                const top = y(Math.max(v, 0));
                const h = Math.abs(y(v) - y(0));
                return (
                  <rect
                    key={s} x={x + 1} width={bw - 2} y={top}
                    height={Math.max(h, 1)} rx={3}
                    fill={colourOf?.(s, si) ?? seriesColour(si)}
                    onMouseEnter={(e) => tip.show({
                      x: e.clientX, y: e.clientY,
                      lines: [`${g} · ${s}`, fm(v)] })}
                    onMouseLeave={tip.hide}
                  />
                );
              })}
              <text x={box.l + gi * gw + gw / 2} y={box.h - 14}
                    textAnchor="middle" className="fig-tick">{g}</text>
            </g>
          ))}
          <line x1={box.l} x2={box.w - box.r} y1={y(0)} y2={y(0)}
                className="fig-axis" />
        </svg>
      </div>
    </>
  );
}

// ------------------------------------------------------------------- лінії

export interface LinePoint { x: number; y: number | null; }

export function Lines({ series, xLabel, yLabel, yDomain, digits = 3 }: {
  series: { name: string; points: LinePoint[] }[];
  xLabel?: string; yLabel?: string;
  yDomain?: [number, number]; digits?: number;
}) {
  const tip = useTip();
  const box = { ...BOX, h: 280, b: 44 };
  const xs = series.flatMap((s) => s.points.map((p) => p.x));
  const ys = series.flatMap((s) => s.points.map((p) => p.y))
    .filter((v): v is number => v !== null && Number.isFinite(v));
  const x = scaleLinear([Math.min(...xs), Math.max(...xs)],
    [box.l, box.w - box.r]);
  const dom = yDomain ?? [Math.min(...ys), Math.max(...ys)];
  const y = scaleLinear(dom, [box.h - box.b, box.t]);
  return (
    <>
      <Legend items={series.map((s, i) => ({
        label: s.name, colour: seriesColour(i) }))} />
      <div className="fig-svg">
        {tip.node}
        <svg viewBox={`0 0 ${box.w} ${box.h}`} role="img"
             aria-label={yLabel ?? 'series'}>
          <YAxis box={box} scale={y} values={ticks(dom[0], dom[1])}
                 format={(v) => fmt(v, digits)} />
          {ticks(Math.min(...xs), Math.max(...xs)).map((v) => (
            <text key={v} x={x(v)} y={box.h - 24} textAnchor="middle"
                  className="fig-tick">{fmt(v, 2)}</text>
          ))}
          {series.map((s, i) => {
            const pts = s.points.filter(
              (p): p is { x: number; y: number } => p.y !== null);
            const d = pts.map((p, k) => `${k ? 'L' : 'M'}${x(p.x)},${y(p.y)}`)
              .join(' ');
            return (
              <g key={s.name}>
                <path d={d} fill="none" stroke={seriesColour(i)} strokeWidth={2}
                      strokeLinejoin="round" strokeLinecap="round" />
                {pts.map((p) => (
                  <circle key={p.x} cx={x(p.x)} cy={y(p.y)} r={4}
                          fill={seriesColour(i)} stroke="var(--surface)"
                          strokeWidth={2}
                          onMouseEnter={(e) => tip.show({
                            x: e.clientX, y: e.clientY,
                            lines: [s.name,
                              `${fmt(p.x, 2)} → ${fmt(p.y, digits)}`] })}
                          onMouseLeave={tip.hide} />
                ))}
              </g>
            );
          })}
          {xLabel && (
            <text x={(box.l + box.w - box.r) / 2} y={box.h - 6}
                  textAnchor="middle" className="fig-axis-label">{xLabel}</text>
          )}
        </svg>
      </div>
    </>
  );
}

/** Лінія з коридором: середнє та смуга між 10-м і 90-м процентилем. */
export function LineBand({ points, xLabel, yLabel, digits = 3 }: {
  points: { x: number; y: number; lo?: number | null; hi?: number | null }[];
  xLabel?: string; yLabel?: string; digits?: number;
}) {
  const tip = useTip();
  const box = { ...BOX, h: 260, b: 44 };
  const xs = points.map((p) => p.x);
  const ys = points.flatMap((p) => [p.y, p.lo ?? p.y, p.hi ?? p.y]);
  const x = scaleLinear([Math.min(...xs), Math.max(...xs)],
    [box.l, box.w - box.r]);
  const y = scaleLinear([Math.min(...ys), Math.max(...ys)],
    [box.h - box.b, box.t]);
  const area = [
    ...points.map((p) => `${x(p.x)},${y(p.hi ?? p.y)}`),
    ...[...points].reverse().map((p) => `${x(p.x)},${y(p.lo ?? p.y)}`),
  ].join(' ');
  return (
    <div className="fig-svg">
      {tip.node}
      <svg viewBox={`0 0 ${box.w} ${box.h}`} role="img" aria-label={yLabel}>
        <YAxis box={box} scale={y}
               values={ticks(Math.min(...ys), Math.max(...ys))}
               format={(v) => fmt(v, digits)} />
        <polygon points={area} className="fig-band" />
        <path d={points.map((p, i) => `${i ? 'L' : 'M'}${x(p.x)},${y(p.y)}`).join(' ')}
              fill="none" stroke={seriesColour(0)} strokeWidth={2}
              strokeLinejoin="round" />
        {points.map((p) => (
          <g key={p.x}>
            <circle cx={x(p.x)} cy={y(p.y)} r={4} fill={seriesColour(0)}
                    stroke="var(--surface)" strokeWidth={2}
                    onMouseEnter={(e) => tip.show({
                      x: e.clientX, y: e.clientY,
                      lines: [`${fmt(p.x, 0)} datasets`, fmt(p.y, digits),
                        p.lo != null ? `band ${fmt(p.lo, digits)}–${fmt(p.hi, digits)}` : ''].filter(Boolean) })}
                    onMouseLeave={tip.hide} />
            <text x={x(p.x)} y={box.h - 24} textAnchor="middle"
                  className="fig-tick">{p.x}</text>
          </g>
        ))}
        {xLabel && (
          <text x={(box.l + box.w - box.r) / 2} y={box.h - 6} textAnchor="middle"
                className="fig-axis-label">{xLabel}</text>
        )}
      </svg>
    </div>
  );
}

// ------------------------------------------------- точки з довірчим інтервалом

export function DotsCI({ rows, xLabel, digits = 3 }: {
  rows: { label: string; value: number; lo?: number | null; hi?: number | null;
    note?: string }[];
  xLabel?: string; digits?: number;
}) {
  const tip = useTip();
  const vals = rows.flatMap((r) => [r.value, r.lo ?? r.value, r.hi ?? r.value]);
  const lo = Math.min(0, ...vals);
  const hi = Math.max(...vals) * 1.05;
  return (
    <div className="fig-dots">
      {tip.node}
      {rows.map((r) => {
        const pc = (v: number) => `${((v - lo) / (hi - lo || 1)) * 100}%`;
        return (
          <div className="row" key={r.label}>
            <span className="lbl" title={r.label}>{r.label}</span>
            <div className="track"
                 onMouseEnter={(e) => tip.show({
                   x: e.clientX, y: e.clientY,
                   lines: [r.label, `ε̂ ${fmt(r.value, digits)}`,
                     r.lo != null ? `interval ${fmt(r.lo, digits)}–${fmt(r.hi, digits)}` : '',
                     r.note ?? ''].filter(Boolean) })}
                 onMouseLeave={tip.hide}>
              {r.lo != null && r.hi != null && (
                <span className="ci"
                      style={{ left: pc(r.lo),
                        width: `calc(${pc(r.hi)} - ${pc(r.lo)})` }} />
              )}
              <span className="dot" style={{ left: pc(r.value) }} />
            </div>
            <span className="val">{r.value.toFixed(digits)}</span>
          </div>
        );
      })}
      {xLabel && <p className="fig-axis-caption">{xLabel}</p>}
    </div>
  );
}

// ---------------------------------------------------- поверхня (малі кратні)

export function SurfacePanels({ rows, cols, panels, rowLabel, colLabel, unit }: {
  rows: number[]; cols: number[];
  panels: { method: string; values: (number | null)[][] }[];
  rowLabel: string; colLabel: string; unit: string;
}) {
  const tip = useTip();
  const flat = panels.flatMap((p) => p.values.flat())
    .filter((v): v is number => v !== null);
  const min = Math.min(...flat);
  const max = Math.max(...flat);
  return (
    <>
      <div className="fig-scale">
        <span>{fmt(min, 3)}</span>
        <span className="ramp" aria-hidden="true" />
        <span>{fmt(max, 3)} {unit}</span>
      </div>
      <div className="fig-panels">
        {tip.node}
        {panels.map((p) => (
          <div className="panel" key={p.method}>
            <h5>{p.method}</h5>
            <table className="fig-matrix tight">
              <tbody>
                {p.values.map((row, i) => (
                  <tr key={rows[i]}>
                    <th scope="row">{fmt(rows[i], 2)}</th>
                    {row.map((v, j) => {
                      const t = v === null ? NaN : (v - min) / (max - min || 1);
                      return (
                        <td key={cols[j]}>
                          <span className="fig-cell"
                                style={{ background: sequential(t) }}
                                onMouseEnter={(e) => tip.show({
                                  x: e.clientX, y: e.clientY,
                                  lines: [p.method,
                                    `${rowLabel} ${fmt(rows[i], 2)} · ${colLabel} ${fmt(cols[j], 2)}`,
                                    `${fmt(v, 4)} ${unit}`] })}
                                onMouseLeave={tip.hide} />
                        </td>
                      );
                    })}
                  </tr>
                ))}
                <tr className="axis">
                  <th scope="row" />
                  {cols.map((c) => <td key={c}>{fmt(c, 2)}</td>)}
                </tr>
              </tbody>
            </table>
          </div>
        ))}
      </div>
      <p className="fig-axis-caption">
        rows: {rowLabel} · columns: {colLabel}
      </p>
    </>
  );
}

export { diverging };
