/**
 * Одинадцять рисунків розділу 4 записки, побудовані з поточних артефактів.
 *
 * Кожен компонент сам питає свої дані й сам каже, якщо їх немає. Це навмисно:
 * частина артефактів постає лише після дослідницьких прогонів CLI, і вкладка
 * має лишатися читабельною на чистому робочому дереві — з прямою відповіддю
 * «цього файлу ще немає», а не з порожньою рамкою, за якою не видно, чи це
 * відсутні дані, чи поламаний графік.
 */
import { useEffect, useState } from 'react';

import { api } from '../../api';
import type { FigureData } from '../../types';
import {
  BarsH, DotsCI, GroupedBars, LineBand, Lines, Matrix, SurfacePanels,
} from './forms';
import { Figure, fmt, seriesColour } from './primitives';

/** Коротка назва шарда: повна не вміщається в заголовок стовпця матриці. */
function shortName(s: string): string {
  return s.replace('clinical', 'clin').replace('hepatox_pc', 'hpc')
    .replace('tox21_srmmp', 'tox21').replace('__s', ' s');
}

function useFigure(id: string) {
  const [d, setD] = useState<FigureData | null>(null);
  const [err, setErr] = useState<string | null>(null);
  useEffect(() => {
    let alive = true;
    api.figure(id)
      .then((v) => { if (alive) setD(v); })
      .catch((e: Error) => { if (alive) setErr(e.message); });
    return () => { alive = false; };
  }, [id]);
  return { d, err };
}

/** Спільна обгортка: стан завантаження, відсутні дані, помилка. */
function Chart({ id, hint, render }: {
  id: string; hint?: string;
  render: (d: FigureData) => React.ReactNode;
}) {
  const { d, err } = useFigure(id);
  if (err) return <div className="note bad">{err}</div>;
  if (!d) return <p className="empty">loading…</p>;
  if (!d.available) {
    return (
      <Figure caption={d.title} source={d.source}>
        <p className="empty">
          {d.reason ?? 'the data for this figure is not on disk yet'}
        </p>
      </Figure>
    );
  }
  return (
    <Figure caption={d.title} source={d.source} hint={hint}
            table={<DataTable d={d} />}>
      {render(d)}
    </Figure>
  );
}

/** Таблиця тих самих чисел — обов'язкова пара до будь-якого графіка. */
function DataTable({ d }: { d: FigureData }) {
  if (Array.isArray(d.rows) && d.rows.length && typeof d.rows[0] === 'object') {
    const rows = d.rows as Record<string, unknown>[];
    const cols = Object.keys(rows[0]!);
    return (
      <table>
        <thead>
          <tr>{cols.map((c) => <th key={c}>{c}</th>)}</tr>
        </thead>
        <tbody>
          {rows.map((r, i) => (
            <tr key={i}>
              {cols.map((c) => (
                <td key={c} className={typeof r[c] === 'number' ? 'num' : ''}>
                  {typeof r[c] === 'number' ? fmt(r[c], 4) : String(r[c] ?? '—')}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    );
  }
  if (Array.isArray(d.values) && Array.isArray(d.rows)) {
    const labels = d.rows as string[];
    const cols = (d.cols ?? []) as string[];
    return (
      <table>
        <thead>
          <tr><th /> {cols.map((c) => <th key={c} className="num">{c}</th>)}</tr>
        </thead>
        <tbody>
          {labels.map((r, i) => (
            <tr key={r}>
              <th scope="row">{r}</th>
              {cols.map((c, j) => (
                <td key={c} className="num">
                  {fmt((d.values as (number | null)[][])[i]?.[j], 1)}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    );
  }
  return null;
}

// --------------------------------------------------------------- 4.1

export function FigOverlap() {
  return (
    <Chart
      id="overlap"
      hint="Each cell is the share of the smaller of the two datasets that both
            contain, by canonical structure. The diagonal is 100 % by definition.
            Values above 25 % are what the lodo_oe scheme excludes from training."
      render={(d) => (
        <Matrix rows={d.rows as string[]} cols={d.cols as string[]}
                values={d.values as (number | null)[][]}
                unit="%" short={shortName} />
      )}
    />
  );
}

// --------------------------------------------------------------- 4.2

export function FigSchemes() {
  return (
    <Chart
      id="schemes"
      hint="One chart per metric: MAE, R² and coverage live on different scales,
            and putting them on one axis would make the smaller ones invisible.
            The rule marks the target of § 2.1.7 — a band where the target is a
            range."
      render={(d) => {
        const rows = d.rows as Record<string, number | string>[];
        const series = d.series as string[];
        const schemes = d.schemes as string[];
        const targets = (d.targets ?? {}) as Record<string,
          { op: string; value: number | number[] }>;
        const groups = schemes.length > 1 ? schemes : series;
        return (
          <>
            {(d.metrics as string[]).map((m) => (
              <div key={m} className="fig-sub">
                <h5>{m}</h5>
                <GroupedBars
                  groups={groups}
                  series={schemes.length > 1 ? series : ['value']}
                  target={targets[m] ?? null}
                  format={(v) => fmt(v, 3)}
                  colourOf={(_s, i) => seriesColour(schemes.length > 1 ? i : 0)}
                  value={(g, s) => {
                    const r = schemes.length > 1
                      ? rows.find((x) => x.scheme === g && x.arch === s)
                      : rows.find((x) => x.arch === g);
                    const v = r?.[m];
                    return typeof v === 'number' ? v : null;
                  }}
                />
              </div>
            ))}
          </>
        );
      }}
    />
  );
}

// --------------------------------------------------------------- 4.3

export function FigGroupCurve() {
  return (
    <Chart
      id="group_curve"
      hint="How the error falls as more genuinely independent datasets enter
            training. The band is the 10th–90th percentile over repeats — it is
            the spread, not a confidence interval. Each point averages within a
            held-out dataset first, then across datasets: the repeats are
            unevenly distributed, and a flat mean would weight some datasets
            several times over. A k where not every dataset is represented is
            left off rather than shown as a comparable point."
      render={(d) => (
        <LineBand
          xLabel={d.x_label as string}
          points={(d.rows as Record<string, number>[]).map((r) => ({
            x: r.k_groups!, y: r.mae!, lo: r.mae_lo, hi: r.mae_hi }))}
        />
      )}
    />
  );
}

// --------------------------------------------------------------- 4.4

export function FigTypeConfusion() {
  return (
    <Chart
      id="type_confusion"
      hint="Rows are the mechanism actually injected, columns the one predicted.
            A perfect classifier would put 100 on the diagonal and nothing
            elsewhere."
      render={(d) => (
        <Matrix rows={d.rows as string[]} cols={d.cols as string[]}
                values={d.values as (number | null)[][]}
                counts={d.counts as number[][]} unit="%" />
      )}
    />
  );
}

// --------------------------------------------------------- 4.5 / 4.6

function Importance({ id, hint }: { id: string; hint: string }) {
  return (
    <Chart id={id} hint={hint}
           render={(d) => (
             <BarsH rows={d.rows as { label: string; value: number }[]}
                    valueLabel={d.value_label as string} digits={4} />
           )} />
  );
}

export function FigShapEps() {
  return (
    <Importance
      id="shap_eps"
      hint="Mean absolute SHAP value over the meta-examples: how much each
            behavioural feature moves the noise-level estimate. Fifteen of the
            120 are shown."
    />
  );
}

export function FigShapType() {
  return (
    <Importance
      id="shap_type"
      hint="The same measure for the mechanism classifier. The two rankings
            differ — the level and the mechanism are read from different
            behaviour."
    />
  );
}

// --------------------------------------------------------------- 4.7

export function FigInstanceQuality() {
  return (
    <Chart
      id="instance_quality"
      hint="How well a single wrong label can be spotted, by mechanism and by how
            much noise was injected. Below roughly ε = 0.05 there are too few
            wrong labels for the measure to be stable."
      render={(d) => {
        const rows = d.rows as Record<string, number | string>[];
        const names = d.series_order as string[];
        return (
          <Lines
            xLabel={d.x_label as string}
            yLabel={d.y_label as string}
            series={names.map((n) => ({
              name: n,
              points: rows.filter((r) => r.noise_type === n)
                .map((r) => ({ x: r.bin as number, y: r.auroc as number }))
                .sort((a, b) => a.x - b.x),
            }))}
          />
        );
      }}
    />
  );
}

// --------------------------------------------------------------- 4.8

export function FigConformal() {
  return (
    <Chart
      id="conformal"
      hint="Two separate charts on purpose: coverage is a probability and set
            size is a count. Coverage that tracks its target is the goal; a
            larger set is the price paid for it."
      render={(d) => {
        const rows = d.rows as Record<string, number>[];
        const pts = rows.slice().sort((a, b) => a.bin! - b.bin!);
        return (
          <>
            <div className="fig-sub">
              <h5>coverage against its nominal target</h5>
              <Lines
                xLabel={d.x_label as string}
                yDomain={[0.6, 1]}
                series={[
                  { name: 'observed', points: pts.map((r) => ({ x: r.bin!, y: r.coverage! })) },
                  { name: 'nominal target', points: pts.map((r) => ({ x: r.bin!, y: r.target! })) },
                ]}
              />
            </div>
            <div className="fig-sub">
              <h5>average size of the prediction set</h5>
              <Lines
                xLabel={d.x_label as string}
                digits={2}
                series={[{ name: 'set size',
                  points: pts.map((r) => ({ x: r.bin!, y: r.set_size! })) }]}
              />
            </div>
          </>
        );
      }}
    />
  );
}

// --------------------------------------------------------------- 4.9

export function FigRobustness() {
  return (
    <Chart
      id="robustness"
      hint="AUROC minus the uncorrected baseline. Bars below zero mean the
            correction made the classifier worse than doing nothing — which is
            most of them."
      render={(d) => {
        const rows = d.rows as Record<string, number | string>[];
        return (
          <GroupedBars
            groups={d.group_order as string[]}
            series={d.series_order as string[]}
            format={(v) => (v > 0 ? `+${v.toFixed(3)}` : v.toFixed(3))}
            value={(g, s) => {
              const r = rows.find((x) => x.method === g && x.source === s);
              return typeof r?.gain === 'number' ? r.gain : null;
            }}
          />
        );
      }}
    />
  );
}

// --------------------------------------------------------------- 4.10

export function FigSurface() {
  return (
    <Chart
      id="surface"
      hint="One panel per correction method. Rows are the noise actually
            present, columns the level the method was told to assume. A flat
            panel means the method barely reacts to being told the truth."
      render={(d) => (
        <SurfacePanels
          rows={d.rows as number[]} cols={d.cols as number[]}
          panels={d.panels as { method: string; values: (number | null)[][] }[]}
          rowLabel={d.row_label as string} colLabel={d.col_label as string}
          unit={d.unit as string}
        />
      )}
    />
  );
}

// ------------------------------------------- 4.8: шість варіантів калібрування

export function FigConformalVariants() {
  return (
    <Chart
      id="conformal_variants"
      hint="Six ways to calibrate a prediction set on noisy labels. What counts
            is the gap to the nominal level, not the level itself: the proposed
            variant lands where the oracle does, without knowing the truth."
      render={(d) => {
        const rows = d.rows as Record<string, number | string>[];
        const nominal = Number(d.nominal ?? 0.9);
        return (
          <div className="chart-pair">
            <BarsH
              rows={rows.map((r) => ({
                label: String(r.variant), value: Number(r.coverage),
                note: `gap ${Number(r.gap) >= 0 ? '+' : ''}`
                      + Number(r.gap).toFixed(4),
              }))}
              valueLabel="coverage against the true labels"
              marker={{ at: nominal, label: `nominal ${nominal.toFixed(2)}` }}
              from={0.7}
            />
            <BarsH
              rows={rows.map((r) => ({
                label: String(r.variant), value: Number(r.set_size),
              }))}
              valueLabel="average set size, classes"
              from={1}
              hideLabels
            />
          </div>
        );
      }}
    />
  );
}

// --------------------------------------------------------------- 4.11

export function FigDatasetEstimates() {
  return (
    <Chart
      id="dataset_estimates"
      hint="One row per dataset that has actually been diagnosed, with its
            prediction interval. The number answers how many labels look wrong
            in the dataset as it stands — not how accurately an injected level
            is recovered."
      render={(d) => (
        <DotsCI
          xLabel={d.x_label as string}
          rows={(d.rows as Record<string, number | string>[]).map((r) => ({
            label: String(r.dataset),
            value: r.eps_hat as number,
            lo: r.eps_lo as number,
            hi: r.eps_hi as number,
            note: `${r.n} compounds · mechanism ${String(r.type_pred)}`,
          }))}
        />
      )}
    />
  );
}
