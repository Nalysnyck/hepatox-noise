/**
 * Вкладка «Результати»: оцінка кожної моделі верхнього рівня, сполуки, кластери.
 *
 * Читається з каталогу прогону, а не обчислюється заново: інакше числа у
 * вкладці могли б розійтися з журналом прогону, і було б незрозуміло, яким
 * вірити.
 */
import { Fragment, useCallback, useEffect, useState } from 'react';

import { ApiError, api } from '../api';
import { FigDatasetEstimates } from '../components/charts/Figures';
import type { AuditRow, Cluster, Result } from '../types';

const TIERS = [
  { id: '', label: 'all tiers' },
  { id: 'high', label: 'high' },
  { id: 'medium', label: 'medium' },
  { id: 'low', label: 'low' },
];

const TYPE_NAME: Record<string, string> = {
  SYM: 'symmetric — labels flipped independently of the structure',
  ASYM: 'asymmetric — one direction of error dominates',
  STRUCT: 'structured — errors concentrated in clusters of similar structures',
  IDN: 'instance-dependent — errors on the boundary between the classes',
};

interface Props {
  runId: string | null;
  onOpenRun: (runId: string) => void;
}

export function ResultsTab({ runId, onOpenRun }: Props) {
  const [results, setResults] = useState<Result[]>([]);
  const [current, setCurrent] = useState<Result | null>(null);
  const [audit, setAudit] = useState<AuditRow[]>([]);
  const [clusters, setClusters] = useState<Cluster[]>([]);
  const [members, setMembers] = useState<Record<number, AuditRow[]>>({});
  const [tier, setTier] = useState('');
  const [query, setQuery] = useState('');
  const [error, setError] = useState<string | null>(null);
  const [open, setOpen] = useState<number | null>(null);

  useEffect(() => {
    api.results().then(setResults).catch((e: Error) => setError(e.message));
  }, [runId]);

  // Прогін із маршруту береться лише тоді, коли він справді є діагностикою.
  // Інакше вкладка просила `/results/{id}` для прогону навчання чи перевірки,
  // діставала 404 «no summary» і показувала його як помилку — саме це видно
  // під час тестування, коли в адресі стоїть активний прогін `evaluate`.
  const routed = results.some((r) => r.run_id === runId) ? runId : null;
  const selected = current?.run_id ?? routed ?? results[0]?.run_id ?? null;

  const load = useCallback(async (id: string) => {
    setError(null);
    try {
      const [r, a, c] = await Promise.all([
        api.result(id),
        api.audit(id, { limit: 500, tier: tier || undefined }),
        api.clusters(id),
      ]);
      setCurrent(r);
      setAudit(a);
      setClusters(c);
    } catch (e) {
      setError(e instanceof ApiError ? e.message : String(e));
    }
  }, [tier]);

  useEffect(() => {
    if (selected) void load(selected);
  }, [selected, load]);

  const toggleCluster = async (id: number) => {
    if (open === id) { setOpen(null); return; }
    setOpen(id);
    if (!members[id] && selected) {
      try {
        setMembers((m) => ({ ...m, [id]: [] }));
        const rows = await api.clusterMembers(selected, id);
        setMembers((m) => ({ ...m, [id]: rows }));
      } catch {
        /* склад кластера необов'язковий для решти вкладки */
      }
    }
  };

  if (results.length === 0) {
    return (
      <div className="content narrow">
        <h1>Results</h1>
        {error && <div className="note bad">{error}</div>}
        <p className="empty">
          No completed diagnoses yet. Start one from the Data tab.
        </p>
      </div>
    );
  }

  const p = current?.prediction;
  const s = current?.audit_summary ?? {};
  const rows = query
    ? audit.filter((r) => String(r.cid).includes(query) || r.smiles.includes(query))
    : audit;

  return (
    <div className="content">
      <div className="between" style={{ marginBottom: 14 }}>
        <h1>Results</h1>
        <label className="field">
          run
          <select value={selected ?? ''}
                  onChange={(e) => { setCurrent(null); onOpenRun(e.target.value); }}>
            {results.map((r) => (
              <option key={r.run_id} value={r.run_id}>
                {r.dataset} — {r.run_id}
              </option>
            ))}
          </select>
        </label>
      </div>

      {error && <div className="note bad">{error}</div>}

      {/* --------------------------------------------- оцінка рівня шуму */}
      {p && current && (
        <section className="card">
          <div className="between">
            <h2>Estimate for “{current.dataset}”</h2>
            {!current.converged && (
              <span className="pill warn">did not converge</span>
            )}
          </div>
          <div className="grid three" style={{ marginTop: 10 }}>
            <div className="metric">
              <span className="label">share of wrong labels ε̂</span>
              <span className="value">{(p.eps_hat * 100).toFixed(1)} %</span>
              <span className="sub">
                interval {(p.eps_lo * 100).toFixed(1)}–{(p.eps_hi * 100).toFixed(1)} %
              </span>
            </div>
            <div className="metric">
              <span className="label">in compounds</span>
              <span className="value">{Math.round(p.eps_hat * current.n)}</span>
              <span className="sub">of {current.n} in the dataset</span>
            </div>
            <div className="metric">
              <span className="label">noise mechanism</span>
              <span className="value" style={{ fontSize: '1.2rem' }}>{p.type_pred}</span>
              <span className="sub">
                {Object.entries(p.type_proba)
                  .sort((a, b) => b[1] - a[1])
                  .map(([k, v]) => `${k} ${(v * 100).toFixed(0)}%`)
                  .join(' · ')}
              </span>
            </div>
          </div>
          {current.dedup?.checked && (current.dedup.n_dropped ?? 0) > 0 && (
            <div className="note" style={{ marginTop: 12 }}>
              <strong>{current.dedup.n_kept} of {current.dedup.n_before} compounds
              </strong>{' '}
              were diagnosed: {current.dedup.n_dropped} were removed because they
              already occur in the data this model was trained on. The estimate
              above describes the remainder, not the dataset as uploaded.
            </div>
          )}
          <div className="note" style={{ marginTop: 12 }}>
            <strong>{p.type_pred}</strong>
            {' — '}
            {TYPE_NAME[p.type_pred]
              ?? 'mechanism taken from the probability distribution'}.
            {p.arch && <> Estimated by architecture <code>{p.arch}</code>.</>}
          </div>
          {!current.converged && (
            <div className="note warn">
              The two-stage procedure did not reach the required precision
              within the allowed number of iterations. Treat the estimate as
              having a wider interval: the iteration history below shows how
              far it had settled.
            </div>
          )}
        </section>
      )}

      {/* ------------------------------------------ історія ітерацій */}
      {current && current.history.length > 0 && (
        <section className="card">
          <h2>How the two-stage procedure ran</h2>
          <p className="hint">
            Stage 1 gives a rough estimate from unnormalised features. Each
            iteration then removes the most suspicious compounds, retrains the
            ensemble on what remains, and refines the estimate against the
            baseline profile this produces.
          </p>
          <table>
            <thead>
              <tr>
                <th>Iteration</th><th className="num">ε̂</th>
                <th className="num">before damping</th>
                <th className="num">removed</th>
                <th>type distribution</th>
              </tr>
            </thead>
            <tbody>
              {current.history.map((h, i) => (
                <tr key={i}>
                  <td>{h.stage === 0 ? 'stage 1' : `${h.stage}`}</td>
                  <td className="num">{fmt(h.eps_hat, 4)}</td>
                  <td className="num">{h.eps_raw !== undefined ? fmt(h.eps_raw, 4) : '—'}</td>
                  <td className="num">{h.n_removed !== undefined ? h.n_removed : '—'}</td>
                  <td className="hint">
                    {['SYM', 'ASYM', 'STRUCT', 'IDN']
                      .filter((t) => h[t] !== undefined)
                      .map((t) => `${t} ${((h[t] ?? 0) * 100).toFixed(0)}%`)
                      .join(' · ')}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </section>
      )}

      {/* --------------------------------------------- підозрілі кластери */}
      <section className="card">
        <h2>Suspicious clusters — {clusters.length}</h2>
        <p className="hint">
          Clusters of similar structures where suspicion is concentrated more
          than chance allows. Significance comes from a permutation test
          corrected for multiple comparisons. Click a row to see its members.
        </p>
        {clusters.length === 0 ? (
          <p className="empty">
            No cluster shows an excess concentration of suspicion.
          </p>
        ) : (
          <div className="scroll">
            <table>
              <thead>
                <tr>
                  <th>Cluster</th><th className="num">Size</th>
                  <th className="num">Mean suspicion</th>
                  <th className="num">Enrichment</th>
                  <th className="num">p (corrected)</th>
                  <th>Common substructure</th>
                </tr>
              </thead>
              <tbody>
                {clusters.map((c) => (
                  <Fragment key={c.cluster}>
                    <tr className={open === c.cluster ? 'selected' : ''}
                        onClick={() => void toggleCluster(c.cluster)}
                        style={{ cursor: 'pointer' }}>
                      <td>{open === c.cluster ? '▾' : '▸'} {c.cluster}</td>
                      <td className="num">{c.size}</td>
                      <td className="num">{fmt(c.s_mean, 3)}</td>
                      <td className="num">
                        {c.enrichment !== null ? `×${c.enrichment.toFixed(2)}` : '—'}
                      </td>
                      <td className="num">{fmt(c.p_adj, 4)}</td>
                      <td><code className="hint">{c.mcs_smarts || '—'}</code></td>
                    </tr>
                    {open === c.cluster && (
                      <tr>
                        <td colSpan={6} style={{ background: 'var(--surface-2)' }}>
                          <ClusterMembers rows={members[c.cluster]} />
                        </td>
                      </tr>
                    )}
                  </Fragment>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>

      {/* ---------------------------------- рисунок 4.11: оцінки за наборами */}
      <section className="card">
        <h2>Estimates across the reference datasets</h2>
        <p className="hint" style={{ marginTop: 0 }}>
          Every dataset diagnosed so far, side by side. It is the context for the
          number above: how large an ε̂ is normal here, and how wide the
          interval usually comes out.</p>
        <FigDatasetEstimates />
      </section>

      {/* -------------------------------------------------- перелік сполук */}
      <section className="card">
        <div className="between">
          <h2>Compounds flagged as suspicious</h2>
          {selected && (
            <a className="btn" href={api.auditCsvUrl(selected)} download>
              Download CSV
            </a>
          )}
        </div>
        <div className="row" style={{ margin: '8px 0 12px' }}>
          <label className="field">
            priority tier
            <select value={tier} onChange={(e) => setTier(e.target.value)}>
              {TIERS.map((t) => <option key={t.id} value={t.id}>{t.label}</option>)}
            </select>
          </label>
          <label className="field" style={{ flex: 1, minWidth: 200 }}>
            search
            <input type="search" value={query} placeholder="identifier or SMILES"
                   onChange={(e) => setQuery(e.target.value)} />
          </label>
        </div>
        {Object.keys(s).length > 0 && (
          <div className="grid three" style={{ marginBottom: 12 }}>
            <Stat label="high priority" value={s.n_high} />
            <Stat label="medium priority" value={s.n_medium} />
            <Stat label="label change suggested" value={s.n_flip_suggested} />
          </div>
        )}
        <div className="scroll">
          <table>
            <thead>
              <tr>
                <th className="num">#</th>
                <th>Compound</th>
                <th>Structure</th>
                <th className="num">Label</th>
                <th className="num">Suspicion</th>
                <th>Tier</th>
                <th className="num">Cluster</th>
                <th>Reasons</th>
              </tr>
            </thead>
            <tbody>
              {rows.map((r) => (
                <tr key={String(r.cid)}>
                  <td className="num">{r.rank ?? '—'}</td>
                  <td><code>{String(r.cid)}</code></td>
                  <td>
                    <img src={api.moleculeUrl(r.smiles)} alt={r.smiles}
                         title={r.smiles} width={110} height={74}
                         loading="lazy"
                         style={{ background: 'var(--surface-2)', borderRadius: 4 }} />
                  </td>
                  <td className="num">
                    {r.label}
                    {r.label_flip && (
                      <span className="pill warn" style={{ marginLeft: 6 }}>
                        → {r.suggested_label}
                      </span>
                    )}
                  </td>
                  <td className="num">{fmt(r.s_noisy, 3)}</td>
                  <td>
                    <span className={`pill ${r.tier === 'high' ? 'bad'
                      : r.tier === 'medium' ? 'warn' : ''}`}>
                      {r.tier ?? '—'}
                    </span>
                  </td>
                  <td className="num">
                    {r.cluster ?? '—'}
                    {r.in_suspicious_cluster && ' ●'}
                  </td>
                  <td className="hint">{r.reasons || '—'}</td>
                </tr>
              ))}
              {rows.length === 0 && (
                <tr><td colSpan={8}><p className="empty">
                  No compounds match these filters.
                </p></td></tr>
              )}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
}

function ClusterMembers({ rows }: { rows: AuditRow[] | undefined }) {
  if (rows === undefined) return <p className="hint">loading…</p>;
  if (rows.length === 0) return <p className="hint">members unavailable</p>;
  return (
    <div className="row" style={{ padding: '8px 0' }}>
      {rows.slice(0, 18).map((r) => (
        <figure key={String(r.cid)} style={{ margin: 0, textAlign: 'center' }}>
          <img src={api.moleculeUrl(r.smiles)} alt={r.smiles} title={r.smiles}
               width={104} height={70} loading="lazy"
               style={{ background: 'var(--surface)', borderRadius: 4 }} />
          <figcaption className="hint mono" style={{ fontSize: '0.78em' }}>
            {String(r.cid)} · {fmt(r.s_noisy, 2)}
          </figcaption>
        </figure>
      ))}
    </div>
  );
}

function Stat({ label, value }: { label: string; value: number | undefined }) {
  return (
    <div className="metric">
      <span className="label">{label}</span>
      <span className="value">{value ?? '—'}</span>
    </div>
  );
}

function fmt(v: number | null | undefined, digits = 3): string {
  return typeof v === 'number' && Number.isFinite(v) ? v.toFixed(digits) : '—';
}
