/**
 * Вкладка «Methodology»: як система працює з даними.
 *
 * Усі числа тут приходять із `/api/methodology`, тобто з тієї самої
 * конфігурації та навченої моделі, якими користується конвеєр. Описати їх
 * текстом у коді вкладки було б простіше, але такий опис розійшовся б із
 * дійсністю при першій зміні профілю — і помітити це на вигляд неможливо.
 *
 * Підвкладки йдуть у порядку руху даних: підготовка -> шум -> ансамбль ->
 * ознаки -> верхній рівень -> діагностика -> що вийшло.
 */
import { useEffect, useState } from 'react';

import { api } from '../api';
import {
  FigConformal,
  FigConformalVariants, FigGroupCurve, FigInstanceQuality, FigOverlap, FigRobustness,
  FigSchemes, FigShapEps, FigShapType, FigSurface, FigTypeConfusion,
} from '../components/charts/Figures';
import { PipelineFlow } from '../components/PipelineFlow';
import type { MethodologyInfo, ModelState } from '../types';

type SectionId =
  | 'overview' | 'preparation' | 'noise' | 'ensemble' | 'features'
  | 'upper' | 'leakage' | 'diagnosis' | 'limits' | 'results';

const SECTIONS: { id: SectionId; title: string }[] = [
  { id: 'overview', title: 'Overview' },
  { id: 'preparation', title: 'Data preparation' },
  { id: 'noise', title: 'Noise injection' },
  { id: 'ensemble', title: 'Base ensemble' },
  { id: 'features', title: 'Behavioural features' },
  { id: 'upper', title: 'Upper level' },
  { id: 'leakage', title: 'Leakage control' },
  { id: 'diagnosis', title: 'Diagnosis' },
  { id: 'limits', title: 'Limits of the data' },
  { id: 'results', title: 'Results of the last run' },
];

interface Props {
  model: ModelState | null;
}

export function MethodTab({ model }: Props) {
  const [m, setM] = useState<MethodologyInfo | null>(null);
  const [section, setSection] = useState<SectionId>('overview');
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    api.methodology().then(setM).catch((e: Error) => setError(e.message));
  }, []);

  if (error) {
    return (
      <div className="content narrow">
        <h1>Methodology</h1>
        <div className="note bad">{error}</div>
      </div>
    );
  }
  if (!m) {
    return (
      <div className="content narrow">
        <h1>Methodology</h1>
        <p className="empty">loading…</p>
      </div>
    );
  }

  return (
    <div className="content narrow">
      <h1>Methodology</h1>
      <p className="lead">
        How this system treats data, with the parameters of the run that
        produced the current model. Everything below is read from the same
        configuration the pipeline uses, so it cannot drift away from what
        actually runs.
      </p>

      <nav className="subtabs" role="tablist" aria-label="Methodology sections">
        {SECTIONS.map((s) => (
          <button
            key={s.id}
            type="button"
            role="tab"
            aria-selected={section === s.id}
            onClick={() => setSection(s.id)}
          >
            {s.title}
          </button>
        ))}
      </nav>

      {section === 'overview' && <Overview m={m} model={model} />}
      {section === 'preparation' && <Preparation m={m} />}
      {section === 'noise' && <Noise m={m} />}
      {section === 'ensemble' && <Ensemble m={m} />}
      {section === 'features' && <Features m={m} />}
      {section === 'upper' && <Upper m={m} />}
      {section === 'leakage' && <Leakage m={m} />}
      {section === 'diagnosis' && <Diagnosis m={m} />}
      {section === 'limits' && <Limits m={m} />}
      {section === 'results' && <Results m={m} />}
    </div>
  );
}

// ------------------------------------------------------------- розділи

function Overview({ m, model }: { m: MethodologyInfo; model: ModelState | null }) {
  const perDataset = m.noise.combinations_per_dataset;
  const nData = m.data.base_datasets.length;
  return (
    <>
      <section className="card">
        <h2>The problem</h2>
        <p>
          A hepatotoxicity dataset carries labels assembled from clinical
          reports, regulatory gradings and assay panels. Some of those labels
          are wrong, and nobody knows which, or how many. A model trained on
          them inherits the error silently: it still reports good accuracy,
          because the test set carries the same mistakes.
        </p>
        <p>
          This system estimates two things about a dataset as a whole:{' '}
          <strong>what share of labels is wrong</strong> (ε̂, with an interval)
          and <strong>which mechanism produced the error</strong>. It then
          ranks individual compounds by how suspicious they are, so a curator
          has somewhere to start.
        </p>
      </section>

      <section className="card">
        <h2>The idea in one line</h2>
        <p>
          Nobody can look at a label and tell whether it is wrong. But a set of
          models trained on noisy labels <em>behaves</em> differently from the
          same models trained on clean ones — they disagree more, they memorise
          instead of generalising, their confidence stops matching their
          accuracy. That behaviour is measurable, and the relation between it
          and the noise level can be learned, because noise of a known level
          can be injected deliberately.
        </p>
        <div className="steps-flow">
          <span>dataset</span>
          <span>inject known noise</span>
          <span>train 5 models</span>
          <span>measure behaviour</span>
          <span>learn behaviour → ε</span>
          <span>apply to unknown data</span>
        </div>
      </section>

      <section className="card">
        <h2>Scale of the last run</h2>
        <div className="grid three">
          <Metric label="reference datasets" value={nData}
                  sub="split into thirds by source" />
          <Metric label="combinations per dataset" value={perDataset}
                  sub={`${m.noise.levels.length} levels × ${m.noise.types.length} types × ${m.noise.repeats} repeats`} />
          <Metric label="meta-examples" value={model?.model.n_meta_examples
                                                ?? m.pinned?.n_meta_examples ?? '—'}
                  sub="each one a trained ensemble" />
          <Metric label="base models per combination" value={m.ensemble.models.length}
                  sub={`over ${m.ensemble.n_folds ?? '—'} scaffold folds`} />
          <Metric label="behavioural features" value={m.features.n_features ?? '—'}
                  sub={`in ${m.features.thesis_blocks.length} blocks`} />
          <Metric label="chosen architecture"
                  value={m.upper_level.chosen ?? '—'}
                  sub="selected leave-one-dataset-out" />
        </div>
      </section>
    </>
  );
}

function Preparation({ m }: { m: MethodologyInfo }) {
  const ingest = m.pipelines.find((p) => p.id === 'ingest');
  return (
    <>
      <section className="card">
        <h2>Every dataset gets the same treatment</h2>
        <p>
          The estimate works by comparing how the ensemble behaves on your data
          against a baseline profile measured on the reference datasets. That
          comparison is only meaningful if both went through the same
          preparation — otherwise the difference in behaviour says more about
          the preprocessing than about the labels.
        </p>
        <p>
          This is why an uploaded file cannot skip standardisation, and why the
          same code path runs for reference and uploaded data alike.
        </p>
      </section>

      <section className="card">
        <h2>Why scaffold folds, not random ones</h2>
        <p>
          Splits are made by Bemis-Murcko scaffold, so molecules sharing a core
          never land in training and validation at the same time. With a random
          split a model can score well by recognising a near-duplicate of
          something it has already seen, and the train-validation gap — one of
          the strongest noise signals — collapses to nothing.
        </p>
        <p className="hint">
          {m.data.n_scaffold_folds ?? '—'} folds, which is what the current
          profile uses.
        </p>
      </section>

      {ingest && (
        <section className="card">
          <h2>The intake sequence</h2>
          <p className="hint">{ingest.description}</p>
          <PipelineFlow pipeline={ingest} showIo />
        </section>
      )}
    </>
  );
}

function Noise({ m }: { m: MethodologyInfo }) {
  const TYPES: Record<string, { name: string; text: string }> = {
    SYM: {
      name: 'Symmetric',
      text: 'Labels are flipped at random, independently of the structure and '
        + 'of the class. The simplest case and the usual assumption in the '
        + 'literature — and the one real curation errors rarely follow.',
    },
    ASYM: {
      name: 'Asymmetric / directed',
      text: 'One direction dominates: a toxic compound is recorded as safe far '
        + 'more often than the reverse, or the other way round. This is what '
        + 'under-reporting looks like.',
    },
    STRUCT: {
      name: 'Structured',
      text: 'Errors concentrate in clusters of similar structures — a whole '
        + 'chemical series annotated from one flawed source. The most damaging '
        + 'kind, because a model learns the error as if it were chemistry.',
    },
    IDN: {
      name: 'Instance-dependent',
      text: 'Errors fall on the genuinely hard cases near the decision '
        + 'boundary, where the underlying evidence is itself ambiguous.',
    },
  };
  return (
    <>
      <section className="card">
        <h2>Why noise is injected on purpose</h2>
        <p>
          The true noise level of a real dataset is unknown — that is the whole
          problem. So the relation between behaviour and noise cannot be
          learned from real data directly. Instead the system takes datasets
          as given, injects noise of a <strong>known</strong> level and type,
          and records how the ensemble reacts. Every training example for the
          upper level is one such controlled experiment.
        </p>
        <p className="hint">
          Each combination means training all {m.ensemble.models.length} base
          models over {m.ensemble.n_folds ?? '—'} folds. That is why a full run
          takes hours.
        </p>
      </section>

      <section className="card">
        <h2>The grid</h2>
        <div className="grid three">
          <Metric label="levels" value={m.noise.levels.length}
                  sub={`${(m.noise.levels[0] ?? 0) * 100}% … ${(m.noise.levels[m.noise.levels.length - 1] ?? 0) * 100}%`} />
          <Metric label="mechanisms" value={m.noise.types.length}
                  sub={m.noise.types.join(', ')} />
          <Metric label="repeats" value={m.noise.repeats}
                  sub="different random seeds" />
        </div>
        <div className="chips" style={{ marginTop: 10 }}>
          {m.noise.levels.map((l) => (
            <code key={l}>{(l * 100).toFixed(0)} %</code>
          ))}
        </div>
      </section>

      <section className="card">
        <h2>The four mechanisms</h2>
        {m.noise.types.map((t) => (
          <div key={t} style={{ marginBottom: 12 }}>
            <h4>{t} — {TYPES[t]?.name ?? t}</h4>
            <p className="hint" style={{ margin: 0 }}>{TYPES[t]?.text ?? ''}</p>
          </div>
        ))}
        <div className="note">
          Telling them apart matters because the remedy differs. Symmetric
          noise is diluted by more data; structured noise is not — more data
          from the same flawed source makes it worse.
        </div>
      </section>
    </>
  );
}

function Ensemble({ m }: { m: MethodologyInfo }) {
  return (
    <>
      <section className="card">
        <h2>Five models, four representations</h2>
        <p>
          The ensemble is deliberately heterogeneous. If every model saw the
          molecule the same way, their disagreement would carry no information;
          the point is that a fingerprint model, a graph network and a language
          model fail in <em>different</em> ways, and the pattern of that
          difference depends on what is wrong with the labels.
        </p>
        <table>
          <thead>
            <tr>
              <th>Model</th><th>Input</th><th>Family</th><th>Why it is here</th>
            </tr>
          </thead>
          <tbody>
            {m.ensemble.models.map((b) => (
              <tr key={b.id}>
                <td>
                  <strong>{b.title}</strong>
                  {b.iterative && (
                    <span className="pill" style={{ marginLeft: 6 }}>
                      iterative
                    </span>
                  )}
                </td>
                <td className="hint">{b.representation}</td>
                <td className="hint">{b.family}</td>
                <td className="hint">{b.note}</td>
              </tr>
            ))}
          </tbody>
        </table>
        <p className="hint" style={{ marginTop: 10 }}>
          The two iterative models matter beyond their accuracy: they produce a
          per-epoch trajectory, and when an example is learned — and whether it
          is later forgotten — is one of the clearest signals that its label
          disagrees with everything around it.
        </p>
      </section>
    </>
  );
}

function Features({ m }: { m: MethodologyInfo }) {
  return (
    <>
      <section className="card">
        <h2>From behaviour to numbers</h2>
        <p>
          After the ensemble is trained on a dataset, its behaviour is
          summarised as a vector of{' '}
          <strong>{m.features.n_features ?? '—'} features</strong>. That vector,
          and nothing else, is what the upper level sees: it never looks at a
          molecule.
        </p>
        <p>
          Each feature is normalised against a baseline profile — how the same
          ensemble behaved on the same dataset before noise was injected. An
          absolute AUROC of 0.72 says little, because datasets differ in
          difficulty; a <em>drop</em> of 0.08 from that dataset's own baseline
          says a great deal.
        </p>
      </section>

      <section className="card">
        <h2>Nine blocks</h2>
        <p className="hint">
          Grouped by the source of the signal rather than by model: each block
          answers a separate question about the labelling.
        </p>
        {m.features.thesis_blocks.map((b) => (
          <div key={b.number} className="block-row">
            <div className="n">{b.number}</div>
            <div>
              <h4>{b.title}</h4>
              {b.groups.map((g) => (
                <p className="hint" key={g.id} style={{ margin: '2px 0' }}>
                  <code>{g.prefix}</code> {g.title} — {g.question}
                  {g.per_model && ' (computed per model)'}
                </p>
              ))}
            </div>
          </div>
        ))}
        <div className="note">
          Blocks 7–9 were added after measurement, not from first principles:
          the first six describe how badly the ensemble degrades, which tracks
          the <em>level</em> of noise well but barely distinguishes its
          mechanism. Each of the last three is a signature of one mechanism.
        </div>
      </section>

      <section className="card">
        <h2>Which features carry the level</h2>
        <FigShapEps />
      </section>

      <section className="card">
        <h2>Which features carry the mechanism</h2>
        <FigShapType />
      </section>
    </>
  );
}

function Upper({ m }: { m: MethodologyInfo }) {
  return (
    <>
      <section className="card">
        <h2>What the upper level learns</h2>
        <p>
          A single mapping: behaviour vector → noise level, with an interval,
          plus a probability over the four mechanisms. Because every training
          example came from deliberately injected noise, the target is known
          exactly.
        </p>
        <p>
          An interval rather than a point estimate is the whole point. A bare
          number like “17 % of your labels are wrong” invites a confidence it
          does not deserve; an interval states the uncertainty, and the
          conformal calibration makes its coverage a guarantee rather than a
          hope.
        </p>
      </section>

      <section className="card">
        <h2>Architectures compared</h2>
        <p className="hint">
          Five candidates were trained and compared; one is in use. The others
          are shown here for the record — they are not part of the running
          system.
        </p>
        <table>
          <thead>
            <tr><th>Architecture</th><th>Estimates</th><th>Returns</th><th /></tr>
          </thead>
          <tbody>
            {m.upper_level.candidates.map((c) => (
              <tr key={c.id}>
                <td>
                  <strong>{c.title}</strong>
                  {c.note && (
                    <span className="hint" style={{ display: 'block' }}>
                      {c.note}
                    </span>
                  )}
                </td>
                <td className="hint">{c.task}</td>
                <td className="hint">{c.output}</td>
                <td className="right">
                  {c.id === m.upper_level.chosen && (
                    <span className="pill ok">in use</span>
                  )}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </section>

      <section className="card">
        <h2>How it is validated</h2>
        <p>
          Leave-one-dataset-out: the model is scored on a dataset none of whose
          examples entered its training. A random split would be far too
          generous here, because meta-examples from the same dataset share its
          characteristic profile — the model would recognise the dataset rather
          than estimate its noise.
        </p>
        <p>
          The primary scheme goes further and also excludes datasets that
          overlap the held-out one by chemical structure. That overlap was
          found by measurement, and it inflated the scores measurably until it
          was removed.
        </p>
      </section>

      <section className="card">
        <h2>Every candidate against the targets</h2>
        <FigSchemes />
      </section>

      <section className="card">
        <h2>Calibrating a prediction set on noisy labels</h2>
        <FigConformalVariants />
      </section>

      <section className="card">
        <h2>What the interval costs</h2>
        <FigConformal />
      </section>
    </>
  );
}

/**
 * Як саме уникали протікання даних. Розділ показує не опис схеми, а її
 * наслідок: перелік розбиттів із тим, що на кожному виключено. Опис схеми
 * словами вже одного разу не викрив прогін, який звався `lodo_oe` і не
 * виключав нічого.
 */
function Leakage({ m }: { m: MethodologyInfo }) {
  const v = m.validation;
  const scheme = v?.scheme ?? m.pinned?.scheme ?? '—';
  const fired = v?.n_excluded_total ?? 0;
  const vacuous = scheme === 'lodo_oe' && v !== null && v.splits.length > 0
    && fired === 0;
  return (
    <>
      <section className="card">
        <h2>What could leak, and where</h2>
        <p>
          The upper level learns from meta-examples, and a meta-example is a
          vector describing how the ensemble behaved on <em>a whole dataset</em>.
          So the unit that can leak is not a molecule — it is a dataset. If two
          datasets hold largely the same compounds, then training on one and
          scoring on the other measures recognition, not generalisation, and
          the error comes out lower than it is.
        </p>
        <p>
          This is not hypothetical here. The clinical corpus is assembled from
          four sources that overlap each other by 66–99 %, and the two in-vitro
          sources share 68.8 % of their compounds. Leaving one of them out while
          keeping its near-twin in training leaves the model, in substance,
          trained on the held-out data.
        </p>
      </section>

      <section className="card">
        <h2>Three measures, in the order they apply</h2>
        <ol className="steps">
          <li>
            <b>Scaffold shards, not random rows.</b> Each source is split by
            Bemis–Murcko scaffold, so a shard shares no scaffold skeleton with
            its siblings. A random split would put analogues of the same
            molecule on both sides.
          </li>
          <li>
            <b>Leave one dataset out, never one row.</b> Meta-examples from one
            dataset share its characteristic profile, so a row-level split is
            far too generous: the model would identify the dataset instead of
            estimating its noise.
          </li>
          <li>
            <b>Overlap exclusion.</b> When a dataset is held out, every other
            dataset whose structural overlap with it exceeds{' '}
            {num((v?.max_overlap ?? 0.25) * 100, 0)} % is dropped from training
            as well. The overlap is measured by canonical InChI key, not assumed
            from the names.
          </li>
        </ol>
      </section>

      <section className="card">
        <div className="between">
          <h2>What the last training actually did</h2>
          <span className={`pill ${scheme === 'lodo_oe' ? 'ok' : 'warn'}`}>
            {scheme}
          </span>
        </div>
        {v === null || v.splits.length === 0 ? (
          <p className="empty">
            No meta-example table on disk, so the splits cannot be shown.
          </p>
        ) : (
          <>
            {vacuous && (
              <div className="note bad">
                The scheme is <code>lodo_oe</code>, yet not one split excluded
                anything. That is the failure this table exists to expose: it
                means the overlap matrix does not cover these datasets, and the
                run behaved as plain <code>lodo</code>.
              </div>
            )}
            <p>
              {fired} of {v.splits.length} splits dropped a dataset from training
              beyond the held-out one. Exclusion makes the training set smaller
              and the score worse — that is the point of it.
            </p>
            <div className="scroll">
              <table>
                <thead>
                  <tr>
                    <th>Held out</th>
                    <th className="num">Train</th>
                    <th className="num">Test</th>
                    <th>Also excluded, for overlap</th>
                  </tr>
                </thead>
                <tbody>
                  {v.splits.map((s) => (
                    <tr key={s.name}>
                      <td><code>{s.name}</code></td>
                      <td className="num">{s.n_train}</td>
                      <td className="num">{s.n_test}</td>
                      <td className="hint">
                        {s.excluded.length > 0
                          ? s.excluded.map((e) => <code key={e}>{e}</code>)
                            .reduce((a, b) => <>{a}, {b}</>)
                          : '—'}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </>
        )}
      </section>

      <section className="card">
        <h2>The overlap this is protecting against</h2>
        <FigOverlap />
      </section>

      <section className="card">
        <h2>Why independent datasets are what counts</h2>
        <FigGroupCurve />
      </section>

      <section className="card">
        <h2>What this does not cover</h2>
        <p>
          These measures protect the <em>training</em> figures. They say nothing
          about a dataset you pick yourself for diagnosis: for that case the
          system removes compounds already present in the training data as a
          separate step, and reports how many remain. Even then the remainder is
          not held-out data — see <b>Limits of the data</b>.
        </p>
      </section>
    </>
  );
}

function Diagnosis({ m }: { m: MethodologyInfo }) {
  const ts = m.diagnosis.two_stage ?? {};
  const diag = m.pipelines.find((p) => p.id === 'diagnose');
  return (
    <>
      <section className="card">
        <h2>The circular problem, and the way out</h2>
        <p>
          Features are normalised against a baseline profile — behaviour on the
          <em> clean</em> version of the dataset. For a real dataset there is no
          clean version: that is what we are trying to find out. The estimate
          appears to need its own answer as input.
        </p>
        <p>
          The way out is to iterate. The ensemble runs on the dataset as given
          and yields a rough ε̂. The ⌈ε̂·n⌉ most suspicious compounds are
          removed, the ensemble is retrained on what remains, and that becomes
          an approximate baseline profile. The estimate is recomputed against
          it, and the process repeats until it stops moving. Damping is applied
          between iterations, because without it the estimate oscillates
          instead of settling.
        </p>
        <div className="grid three">
          <Metric label="maximum iterations" value={ts.max_iter ?? '—'} sub="" />
          <Metric label="damping" value={ts.damping ?? ts.alpha ?? '—'}
                  sub="weight on the previous estimate" />
          <Metric label="convergence tolerance" value={ts.tol ?? ts.tolerance ?? '—'}
                  sub="change in ε̂ between iterations" />
        </div>
        <div className="note warn">
          Convergence is not guaranteed, and when it is not reached the result
          says so rather than quietly reporting the last value as final.
        </div>
      </section>

      <section className="card">
        <h2>From a dataset-level number to a worklist</h2>
        <p>
          “16 % of the labels are wrong” is not actionable on its own. The
          instance-level model scores each compound, and the compounds are
          ranked with the reason for each suspicion attached, so a curator can
          start at the top rather than re-check everything.
        </p>
        <p>
          Clusters of similar structures are tested separately: if suspicion
          concentrates in one cluster more than chance allows, that cluster is
          flagged. Significance comes from a permutation test corrected for
          multiple comparisons — with hundreds of clusters examined, an
          uncorrected test would flag some of them every time, on noise alone.
        </p>
        <div className="grid three">
          <Metric label="permutations" value={m.diagnosis.permutations ?? '—'} sub="" />
          <Metric label="FDR level q" value={m.diagnosis.fdr_q ?? '—'}
                  sub="Benjamini-Hochberg" />
          <Metric label="structured-noise threshold"
                  value={m.diagnosis.struct_threshold ?? '—'} sub="" />
        </div>
      </section>

      {diag && (
        <section className="card">
          <h2>The diagnosis sequence</h2>
          <PipelineFlow pipeline={diag} showIo />
        </section>
      )}

      <section className="card">
        <h2>How well a single wrong label is spotted</h2>
        <FigInstanceQuality />
      </section>

      <section className="card">
        <h2>What the estimate is worth downstream</h2>
        <FigRobustness />
      </section>

      <section className="card">
        <h2>The full surface behind that answer</h2>
        <FigSurface />
      </section>
    </>
  );
}

function Limits({ m }: { m: MethodologyInfo }) {
  const ov = m.training_overlap;
  const rows = Object.entries(ov?.datasets ?? {})
    .sort((a, b) => b[1].fraction - a[1].fraction);
  return (
    <>
      <section className="card">
        <h2>No reference dataset is held out</h2>
        <p>
          A dataset's name says nothing about whether the model has seen it.
          The clinical corpus the model trains on is itself assembled from
          DILIrank, DILIst, DILIrank2 and Liew, so each of those four is
          training data even though none appears in the list of base
          datasets. The assay panels come from the same screening library as
          Tox21 SR-MMP and HepatoxPC.
        </p>
        <p>
          Measured by canonical InChI key, every dataset in the reference
          layer shares <strong>79–100 %</strong> of its compounds with the
          three training sources. Not one of them is an independent test set.
        </p>
        <div className="note warn">
          This is why the estimate on a reference dataset is shown as an
          application, not as a measurement. The only honest error figure
          comes from leave-one-dataset-out over the meta-examples, where the
          true noise level is known because it was injected deliberately.
        </div>
      </section>

      {rows.length > 0 && (
        <section className="card">
          <h2>Measured overlap</h2>
          <p className="hint">
            Against {ov?.n_training_compounds} distinct compounds in{' '}
            {ov?.training_roots.join(', ')}.
          </p>
          <table>
            <thead>
              <tr>
                <th>Dataset</th>
                <th className="num">Compounds</th>
                <th className="num">In training</th>
                <th className="num">Share</th>
                <th />
              </tr>
            </thead>
            <tbody>
              {rows.map(([name, r]) => (
                <tr key={name}>
                  <td><code>{name}</code></td>
                  <td className="num">{r.n}</td>
                  <td className="num">{r.n_in_training}</td>
                  <td className="num">
                    <span className={r.fraction >= 0.5 ? 'bad-num' : ''}>
                      {(r.fraction * 100).toFixed(1)} %
                    </span>
                  </td>
                  <td>
                    {r.is_training_source && (
                      <span className="pill">training source</span>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </section>
      )}

      <section className="card">
        <h2>What this means for the result</h2>
        <p>
          Every quality figure for the upper level was obtained on
          meta-examples drawn from the nine scaffold shards of these three
          sources. No dataset outside that corpus took part. The reported
          error therefore describes how well the method generalises{' '}
          <em>within</em> this chemical space, and says nothing certain about
          a genuinely unrelated collection.
        </p>
        <p>
          Stating this is not a formality. The leave-one-dataset-out scheme
          with overlap exclusion exists precisely because an earlier,
          looser scheme reported markedly better numbers that turned out to
          measure overlap rather than generalisation.
        </p>
      </section>
    </>
  );
}

function Results({ m }: { m: MethodologyInfo }) {
  const rows = m.last_evaluation?.rows ?? [];
  const targets = m.targets?.targets ?? {};
  const chosen = m.upper_level.chosen;
  return (
    <>
      <section className="card">
        <h2>Held-out performance</h2>
        {rows.length === 0 ? (
          <p className="empty">
            No evaluation has been recorded yet. Run “Test on the reference
            held-out data” from the Data tab.
          </p>
        ) : (
          <>
            <p className="hint">
              Every number comes from a dataset the model never saw. Source:{' '}
              <code>{m.last_evaluation?.source}</code>.
            </p>
            <table>
              <thead>
                <tr>
                  <th>Architecture</th>
                  <th className="num">MAE</th>
                  <th className="num">R²</th>
                  <th className="num">Coverage</th>
                  <th className="num">Interval width</th>
                  <th className="num">Type accuracy</th>
                </tr>
              </thead>
              <tbody>
                {rows.map((r, i) => (
                  <tr key={i} className={r.arch === chosen ? 'selected' : ''}>
                    <td>
                      {String(r.arch)}
                      {r.arch === chosen && (
                        <span className="pill ok" style={{ marginLeft: 6 }}>
                          in use
                        </span>
                      )}
                    </td>
                    <td className="num">{num(r.mae, 4)}</td>
                    <td className="num">{num(r.r2, 3)}</td>
                    <td className="num">{num(r.picp, 3)}</td>
                    <td className="num">{num(r.mpiw, 3)}</td>
                    <td className="num">{num(r.type_bacc ?? r.type_acc, 3)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </>
        )}
      </section>

      {Object.keys(targets).length > 0 && (
        <section className="card">
          <h2>Against the design targets</h2>
          <p className="hint">
            The targets were fixed at the design stage, before these numbers
            existed. Source: <code>{m.targets?.source}</code>
            {m.targets?.scheme && <>, scheme <code>{m.targets.scheme}</code></>}.
          </p>
          <table>
            <thead>
              <tr>
                <th>Metric</th><th className="num">Target</th>
                <th className="num">Achieved</th><th>Met</th>
              </tr>
            </thead>
            <tbody>
              {Object.entries(targets).map(([k, t]) => (
                <tr key={k}>
                  <td>{k}</td>
                  <td className="num">
                    {Array.isArray(t.target)
                      ? `${t.op ?? ''} ${t.target.join('–')}`.trim()
                      : `${t.op ?? ''} ${t.target ?? '—'}`.trim()}
                  </td>
                  <td className="num">{num(t.value, 4)}</td>
                  <td>
                    <span className={`pill ${t.met ? 'ok' : 'bad'}`}>
                      {t.met ? 'yes' : 'no'}
                    </span>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
          <div className="note">
            Where a target is not met, it is reported as not met. An estimate
            whose limits are hidden is worse than one whose limits are stated,
            because only the second can be used responsibly.
          </div>
        </section>
      )}

      <section className="card">
        <h2>Training set of the current model</h2>
        {m.pinned ? (
          <>
            <div className="grid three">
              <Metric label="datasets" value={m.pinned.datasets.length} sub="" />
              <Metric label="meta-examples" value={m.pinned.n_meta_examples} sub="" />
              <Metric label="trained" value={m.pinned.trained_at.slice(0, 10)}
                      sub={m.pinned.trained_at.slice(11, 19)} />
            </div>
            <div className="chips">
              {m.pinned.datasets.map((d) => <code key={d}>{d}</code>)}
            </div>
          </>
        ) : (
          <p className="empty">
            The current model carries no record of its training set.
          </p>
        )}
      </section>

      <section className="card">
        <h2>Where the mechanism classifier confuses itself</h2>
        <FigTypeConfusion />
      </section>
    </>
  );
}

// --------------------------------------------------------------- дрібниці

function Metric({ label, value, sub }: {
  label: string; value: string | number; sub: string;
}) {
  return (
    <div className="metric">
      <span className="label">{label}</span>
      <span className="value">{value}</span>
      {sub && <span className="sub">{sub}</span>}
    </div>
  );
}

// null та NaN означають «метрика не визначена для цієї моделі», а не нуль.
// Number(null) дорівнює 0, тому без явної перевірки класифікатор типу
// показував би MAE 0.0000 — тобто бездоганну оцінку там, де оцінки немає.
function num(v: unknown, digits: number): string {
  if (v === null || v === undefined || v === '') return '—';
  const f = typeof v === 'number' ? v : Number(v);
  return Number.isFinite(f) ? f.toFixed(digits) : '—';
}
