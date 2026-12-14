/**
 * Вкладка «Data»: стан навченості, дані для навчання, дані для перевірки.
 *
 * Порядок на екрані відповідає порядку дій. Спершу видно, чи модель навчена
 * й на чому саме, бо від цього залежить, що взагалі має сенс робити далі:
 * діагностувати навчальний набір власною моделлю — те саме, що міряти лінійку
 * нею ж. Далі — навчання, далі — перевірка, і лише потім приймання власного
 * файлу з його вимогами.
 *
 * Перевірка файлу відокремлена від приймання свідомо: обчислення представлень
 * триває хвилини, і запускати їх для файлу, що не проходить вимог, немає сенсу.
 */
import { useCallback, useEffect, useRef, useState } from 'react';

import { ApiError, api } from '../api';
import { PipelineFlow } from '../components/PipelineFlow';
import type {
  Dataset, DatasetContract, DatasetRole, ModelState, Pipeline, Validation,
} from '../types';
import { useRun } from '../useRun';

interface Props {
  model: ModelState | null;
  onRunStarted: (runId: string) => void;
  onChanged: () => void;
  busy: boolean;
}

export function DatasetTab({ model, onRunStarted, onChanged, busy }: Props) {
  const [contract, setContract] = useState<DatasetContract | null>(null);
  const [pipeline, setPipeline] = useState<Pipeline | null>(null);
  const [datasets, setDatasets] = useState<Dataset[]>([]);
  const [validation, setValidation] = useState<Validation | null>(null);
  const [checking, setChecking] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [confirmReset, setConfirmReset] = useState(false);
  const [ingestRun, setIngestRun] = useState<string | null>(null);
  //: Який із двох блоків зараз перевіряє файл — щоб звіт показався під ним.
  const [checkedIn, setCheckedIn] = useState<DatasetRole | null>(null);

  const run = useRun(ingestRun);

  const reload = useCallback(() => {
    api.datasets().then(setDatasets).catch(() => undefined);
    onChanged();
  }, [onChanged]);

  useEffect(() => {
    api.contract().then(setContract).catch((e: Error) => setError(e.message));
    api.pipeline('ingest').then(setPipeline).catch(() => undefined);
    api.datasets().then(setDatasets).catch(() => undefined);
  }, []);

  useEffect(() => {
    if (run.status === 'ok') reload();
  }, [run.status, reload]);

  const act = async <T,>(fn: () => Promise<T>): Promise<T | null> => {
    setError(null);
    setNotice(null);
    try {
      return await fn();
    } catch (e) {
      setError(e instanceof ApiError ? e.message : String(e));
      return null;
    }
  };

  const check = async (file: File, who: DatasetRole) => {
    setChecking(true);
    setCheckedIn(who);
    await act(async () => setValidation(await api.validate(file)));
    setChecking(false);
  };

  const accept = async (file: File, nm: string, who: DatasetRole) => {
    const r = await act(() => api.upload(file, nm, who));
    if (r) {
      setIngestRun(r.run_id);
      onRunStarted(r.run_id);
      setValidation(null);
      setCheckedIn(null);
    }
  };

  const trainReference = () =>
    act(async () => onRunStarted((await api.trainReference()).run_id));

  const testReference = () =>
    act(async () => onRunStarted((await api.evaluateReference()).run_id));

  const diagnose = (dataset: string) =>
    act(async () =>
      onRunStarted((await api.startRun('diagnose', { dataset })).run_id));

  const reset = () =>
    act(async () => {
      const r = await api.resetModel();
      setConfirmReset(false);
      setNotice(r.id
        ? `The trained model was moved to history as ${r.id}. `
          + 'The datasets it was pinned to are free again.'
        : 'Nothing to reset.');
      reload();
    });

  const remove = (n: string) =>
    act(async () => {
      await api.deleteDataset(n);
      reload();
    });

  const limits = contract?.limits;
  const uploaded = datasets.filter((d) => d.source === 'uploaded');
  const reference = datasets.filter((d) => d.source === 'reference');
  const refTrain = reference.filter((d) => d.role === 'train');
  const refTest = reference.filter((d) => d.role === 'test');
  const upTrain = uploaded.filter((d) => d.role === 'train');
  const upTest = uploaded.filter((d) => d.role !== 'train');
  const pin = model?.pinned ?? null;
  const trained = model?.trained ?? false;

  return (
    <div className="content narrow">
      <h1>Data</h1>
      <p className="lead">
        The system estimates what share of the labels in a dataset is likely
        wrong, and which mechanism produced that noise. For the estimate to be
        comparable with the ones it was validated against, every dataset goes
        through exactly the same preparation as the reference ones.
      </p>

      {error && <div className="note bad">{error}</div>}
      {notice && <div className="note ok">{notice}</div>}

      {/* ----------------------------------------------- стан навченості */}
      <section className="card">
        <div className="between">
          <h2>Trained model</h2>
          {trained
            ? <span className="pill ok">trained</span>
            : <span className="pill bad">not trained</span>}
        </div>

        {trained && pin ? (
          <>
            <div className="grid three" style={{ marginTop: 10 }}>
              <div className="metric">
                <span className="label">architecture</span>
                <span className="value" style={{ fontSize: '1.2rem' }}>
                  {pin.arch || model?.model.arch || '—'}
                </span>
                <span className="sub">
                  {model?.model.n_features ?? '—'} behavioural features
                </span>
              </div>
              <div className="metric">
                <span className="label">meta-examples</span>
                <span className="value">{pin.n_meta_examples || '—'}</span>
                <span className="sub">from {pin.datasets.length} datasets</span>
              </div>
              <div className="metric">
                <span className="label">held-out error</span>
                <span className="value">
                  {typeof pin.metrics.mae === 'number'
                    ? Number(pin.metrics.mae).toFixed(4) : '—'}
                </span>
                <span className="sub">MAE, scheme {pin.scheme || '—'}</span>
              </div>
            </div>

            <div className="note" style={{ marginTop: 12 }}>
              <strong>Pinned to its training data.</strong> The model was
              trained on {pin.datasets.length}{' '}
              {pin.source === 'reference' ? 'reference' : 'uploaded'} datasets
              on {pin.trained_at.replace('T', ' ')}. Those datasets are marked
              below and cannot be deleted while the model is pinned to them.
              Diagnosing one of them would measure the model against its own
              training data, so the estimate would mean nothing.
            </div>
            <details style={{ marginTop: 8 }}>
              <summary className="hint">
                Which datasets ({pin.datasets.length})
              </summary>
              <div className="chips">
                {pin.datasets.map((d) => <code key={d}>{d}</code>)}
              </div>
            </details>
          </>
        ) : trained ? (
          <>
            <div className="grid three" style={{ marginTop: 10 }}>
              <div className="metric">
                <span className="label">architecture</span>
                <span className="value" style={{ fontSize: '1.2rem' }}>
                  {model?.model.arch ?? '—'}
                </span>
                <span className="sub">
                  {model?.model.n_features ?? '—'} behavioural features
                </span>
              </div>
              <div className="metric">
                <span className="label">meta-examples</span>
                <span className="value">
                  {model?.model.n_meta_examples ?? '—'}
                </span>
                <span className="sub">recorded in the model file</span>
              </div>
              <div className="metric">
                <span className="label">training set</span>
                <span className="value" style={{ fontSize: '1.2rem' }}>
                  not recorded
                </span>
                <span className="sub">no pin file</span>
              </div>
            </div>
            <div className="note warn" style={{ marginTop: 12 }}>
              <strong>This model predates the training record.</strong> It
              works, but there is no file saying which datasets it was trained
              on, so the system cannot warn you when you diagnose one of them.
              Until it is retrained, treat any estimate on a reference training
              dataset with suspicion: the model may have seen it.
            </div>
          </>
        ) : (
          <p className="empty">
            No model is trained, so nothing can be diagnosed yet. Train on the
            reference data in step 1 below, or upload your own training data.
          </p>
        )}

        {/* Навчання й перевірка живуть у своїх блоках нижче: тут лишається
            тільки те, що стосується самої моделі, а не даних. */}
        <div className="row" style={{ marginTop: 14 }}>
          {trained && !confirmReset && (
            <button type="button" className="btn danger"
                    disabled={busy} onClick={() => setConfirmReset(true)}>
              Reset training
            </button>
          )}
          {confirmReset && (
            <>
              <span className="hint">
                The current model moves to history and its datasets are
                released. Nothing is deleted. Proceed?
              </span>
              <button type="button" className="btn danger" onClick={reset}>
                Yes, reset
              </button>
              <button type="button" className="btn"
                      onClick={() => setConfirmReset(false)}>
                Cancel
              </button>
            </>
          )}
          {(model?.n_history ?? 0) > 0 && (
            <span className="hint">{model?.n_history} model(s) in history</span>
          )}
        </div>
      </section>

      {/* ========================================== БЛОК 1: НАВЧАННЯ ===== */}
      <section className="block">
        <header className="block-head">
          <span className="step-n">1</span>
          <div>
            <h2>Training data</h2>
            <p className="hint">
              Noise of a known level and type is injected into these datasets,
              the five base models are trained on every combination, and the
              resulting behavioural features become the meta-examples the
              upper level learns from. After training, the datasets are pinned
              to the model.
            </p>
          </div>
        </header>

        <div className="card">
          <div className="between">
            <h3>Reference training data — {refTrain.length} datasets</h3>
            <button type="button" className="btn primary"
                    disabled={busy || trained} onClick={trainReference}
                    title={trained
                      ? 'A model is already trained: reset it first'
                      : 'Train on the same datasets as the research run'}>
              Train on all of it
            </button>
          </div>
          <p className="hint">
            The three sources the research run used, split into nine
            scaffold shards. Training on these reproduces that run's
            methodology exactly.
          </p>
          <DatasetTable rows={refTrain} onDiagnose={diagnose} busy={busy}
                        disabledReason={trained ? '' : 'no trained model yet'} />
        </div>

        <UploadBlock
          who="train"
          title="Upload your own training data"
          note="It will be used to build meta-examples, exactly as the
                reference training data is. Training on it takes hours: each
                noise combination means training the whole ensemble."
          busy={busy}
          checking={checking}
          validation={checkedIn === 'train' ? validation : null}
          onCheck={check}
          onAccept={accept}
        />

        {upTrain.length > 0 && (
          <div className="card">
            <h3>Your training datasets — {upTrain.length}</h3>
            <DatasetTable rows={upTrain} onDiagnose={diagnose} busy={busy}
                          onDelete={remove}
                          disabledReason={trained ? '' : 'no trained model yet'} />
          </div>
        )}
      </section>

      {/* ========================================= БЛОК 2: ПЕРЕВІРКА ===== */}
      <section className="block">
        <header className="block-head">
          <span className="step-n">2</span>
          <div>
            <h2>Test data</h2>
            <p className="hint">
              The trained model estimates the share of wrong labels, the
              mechanism behind them, and which compounds are suspicious.
            </p>
          </div>
        </header>

        <div className="card">
          <div className="between">
            <h3>Measurable check</h3>
            <button type="button" className="btn primary"
                    disabled={busy || !trained} onClick={testReference}
                    title={trained ? '' : 'Train a model first'}>
              Test on held-out meta-examples
            </button>
          </div>
          <p className="hint">
            Leave-one-dataset-out over the meta-examples: the model is scored
            on a dataset none of whose examples entered its training, and the
            true noise level is known there because it was injected
            deliberately. This is the only check that yields a{' '}
            <em>measurable</em> error. It takes about 5 minutes per
            architecture and reports progress as it goes.
          </p>
        </div>

        <div className="card">
          <h3>Reference datasets — {refTest.length}</h3>
          <div className="note warn">
            <strong>None of these is held out.</strong> Measured by canonical
            structure, every one of them shares 79–100 % of its compounds with
            the three training sources: the clinical corpus is itself built
            from DILIrank, DILIst, DILIrank2 and Liew (ADR-0006), and the
            panels come from the same screening library as Tox21 and
            HepatoxPC. Diagnosing them shows what the system reports on real
            data, but the number is not an honest measure of its accuracy —
            use the check above for that.
          </div>
          <DatasetTable rows={refTest} onDiagnose={diagnose} busy={busy}
                        showOverlap
                        disabledReason={trained ? '' : 'no trained model yet'} />
        </div>

        <UploadBlock
          who="test"
          title="Upload your own test data"
          note="It is diagnosed by the trained model. This is the honest case:
                data the model has genuinely never seen."
          busy={busy}
          checking={checking}
          validation={checkedIn === 'test' ? validation : null}
          onCheck={check}
          onAccept={accept}
        />

        {upTest.length > 0 && (
          <div className="card">
            <h3>Your test datasets — {upTest.length}</h3>
            <DatasetTable rows={upTest} onDiagnose={diagnose} busy={busy}
                          onDelete={remove}
                          disabledReason={trained ? '' : 'no trained model yet'} />
          </div>
        )}
      </section>

      {/* ------------------------------------------------------- вимоги */}
      <section className="card">
        <h2>File requirements</h2>
        <div className="grid two">
          <div>
            <h4>Format</h4>
            <p>
              {(contract?.formats as string[] | undefined)?.join(', ')
                ?? 'CSV, TSV or Excel'}. The first
              row holds the column names.
            </p>

            <h4>Required columns</h4>
            <ul className="tight">
              <li>
                <strong>structure</strong> — SMILES. Recognised names:{' '}
                <Aliases names={contract?.columns?.[0]?.aliases} /> and similar.
              </li>
              <li>
                <strong>label</strong> — binary. Recognised names:{' '}
                <Aliases names={contract?.columns?.[1]?.aliases} /> and similar.
              </li>
            </ul>

            <h4>Optional column</h4>
            <p>
              <strong>compound name</strong> (<code>name</code>,{' '}
              <code>compound</code>, <code>drug</code>) — only so the results
              say which substance each row is.
            </p>
          </div>

          <div>
            <h4>Label values</h4>
            <p>
              Accepted: <code>0/1</code>, <code>yes/no</code>,{' '}
              <code>true/false</code>, <code>active/inactive</code>,{' '}
              <code>toxic/nontoxic</code>, and the DILIrank gradings
              (<code>Most-DILI-Concern</code>, <code>No-DILI-Concern</code>).
              Rows with an unrecognised label are dropped, and you will be told
              how many.
            </p>

            <h4>Size</h4>
            <ul className="tight">
              <li>
                minimum — {limits?.min_rows ?? 150} compounds after
                standardisation;
              </li>
              <li>maximum — {limits?.max_rows ?? 6000} compounds;</li>
              <li>
                recommended {limits?.recommended_rows?.[0] ?? 500}–
                {limits?.recommended_rows?.[1] ?? 2500}: that is the range the
                accuracy of the estimate was validated in.
              </li>
            </ul>

            <h4>Composition</h4>
            <p>
              Both classes must be present and the minority class must be at
              least 5 %. Below that, how the models behave says too little
              about the labels.
            </p>
          </div>
        </div>

        <div className="note">
          What happens to the data: structures are canonicalised with RDKit,
          salts and mixtures are removed, identical structures are merged.
          Where identical structures carry different labels, this is{' '}
          <strong>not</strong> hidden — such cases are reported separately, as
          a direct trace of labelling inconsistency.
        </div>
      </section>

      {/* -------------------------------------------- послідовність кроків */}
      {pipeline && (
        <section className="card">
          <h2>Processing sequence</h2>
          <p className="hint">
            These steps run after you press “Accept dataset”.
          </p>
          <PipelineFlow
            pipeline={pipeline}
            steps={ingestRun ? run.steps : {}}
            showIo
          />
        </section>
      )}
    </div>
  );
}

function Aliases({ names }: { names?: string[] }) {
  const list = (names ?? []).slice(0, 5);
  return (
    <>
      {list.map((a, i) => (
        <span key={a}>
          {i > 0 && ', '}
          <code>{a}</code>
        </span>
      ))}
    </>
  );
}

// ---------------------------------------------------------------- таблиця

/**
 * Блок завантаження одного призначення.
 *
 * Окремий компонент, а не спільна форма з перемикачем ролі: навчання й
 * перевірка — різні дії з різними наслідками, і ставити їх за один
 * перемикач означає, що вибір призначення легко проґавити. Тут кожен блок
 * знає своє призначення, і помилитися нема в чому.
 */
function UploadBlock({ who, title, note, busy, checking, validation,
                       onCheck, onAccept }: {
  who: DatasetRole;
  title: string;
  note: string;
  busy: boolean;
  checking: boolean;
  validation: Validation | null;
  onCheck: (file: File, who: DatasetRole) => void;
  onAccept: (file: File, name: string, who: DatasetRole) => void;
}) {
  const [file, setFile] = useState<File | null>(null);
  const [name, setName] = useState('');
  const [over, setOver] = useState(false);
  const input = useRef<HTMLInputElement>(null);

  const pick = (f: File | null) => {
    setFile(f);
    // Назва за файлом — лише підказка: її видно й можна змінити до приймання.
    if (f && !name) setName(f.name.replace(/\.[^.]+$/, '').slice(0, 60));
  };

  const ok = /^[\p{L}\p{N}._-]+$/u.test(name.trim());
  const nameProblem = name.trim() === ''
    ? ''
    : ok ? '' : 'letters, digits, dot, underscore and hyphen only';

  return (
    <div className="card">
      <h3>{title}</h3>
      <p className="hint">{note}</p>

      <div
        className={`drop ${over ? 'over' : ''} ${file ? 'has' : ''}`}
        onDragOver={(e) => { e.preventDefault(); setOver(true); }}
        onDragLeave={() => setOver(false)}
        onDrop={(e) => {
          e.preventDefault();
          setOver(false);
          pick(e.dataTransfer.files[0] ?? null);
        }}
        onClick={() => input.current?.click()}
        role="button"
        tabIndex={0}
        onKeyDown={(e) => { if (e.key === 'Enter') input.current?.click(); }}
      >
        <input ref={input} type="file" accept=".csv,.tsv,.txt,.xlsx,.xls"
               hidden onChange={(e) => pick(e.target.files?.[0] ?? null)} />
        {file ? (
          <>
            <strong>{file.name}</strong>
            <span>{(file.size / 1024).toFixed(0)} KB — click to replace</span>
          </>
        ) : (
          <>
            <strong>Drop a file here</strong>
            <span>or click to choose one</span>
          </>
        )}
      </div>

      <div className="name-row">
        <label className="field wide" htmlFor={`name-${who}`}>
          <span className="lbl">Name in the system</span>
          <input
            id={`name-${who}`}
            value={name}
            onChange={(e) => setName(e.target.value)}
            placeholder="my-dataset-2026"
            aria-invalid={nameProblem !== ''}
            disabled={!file}
          />
          <span className={`help ${nameProblem ? 'bad' : ''}`}>
            {nameProblem
              || 'How it appears in tables, runs and the pin record. '
                 + 'It cannot be changed later.'}
          </span>
        </label>

        <div className="acts">
          <button type="button" className="btn"
                  disabled={!file || checking}
                  onClick={() => file && onCheck(file, who)}>
            {checking ? 'checking…' : 'Check the file'}
          </button>
          <button type="button" className="btn primary"
                  disabled={!file || !ok || busy}
                  onClick={() => file && onAccept(file, name.trim(), who)}>
            Accept dataset
          </button>
        </div>
      </div>

      {validation && <ValidationReport v={validation} />}
    </div>
  );
}

function DatasetTable({ rows, onDiagnose, onDelete, busy, disabledReason,
                        showRole = false, showOverlap = false }: {
  rows: Dataset[];
  onDiagnose: (name: string) => void;
  onDelete?: (name: string) => void;
  busy: boolean;
  disabledReason: string;
  /** Для власних наборів: у еталонних роль задана самою вкладкою. */
  showRole?: boolean;
  /** Частка сполук, що вже є в навчальних джерелах. */
  showOverlap?: boolean;
}) {
  if (rows.length === 0) return <p className="empty">None.</p>;
  return (
    <div className="scroll">
      <table>
        <thead>
          <tr>
            <th>Dataset</th>
            {showRole && <th>Role</th>}
            <th className="num">Compounds</th>
            {showOverlap && <th className="num">In training</th>}
            <th className="num">Positive rate</th>
            <th>Notes</th>
            <th />
          </tr>
        </thead>
        <tbody>
          {rows.map((d) => (
            <tr key={`${d.source}-${d.name}`}>
              <td>
                <code>{d.name}</code>
                {d.pinned && (
                  <span className="pill ok" style={{ marginLeft: 6 }}
                        title="part of the current model's training set">
                    pinned
                  </span>
                )}
              </td>
              {showRole && (
                <td>
                  <span className="pill">
                    {d.role === 'train' ? 'training' : 'test'}
                  </span>
                </td>
              )}
              <td className="num">{d.n || '—'}</td>
              {showOverlap && (
                <td className="num">
                  {typeof d.train_overlap === 'number' ? (
                    <span className={d.train_overlap >= 0.5 ? 'bad-num' : ''}
                          title="share of this dataset's compounds that are
                                 also in the training sources">
                      {(d.train_overlap * 100).toFixed(0)} %
                    </span>
                  ) : '—'}
                </td>
              )}
              <td className="num">
                {d.pos_rate === null ? '—' : d.pos_rate.toFixed(3)}
              </td>
              <td className="hint">
                {d.warnings.length > 0 ? d.warnings.join(' · ') : '—'}
              </td>
              <td className="right">
                <button
                  type="button"
                  className="btn small"
                  disabled={busy || d.pinned || disabledReason !== ''}
                  title={d.pinned
                    ? 'This dataset trained the current model: diagnosing it '
                      + 'would measure the model against its own data'
                    : disabledReason}
                  onClick={() => onDiagnose(d.name)}
                >
                  Diagnose
                </button>
                {onDelete && (
                  <button
                    type="button"
                    className="btn small ghost"
                    disabled={busy || d.pinned}
                    title={d.pinned
                      ? 'pinned to the trained model — reset training first'
                      : `Delete ${d.name}`}
                    onClick={() => onDelete(d.name)}
                  >
                    Delete
                  </button>
                )}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

// ------------------------------------------------------ звіт перевірки

const STAT_LABEL: Record<string, string> = {
  rows_in_file: 'rows in the file',
  dropped_unparsed_label: 'dropped: label not recognised',
  dropped_no_structure: 'dropped: invalid structure',
  duplicates_removed: 'identical structures merged',
  conflicting_structures: 'structures with conflicting labels',
  n_final: 'compounds in the dataset',
  n_positive: 'class 1',
  n_negative: 'class 0',
  pos_rate: 'share of class 1',
  n_scaffolds: 'Murcko scaffolds',
  scaffold_diversity: 'scaffold diversity',
  acyclic_fraction: 'acyclic fraction',
  n_scaffold_folds: 'scaffold folds',
};

function ValidationReport({ v }: { v: Validation }) {
  // Частки приходять як числа з плаваючою крапкою: без округлення у таблиці
  // опинялося б «0.39436619718309857», що неможливо зіставити поглядом.
  const show = (k: string, val: unknown): string => {
    if (typeof val !== 'number') return String(val);
    if (!Number.isFinite(val)) return '—';
    if (Number.isInteger(val)) return String(val);
    return k.endsWith('_rate') || k.endsWith('_fraction')
      ? `${(val * 100).toFixed(1)} %`
      : val.toFixed(3);
  };

  const stats = Object.entries(v.stats)
    .filter(([k]) => k in STAT_LABEL)
    .map(([k, val]) => [STAT_LABEL[k] ?? k, show(k, val)] as const);

  return (
    <div style={{ marginTop: 14 }}>
      <div className={`note ${v.ok ? 'ok' : 'bad'}`}>
        {v.ok
          ? 'The file meets the requirements. You can accept it.'
          : 'The file does not meet the requirements:'}
        {!v.ok && (
          <ul style={{ margin: '6px 0 0', paddingLeft: '1.2em' }}>
            {v.errors.map((e, i) => <li key={i}>{e}</li>)}
          </ul>
        )}
      </div>

      {v.warnings.length > 0 && (
        <div className="note warn">
          <strong>Note:</strong>
          <ul style={{ margin: '6px 0 0', paddingLeft: '1.2em' }}>
            {v.warnings.map((w, i) => <li key={i}>{w}</li>)}
          </ul>
        </div>
      )}

      <div className="grid two" style={{ marginTop: 12 }}>
        <div>
          <h4>Detected columns</h4>
          <table>
            <tbody>
              <tr><td>structure</td>
                  <td><code>{v.detected.smiles_column ?? '—'}</code></td></tr>
              <tr><td>label</td>
                  <td><code>{v.detected.label_column ?? '—'}</code></td></tr>
              <tr><td>name</td>
                  <td><code>{v.detected.id_column ?? '—'}</code></td></tr>
            </tbody>
          </table>
        </div>
        <div>
          <h4>What happened to the rows</h4>
          <table>
            <tbody>
              {stats.map(([k, val]) => (
                <tr key={k}><td>{k}</td><td className="num">{val}</td></tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
