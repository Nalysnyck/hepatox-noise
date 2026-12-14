# Єдина точка входу. Пакет встановлено в середовище в режимі розробки, тому
# PYTHONPATH не потрібен: `hepatox` — консольна команда з pyproject.toml.
PY      := .venv/bin/hepatox
PYTHON  := .venv/bin/python
# CFG — ім'я профілю з src/configs/profiles (або шлях до YAML).
CFG     ?= default
PORT    ?= 8010
# Склад базових наборів читається через той самий завантажувач, що й конвеєр,
# тому враховує композицію `extends` профілю.
DATASETS ?= $(shell $(PYTHON) -c "from hepatox_noise.core import load_config; print(' '.join(load_config('$(CFG)')['data']['base_datasets']))")
MAXPAR  ?= 6

HEPATOX := $(PY) --profile $(CFG)

.PHONY: help install lock all prepare generate generate-parallel harvest verify \
        train-meta instance diagnose spike conformal external report web pubchem \
        web-build web-dev \
        robustness surface audit test smoke clean-smoke folds-ablation \
        chemberta-ablation counts sources tables paired \
        baselines ablations \
        regime \
        build-corpus \
        group-curve clean

help:
	@echo "Середовище:  install lock"
	@echo "Конвеєр:     all prepare generate harvest verify train-meta instance"
	@echo "Діагностика: diagnose spike audit conformal external"
	@echo "Дослідження: robustness surface regime group-curve ablations"
	@echo "Інтерфейс:   web web-build web-dev (http://127.0.0.1:$(PORT))"
	@echo "Перевірка:   test smoke"
	@echo "Документи:   sources report"

# ----------------------------------------------------------------- середовище

# Відтворення середовища з нуля. libomp потрібен xgboost/lightgbm на macOS.
install:
	uv venv --python 3.12 .venv
	VIRTUAL_ENV=.venv uv pip install -r requirements.lock.txt
	VIRTUAL_ENV=.venv uv pip install -e . --no-deps
	@echo "на macOS також потрібен libomp:  brew install libomp"

# Перезакріплення версій після зміни залежностей у pyproject.toml.
lock:
	VIRTUAL_ENV=.venv uv pip freeze | grep -v '^hepatox-noise\|^-e ' > /tmp/freeze.txt
	@echo "перевірте /tmp/freeze.txt і перенесіть у requirements.lock.txt"

# -------------------------------------------------------------------- конвеєр

all: prepare generate verify train-meta instance diagnose spike conformal external \
     robustness surface report

prepare:
	$(HEPATOX) prepare

# послідовне породження мета-прикладів
generate:
	$(HEPATOX) generate --collect

# По одному процесу на базовий набір, з обмеженням одночасних процесів: при
# повному розпаралелюванні процеси борються за ядра і сукупна пропускна
# здатність падає. Один потік на процес: інакше бібліотеки лінійної алгебри
# створюють власні пули і процеси вдруге починають боротися за ядра.
generate-parallel:
	@mkdir -p data/logs
	@echo "сітка породжується для: $(DATASETS), одночасних процесів: $(MAXPAR)"
	@export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1; \
	for d in $(DATASETS); do \
	  while [ "$$(jobs -rp | wc -l)" -ge "$(MAXPAR)" ]; do sleep 5; done; \
	  echo "-> запуск $$d"; \
	  $(HEPATOX) generate --datasets "$$d" > "data/logs/gen_$$d.log" 2>&1 & \
	done; \
	wait
	$(HEPATOX) generate --collect

# зібрати мета-таблиці з поштучного кешу, не чекаючи завершення повної сітки
harvest:
	$(HEPATOX) harvest

verify:
	$(HEPATOX) verify

train-meta:
	$(HEPATOX) train-meta

instance:
	$(HEPATOX) instance

# ---------------------------------------------------------------- діагностика

diagnose:
	@for d in $(DATASETS); do $(HEPATOX) diagnose --dataset $$d; done
	$(HEPATOX) ambiguous --dataset dilirank

spike:
	$(HEPATOX) spike --dataset dilirank

audit:
	$(HEPATOX) audit

conformal:
	$(HEPATOX) conformal

external:
	$(HEPATOX) external

# ---------------------------------------------------------------- дослідження

robustness:
	$(HEPATOX) robustness

# поверхня хибної специфікації: якість за (справжній eps x заданий eps)
surface:
	$(HEPATOX) surface

# Розклад похибки метамоделі за режимом перенесення (ADR-0006).
regime:
	$(HEPATOX) regime

# Крива навчання за кількістю базових наборів: чи обмежує метод, чи дані.
group-curve:
	$(HEPATOX) group-curve

# Зведення клінічних джерел в один корпус (ADR-0006).
build-corpus:
	$(HEPATOX) build-corpus

# Вплив стратифікації каркасних фолд: склад фолд рахується без навчання,
# повний варіант додатково прогоняє ансамбль на найнезбалансованішому наборі.
folds-ablation:
	$(HEPATOX) folds-ablation

# Донавчання трансформера проти замороженого кодувальника.
# Повільне: донавчання коштує близько 20 хв на одну зашумлену копію.
chemberta-ablation:
	$(HEPATOX) chemberta-ablation

ablations: folds-ablation chemberta-ablation

# власний набір даних із PubChem BioAssay
pubchem:
	$(HEPATOX) pubchem

# ------------------------------------------------------------------ інтерфейс

# Застосунок: API, зібраний фронтенд і дослідницький інтерфейс під /research.
# CFG доходить сюди змінною середовища, бо сервер живе довше за одну команду
# і профіль нема кому передати аргументом.
web: web-build
	@if lsof -ti:$(PORT) >/dev/null 2>&1; then \
		echo "порт $(PORT) зайнятий процесом $$(lsof -ti:$(PORT) | tr '\n' ' ')"; \
		echo "зупиніть його або задайте інший порт: make web PORT=8011"; \
		exit 1; \
	fi
	HEPATOX_PROFILE=$(CFG) $(PYTHON) -m uvicorn webapp.backend.app:app \
		--host 127.0.0.1 --port $(PORT)

# Збірка фронтенда в src/webapp/static. Перевірка типів входить у build,
# тому зібратися з помилкою типізації неможливо.
web-build:
	cd src/webapp/frontend && npm install --silent && npm run build

# Розробка: Vite з гарячим перезавантаженням на 5180, запити до API
# проксіюються на $(PORT), тож бекенд треба тримати піднятим окремо.
web-dev:
	cd src/webapp/frontend && npm install --silent && npm run dev

# -------------------------------------------------------------------- звіти

report:
	$(HEPATOX) report

# Зведені таблиці результатів, обчислені з артефактів -> data/07_reporting/tables.
# Разом із ними — values.json: кожне число, яке наводить опис результатів,
# з ключем, за яким його можна знайти. Жодне з них не набирається руками,
# тому воно не може розійтися з обчисленням.
# Ланцюжок підрахунків: від сирого запису до шарда, рядок на кожен етап —
# обсяг набору на кожному з них різний, і етап має бути названий.
# -> counts_chain.csv, counts_shards.csv
counts:
	$(HEPATOX) counts

# Паспорт джерел даних -> data/07_reporting/SOURCES.md: що саме міряє джерело,
# як його категорії стають двома класами, що робиться із записами без мітки,
# які джерела похідні одне від одного, ідентифікатори аналізів PubChem.
sources:
	$(HEPATOX) sources

# Парні різниці шумостійкого навчання: різниця береться на тій самій копії,
# довірчий інтервал — бутстреп за наборами.
paired:
	$(HEPATOX) paired

# Базові методи порівняння: Cleanlab, суміш двох гаусіан, медіана, одна
# модель. Повний прогін — близько 30 хвилин: кожна з 684 копій вимагає
# ймовірностей поза фолдою.
baselines:
	$(HEPATOX) baselines

tables:
	$(HEPATOX) tables

# ----------------------------------------------------------------- перевірка

test:
	$(PYTHON) -m pytest src/tests -q

# Швидкі групи: чисті функції та правила структури, без артефактів на диску.
test-unit:
	$(PYTHON) -m pytest src/tests/unit src/tests/architecture -q

# швидка наскрізна перевірка працездатності конвеєра
smoke:
	$(MAKE) CFG=smoke DATASETS="dilirank liew dilist" \
	  prepare generate verify train-meta instance conformal external report

clean-smoke:
	rm -rf data/smoke

clean:
	find . -name '__pycache__' -type d -not -path './.venv/*' -exec rm -rf {} +
	rm -rf .pytest_cache
	find . -name '.DS_Store' -not -path './.venv/*' -delete
