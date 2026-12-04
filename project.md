DL
Analyzed kaggle_runner.py:L1-59
Ran scan module imports across codebase
Analyzed autoencoder.py:L1-51
Analyzed bootstrap_ci.py:L1-30
Analyzed aggregator.py:L1-30
Analyzed scaler.py:L1-30
Analyzed report.md:L1-54
Analyzed guida_kaggle_cli.md:L1-80
Ran inspect notebook cell structure
Analyzed .python-version:L1

# Parte 1: Panoramica del Repository e Architettura Generale

Questa è la **Parte 1** dell'analisi approfondita del progetto **ProgettoDL** (predizione della sopravvivenza a 1 anno nei pazienti con linfoma primitivo del sistema nervoso centrale — *PCNSL*).

L'analisi completa è suddivisa in **7 parti** per non sacrificare il livello di dettaglio:
- **Parte 1 (questa risposta):** Struttura del repository, organizzazione delle directory, entry point, architettura generale e piano/checklist dei file.
- **Parte 2:** Utilità fondamentali (`src/utils/`) e livello dati e splitting anti-leakage (`src/data/`).
- **Parte 3:** Livello di preprocessing (`src/preprocessing/`) e definizione dei modelli (`src/models/`).
- **Parte 4:** Motore di addestramento e orchestrazione della Nested Cross-Validation (`src/training/`).
- **Parte 5:** Valutazione statistica, metriche cliniche e visualizzazione (`src/evaluation/`, `src/visualization/`).
- **Parte 6:** Script CLI, esecuzione su Kaggle, notebook EDA, configurazioni e infrastruttura di test (`scripts/`, `kaggle_job/`, `notebooks/`, `configs/`, `tests/`).
- **Parte 7:** Ricostruzione end-to-end dei flussi di esecuzione, strutture dati e stato, dipendenze esterne, criticità/debito tecnico, guida allo studio e glossario.

---

## 1. Cos'è il progetto e qual è l'architettura reale

Il codebase implementa una **pipeline sperimentale modulare per Machine Learning / Deep Learning tabellare su embedding MRI** (estratti tramite il modello *foundation* **BrainIAC**), progettata con particolare rigore metodologico per prevenire il *data leakage* su coorti cliniche piccole ($N=50$ pazienti reali interni, $225$ sintetici, $12$ esterni di hold-out).

Il progetto **non** utilizza un'architettura web/applicativa classica (come MVC o Controller-Service-View): forzare quelle categorie sarebbe fuorviante. L'architettura reale è una **pipeline scientifica a strati (Layered ML Experiment Pipeline)** guidata da configurazione YAML, organizzata secondo la separazione delle responsabilità tipica del Deep Learning sperimentale:

1. **Livello Configurazione e Riproducibilità (`configs/`, `src/utils/`)**: validazione rigorosa dello schema YAML, gestione dei seed globali e dei generatori casuali.
2. **Livello Dati e Anti-Leakage (`data/`, `src/data/`)**: caricamento e validazione strutturale dei CSV, estrazione dell'ID paziente reale, ricostruzione della genealogia dei pazienti sintetici (`Host A` e `Donor B`) e generazione di split CV raggruppati per paziente con filtraggio anti-leakage dei sintetici.
3. **Livello Preprocessing (`src/preprocessing/`)**: standardizzazione z-score *per-sequenza* (calcolata solo sul training fold) e aggregazione delle 4 sequenze MRI (`T1`, `T1gd`, `T2`, `Flair`) in tensori/matrici (`mean`, `concat`, `per_sequence`, `tokens`).
4. **Livello Modelli (`src/models/`)**: costruzione e compilazione dei classificatori multi-output Keras (`OS_1y` e `PFS_1y`, MLP o baseline lineare) e bozza architetturale di un futuro Autoencoder/Transformer (`src/models/autoencoder.py`, attualmente presente solo come specifica nella docstring).
5. **Livello Addestramento e Orchestrazione (`src/training/`)**: ciclo di fit Keras per singolo split (early stopping, estrazione epoca migliore, predizioni OOF) e orchestratore completo della **Nested Cross-Validation** a livello paziente con grid search interna e congelamento della configurazione canonica ("M6").
6. **Livello Valutazione e Visualizzazione (`src/evaluation/`, `src/visualization/`)**: metriche binarie per target (`roc_auc`, `f1`, `accuracy`), aggregazione delle predizioni longitudinali per paziente unico, controlli di coerenza clinica (`PFS_1y <= OS_1y`), intervalli di confidenza (Student-t e bootstrap stratificato a livello paziente) e generazione di grafici diagnostici ed esplorativi.
7. **Livello Entry Point, Automazione e Infrastruttura (`scripts/`, `kaggle_job/`, `notebooks/`, `Makefile`, `pyproject.toml`, `tests/`)**: script eseguibili da CLI locale o su Kaggle, notebook EDA, build/lint/type-check (`uv`, `ruff`, `ty`) e suite di test automatizzati con `pytest`.

---

## 2. Albero completo del repository

Escludendo le directory generate dagli strumenti di sistema/cache (`.git/`, `.venv/`, `__pycache__/`, `.pytest_cache/`, `.ruff_cache/`), la struttura del repository è la seguente:

```text
ProgettoDL/
├── .python-version
├── Makefile
├── pyproject.toml
├── uv.lock
├── README.md
├── guida_kaggle_cli.md
├── configs/
│   ├── config_preprocessing.yaml
│   └── experiment_config.yaml
├── data/
│   ├── real_with_labels.csv
│   ├── real_without_labels.csv
│   ├── real_without_labels_ground_truth.csv
│   └── synthetic_with_labels.csv
├── kaggle_job/
│   ├── kaggle_runner.py
│   └── kernel-metadata.json
├── notebooks/
│   ├── data_validation/
│   │   ├── 01_data_validation_and_eda.ipynb
│   │   └── kernel-metadata.json
│   └── output_kaggle/
│       └── pcnsl-data-validation-and-eda.log
├── results/
│   ├── .gitkeep
│   ├── data_validation/
│   │   ├── Fig1_Target_Distribution.jpeg
│   │   ├── Fig2_Cosine_Similarity_and_Dominance.jpeg
│   │   ├── Fig3_Latent_Space_PCA_UMAP.jpeg
│   │   └── report.md
│   └── kaggle_nested_cv/
│       ├── pcnsl-nested-cv-real-only.log
│       └── results/nested_cv_real_only/
│           ├── figures/
│           │   ├── inner_cv_candidates.png
│           │   ├── oof_roc_metrics.png
│           │   └── outer_refit_histories.png
│           └── tables/
│               ├── canonical_m6_config.yaml
│               ├── canonical_m6_selection.csv
│               ├── inner_cv_candidates.csv
│               ├── oof_predictions.csv
│               ├── outer_fold_metrics.csv
│               ├── summary_metrics.csv
│               ├── summary_report.json
│               └── training_histories.json
├── scripts/
│   ├── run_nested_cv.py
│   └── validate_data.py
├── src/
│   ├── data/
│   │   ├── loader.py
│   │   └── splitter.py
│   ├── evaluation/
│   │   ├── bootstrap_ci.py
│   │   ├── metrics.py
│   │   └── plotting.py
│   ├── models/
│   │   ├── autoencoder.py
│   │   └── model.py
│   ├── preprocessing/
│   │   ├── aggregator.py
│   │   └── scaler.py
│   ├── progettodl/
│   │   └── __init__.py
│   ├── training/
│   │   ├── __init__.py
│   │   ├── nested_cv.py
│   │   └── trainer.py
│   ├── utils/
│   │   ├── config.py
│   │   └── reproducibility.py
│   └── visualization/
│       └── plots.py
└── tests/
    ├── test_config_and_inner_splits.py
    ├── test_evaluation.py
    ├── test_model.py
    ├── test_preprocessing.py
    └── test_trainer.py
```

*(Nota: in `src/models/` è presente anche un file di sistema macOS `.DS_Store`, privo di rilevanza applicativa.)*

---

## 3. Analisi delle directory: scopo, contenuti, separazione e dipendenze

### Root del progetto
Contiene i file di gestione del progetto Python, automazione e documentazione:
- [`.python-version`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/.python-version): fissa la versione Python attesa (`3.14`).
- [`pyproject.toml`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/pyproject.toml): definisce il pacchetto `progettodl`, le dipendenze runtime (`keras`, `tensorflow`, `numpy`, `pandas`, `scikit-learn`, `scipy`, `matplotlib`, `seaborn`) e di sviluppo (`jupyter`, `pytest`, `ruff`, `ty`), oltre alle configurazioni di `pytest` (`pythonpath = ["."]`, `testpaths = ["tests"]`) e `ruff`.
- `uv.lock`: lockfile deterministico delle dipendenze risolte da `uv` (file generato dal package manager).
- [`Makefile`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/Makefile): scorciatoie da terminale per qualità del codice e validazione (`check`, `format`, `validate`).
- [`README.md`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/README.md) e [`guida_kaggle_cli.md`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/guida_kaggle_cli.md): documentazione scientifica/metodologica del progetto e guida operativa per Kaggle CLI.

### `configs/`
- **Scopo:** separare gli iperparametri e le impostazioni sperimentali dal codice Python.
- **Contenuto:** file YAML di configurazione ([`config_preprocessing.yaml`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/configs/config_preprocessing.yaml) e [`experiment_config.yaml`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/configs/experiment_config.yaml)).
- **Perché è separata:** consente di cambiare strategia di splitting, architettura MLP, spazio di ricerca della CV interna e parametri di valutazione senza toccare il codice sorgente, ed è direttamente validata a runtime da `ConfigLoader`.
- **Chi ne dipende:** [`scripts/run_nested_cv.py`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/scripts/run_nested_cv.py), [`kaggle_job/kaggle_runner.py`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/kaggle_job/kaggle_runner.py) e quasi tutti i file di `tests/` (che caricano o clonano i config reali per i test).

### `data/`
- **Scopo:** archivio locale dei dataset tabellari CSV (embedding BrainIAC a 768 dimensioni per 4 sequenze MRI).
- **Contenuto:** 4 file CSV (`real_with_labels.csv`, `real_without_labels.csv`, `real_without_labels_ground_truth.csv`, `synthetic_with_labels.csv`).
- **Perché è separata:** isola i dati grezzi dal codice; su Kaggle viene montata come dataset separato (`matteotocci/impainting-csv`), mentre in locale risiede in `data/`.
- **Chi ne dipende:** [`scripts/validate_data.py`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/scripts/validate_data.py), [`scripts/run_nested_cv.py`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/scripts/run_nested_cv.py) e [`notebooks/data_validation/01_data_validation_and_eda.ipynb`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/notebooks/data_validation/01_data_validation_and_eda.ipynb).

### `src/` (il cuore applicativo)
È suddivisa in sottocartelle per responsabilità funzionale:
- `src/utils/`: configurazione (`config.py`) e riproducibilità (`reproducibility.py`). È uno strato trasversale senza dipendenze verso gli altri moduli di `src/`.
- `src/data/`: caricamento, validazione integrità, parsing ID (`loader.py`) e splitting CV anti-leakage (`splitter.py`).
- `src/preprocessing/`: standardizzazione per sequenza (`scaler.py`) e aggregazione multi-sequenza (`aggregator.py`). Dipende da `src/data/loader.py` (in `aggregator.py`) e dalla configurazione.
- `src/models/`: costruzione modelli Keras (`model.py`) e specifica progettuale del futuro autoencoder (`autoencoder.py`).
- `src/training/`: addestramento singolo split (`trainer.py`) e orchestratore completo Nested CV (`nested_cv.py`), più il re-export pubblico in `__init__.py`. È il livello di orchestrazione che collega `data`, `preprocessing`, `models`, `evaluation` e `utils`.
- `src/evaluation/`: bootstrap/t-CI (`bootstrap_ci.py`), calcolo metriche e coerenza clinica (`metrics.py`) e grafici specifici della Nested CV (`plotting.py`).
- `src/visualization/`: funzioni di plotting per l'analisi esplorativa dei dati (`plots.py`).
- `src/progettodl/`: package segnaposto generato da `uv init`/`uv_build` con un `main()` minimale (`Hello from progettodl!`).

### `scripts/`
- **Scopo:** **entry point CLI locali** eseguibili da riga di comando.
- **Contenuto:** [`validate_data.py`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/scripts/validate_data.py) e [`run_nested_cv.py`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/scripts/run_nested_cv.py).
- **Perché è separata:** mantiene `src/` come libreria pura importabile e riutilizzabile (da test, notebook o runner Kaggle), confinando qui il parsing degli argomenti CLI (`argparse`), l'impostazione di `CUDA_VISIBLE_DEVICES` prima dell'import di TensorFlow e il logging su console.

### `kaggle_job/`
- **Scopo:** adattatore per l'esecuzione remota della pipeline su Kaggle Kernels (senza GPU/internet, con dataset montati in `/kaggle/input`).
- **Contenuto:** [`kaggle_runner.py`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/kaggle_job/kaggle_runner.py) e [`kernel-metadata.json`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/kaggle_job/kernel-metadata.json).
- **Perché è separata:** incapsula la logica specifica dell'ambiente Kaggle (risoluzione dei path `/kaggle/input/...` e output in `/kaggle/working/...`) senza sporcare `scripts/` o `src/`.

### `notebooks/`
- **Scopo:** analisi esplorativa interattiva (EDA) e log di esecuzione dei notebook Kaggle.
- **Contenuto:** [`01_data_validation_and_eda.ipynb`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/notebooks/data_validation/01_data_validation_and_eda.ipynb), [`kernel-metadata.json`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/notebooks/data_validation/kernel-metadata.json) e [`pcnsl-data-validation-and-eda.log`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/notebooks/output_kaggle/pcnsl-data-validation-and-eda.log).

### `results/`
- **Scopo:** memorizzazione degli artefatti prodotti dalle esecuzioni (tabelle CSV/JSON, configurazione canonica congelata, figure JPEG/PNG, log Kaggle e report interpretativo [`report.md`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/results/data_validation/report.md)).

### `tests/`
- **Scopo:** verifica automatizzata delle invarianti metodologiche (assenza di leakage, forma dei tensori, calcolo metriche, determinismo, validazione schema YAML, comportamento di `trainer`).
- **Contenuto:** 5 file `test_*.py` per un totale di 1.621 righe di test `pytest`.

---

## 4. Identificazione degli Entry Point e flusso di dipendenze ad alto livello

Gli **entry point effettivi** del sistema sono quattro:
1. **`make validate` / [`scripts/validate_data.py`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/scripts/validate_data.py)**: verifica integrità dei 4 CSV e assenza di leakage tra coorte esterna e genitori dei dati sintetici.
2. **[`scripts/run_nested_cv.py`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/scripts/run_nested_cv.py)**: entry point principale di addestramento e valutazione. Configura TF/CPU/determinismo, legge `experiment_config.yaml`, carica `real_with_labels.csv`, lancia `run_nested_cv(...)`, salva tabelle/JSON/YAML e genera le figure PNG.
3. **[`kaggle_job/kaggle_runner.py`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/kaggle_job/kaggle_runner.py)**: wrapper Kaggle che localizza codice e CSV in `/kaggle/input` ed esegue `scripts/run_nested_cv.py` in un sottoprocesso con `PYTHONHASHSEED=42`, `--cpu-only` e `--deterministic-ops`.
4. **[`notebooks/data_validation/01_data_validation_and_eda.ipynb`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/notebooks/data_validation/01_data_validation_and_eda.ipynb)**: entry point esplorativo (eseguito su Kaggle) che usa `src/data/loader.py` e `src/visualization/plots.py`.
*(Nota: `progettodl = "progettodl:main"` in [`pyproject.toml`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/pyproject.toml#L21-L22) punta a [`src/progettodl/__init__.py`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/src/progettodl/__init__.py), che stampa solo `"Hello from progettodl!"` ed è un residuo dello scaffold iniziale di `uv`.)*

Il grafo semplificato delle dipendenze tra i moduli (verificato sugli `import` reali del codice) è il seguente:

```mermaid
flowchart TD
    KAGGLE["kaggle_job/kaggle_runner.py"] -->|subprocess| CLI_NCV["scripts/run_nested_cv.py"]
    CLI_VAL["scripts/validate_data.py"] --> LOADER["src/data/loader.py"]
    NB["notebooks/.../01_data_validation_and_eda.ipynb"] --> LOADER
    NB --> VIS["src/visualization/plots.py"]

    CLI_NCV --> CFG["src/utils/config.py"]
    CLI_NCV --> NCV["src/training/nested_cv.py"]
    CLI_NCV --> PLOT_EV["src/evaluation/plotting.py"]
    CLI_NCV --> MET["src/evaluation/metrics.py"]

    NCV --> LOADER
    NCV --> SPLIT["src/data/splitter.py"]
    NCV --> SCALER["src/preprocessing/scaler.py"]
    NCV --> AGG["src/preprocessing/aggregator.py"]
    NCV --> MODEL["src/models/model.py"]
    NCV --> TRAINER["src/training/trainer.py"]
    NCV --> MET
    NCV --> BOOT["src/evaluation/bootstrap_ci.py"]
    NCV --> REPRO["src/utils/reproducibility.py"]

    SPLIT --> LOADER
    AGG --> LOADER
    TRAINER --> MODEL
    MET --> LOADER
    MET --> BOOT
    VIS --> LOADER
    PLOT_EV --> MET
```

*(Nota importante emersa dall'ispezione: [`src/models/autoencoder.py`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/src/models/autoencoder.py) attualmente contiene **solo un diagramma ASCII e una specifica in docstring** e non è importato da nessun altro modulo.)*

---

## 5. Analisi dettagliata dei primi file di configurazione/build (livello root)

In questa Parte 1 analizziamo già nel dettaglio i file di build/automazione root ([`pyproject.toml`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/pyproject.toml), [`Makefile`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/Makefile), [`src/progettodl/__init__.py`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/src/progettodl/__init__.py)), lasciando i file `configs/*.yaml` e i moduli `src/` alle parti successive.

### File 1: [`pyproject.toml`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/pyproject.toml)

- **A. Identità e responsabilità:** file di manifesto standard Python (PEP 621 / `uv`). Definisce metadati del pacchetto, vincolo versione Python, dipendenze di produzione e sviluppo, backend di build e opzioni per `pytest` e `ruff`.
- **B. Tecnologie e concetti:**
  - **`uv` / `uv_build`**: gestore di ambienti virtuali e pacchetti Python ad alte prestazioni che usa `.python-version` e `uv.lock` per installazioni riproducibili.
  - **`ruff`**: linter e formatter statico veloce per Python.
  - **`ty`**: type checker statico di Astral (usato nel `Makefile` al posto di `mypy`/`pyright`).
  - **`pytest`**: framework di testing.
- **C. Analisi dettagliata:**
  - Righe `1–20`: sezione `[project]`. Specifica `requires-python = ">=3.14"` e le 8 dipendenze core (`keras>=3.15.1`, `matplotlib>=3.11.2`, `numpy>=2.5.5`, `pandas>=3.1.1`, `scikit-learn>=1.9.1`, `scipy>=1.18.1`, `seaborn>=0.13.2`, `tensorflow>=2.22.0rc1`). *Nota critica:* `PyYAML` (`import yaml`) è usato in [`src/utils/config.py`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/src/utils/config.py) e [`src/training/nested_cv.py`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/src/training/nested_cv.py), ma non è elencato esplicitamente tra le `dependencies` dirette (funziona nell'ambiente perché installato transitivamente da altre dipendenze come TensorFlow/Keras o nell'ambiente `uv`, cosa che evidenzieremo nella Parte 7).
  - Righe `21–22`: `[project.scripts]` dichiara il comando `progettodl = "progettodl:main"`.
  - Righe `24–26`: `[build-system]` usa `uv_build`.
  - Righe `28–34`: `[dependency-groups]` separa gli strumenti di sviluppo (`jupyter`, `pytest`, `ruff`, `ty`) dalle dipendenze runtime.
  - Righe `36–38`: `[tool.pytest.ini_options]` imposta `pythonpath = ["."]` (permette `from src...` senza dover installare `src` come package) e `testpaths = ["tests"]`.
  - Righe `40–44`: `[tool.ruff.lint]` ignora la regola `TRY004` perché in [`src/utils/config.py`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/src/utils/config.py) il codice lancia intenzionalmente `ValueError` (anziché `TypeError`) durante la validazione dello schema YAML.
- **D–E. Flusso e relazioni:** letto da `uv`, `pytest` e `ruff`. Non importa né viene importato a runtime, ma rende risolvibile il namespace `src.*` nei test.
- **F. Decisioni di design:** l'uso di `pythonpath = ["."]` evita di dover ristrutturare tutto `src/` dentro `src/progettodl/`, ma crea una leggera asimmetria rispetto al pacchetto nominale `progettodl`.

### File 2: [`Makefile`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/Makefile)

- **A. Identità e responsabilità:** file di automazione per i comandi ricorrenti di verifica qualità, formattazione e validazione dati.
- **C. Analisi dettagliata:**
  - Riga `1`: `.PHONY: check format validate` dichiara che i tre target non corrispondono a file su disco.
  - Righe `3–6` (`make check`): esegue in sequenza `uv run ruff check src scripts`, `uv run ty check src scripts` e `pytest --maxfail=1 --disable-warnings -q`. Nota che `tests/` è testato da `pytest` ma escluso da `ruff check` e `ty check`.
  - Righe `8–9` (`make format`): formatta `src` e `scripts` con `ruff format`.
  - Righe `11–12` (`make validate`): esegue [`scripts/validate_data.py`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/scripts/validate_data.py) con `PYTHONPATH=.`.

### File 3: [`src/progettodl/__init__.py`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/src/progettodl/__init__.py)

- **A–C. Analisi:** contiene soltanto la funzione `main() -> None` (righe `1–2`) che stampa `"Hello from progettodl!"`. Esiste unicamente perché `uv init --package` crea questo modulo di default e `uv_build` lo usa per soddisfare il `[project.scripts]` in [`pyproject.toml`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/pyproject.toml#L21-L22). Nessun modulo reale della pipeline lo importa.

---
Analyzed config.py:L1-342
Analyzed reproducibility.py:L1-45
Analyzed loader.py:L1-130
Analyzed splitter.py:L1-469

# Parte 2: Utilità Fondamentali e Livello Dati / Splitting (`src/utils/`, `src/data/`)

In questa parte analizziamo nel dettaglio i quattro moduli fondamentali alla base della pipeline:
1. [`src/utils/config.py`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/src/utils/config.py)
2. [`src/utils/reproducibility.py`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/src/utils/reproducibility.py)
3. [`src/data/loader.py`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/src/data/loader.py)
4. [`src/data/splitter.py`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/src/data/splitter.py)

---

## File 1: [`src/utils/config.py`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/src/utils/config.py) (342 righe)

### A. Identità e responsabilità
È il **validatore e caricatore centralizzato delle configurazioni YAML**. Legge un file YAML da disco, ne verifica rigorosamente struttura, tipi e vincoli di dominio, e converte i dizionari annidati in oggetti accessibili tramite notazione a punto (`config.splitting.n_splits`).
Esiste per applicare il principio *fail-fast*: qualsiasi errore di configurazione (un valore negativo, un booleano al posto di un intero, un ordine di sequenze duplicato, rapporti sintetici non ordinati) blocca immediatamente l'esecuzione prima di avviare calcoli costosi.

### B. Tecnologie e concetti
- **PyYAML (`yaml.safe_load`)**: parser YAML sicuro (evita l'esecuzione di tag YAML arbitrari rispetto a `yaml.load`).
- **`types.SimpleNamespace`**: classe della libreria standard Python che permette di accedere alle chiavi come attributi (`ns.campo` invece di `d["campo"]`), rendendo il codice chiamante più leggibile senza definire decine di classi boilerplate.
- **`typing.TypeGuard`**: annotazione di tipo (PEP 647) usata in `_is_strict_int` e `_is_strict_number` per informare il type checker statico (`ty`) che, se la funzione restituisce `True`, il valore ha esattamente il tipo ristretto indicato.
- **Gestione della sottoclasse `bool` in Python**: in Python `bool` eredita da `int` (`isinstance(True, int)` è `True`). I helper di validazione escludono esplicitamente i booleani per impedire che `true`/`false` nel YAML vengano scambiati per `1`/`0`.

### C. Analisi dettagliata del codice
- **Costanti di modulo** (righe `21–24`):
  - `_ALLOWED_TARGETS = {"OS_1y", "PFS_1y"}`: i due esiti clinici ammessi.
  - `_ALLOWED_TUNING_METRICS = {"roc_auc", "f1", "accuracy"}`: metriche ammesse per selezione e tie-breaking nella CV interna.
  - `_ALLOWED_TUNING_AGGREGATIONS = {"mean", "concat"}`: strategie di aggregazione ammesse nella griglia di tuning (più restrittive rispetto alle 4 strategie totali del preprocessing).
- **Funzioni helper di modulo** (righe `27–47`):
  - `_is_strict_int(value)` (righe `27–29`): accetta `int` ma rifiuta `bool`.
  - `_is_strict_number(value)` (righe `32–38`): accetta `int | float`, rifiuta `bool`, e usa `math.isfinite(float(value))` per scartare `NaN`, `+inf` e `-inf`.
  - `_to_namespace(value)` (righe `41–47`): funzione ricorsiva che trasforma ogni `dict` in `SimpleNamespace` (convertendo le chiavi in `str`) e ogni `list` in una nuova lista con elementi convertiti ricorsivamente; i valori scalari restano invariati.
- **Classe `ConfigLoader`** (righe `50–342`):
  - `__init__(self, config_path)` (righe `53–57`): memorizza `self.config_path = Path(config_path)`, chiama `_load_yaml`, valida `self.raw_data` con `_validate`, e popola `self.config = _to_namespace(self.raw_data)`.
  - `_load_yaml(path)` (righe `59–70`): verifica che il file esista e sia un file regolare (altrimenti `FileNotFoundError`), lo apre in UTF-8, chiama `yaml.safe_load` e verifica che la radice sia un `dict` (altrimenti `ValueError`).
  - `_validate(data)` (righe `72–213`): valida in sequenza:
    1. **`experiment`** (righe `76–99`): richiede `random_seed` intero stretto; se `targets` è presente, richiede lista non vuota, senza duplicati, con elementi in `_ALLOWED_TARGETS`.
    2. **`splitting`** (righe `102–145`): `n_splits >= 2` (intero stretto); `synthetic_ratios` lista non vuota di numeri finiti non negativi, senza duplicati e ordinati in modo non decrescente (`ratio_floats == sorted(ratio_floats)`, indispensabile per il campionamento annidato in `splitter.py`); `fold_seed_stride >= 0` (default `1`); `quota_integer_tol > 0.0` (default `1e-9`).
    3. **`preprocessing`** (righe `148–199`): `features.prefix` stringa non vuota; `sequences.order` lista non vuota di stringhe uniche; `scaling.epsilon > 0.0`; `aggregation.strategy` in `{"mean", "concat", "per_sequence", "tokens"}`; `strict_sequences` e `allow_duplicates` booleani.
    4. **Sezioni opzionali** (righe `202–213`): se presenti `evaluation` e `tuning`, delega a `_validate_evaluation` e `_validate_tuning`; per `model` e `training` verifica soltanto che siano `dict` (*"indipendenti dal framework"*), lasciando la validazione dei campi specifici del modello Keras a [`src/models/model.py`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/src/models/model.py) e [`src/training/trainer.py`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/src/training/trainer.py).
  - `_validate_evaluation(ev)` (righe `216–258`): richiede `decision_threshold` in `(0, 1)` aperto, `patient_aggregation == "mean_prob"`, `bootstrap_resamples >= 100` (intero stretto), `bootstrap_stratified` booleano, `confidence_level` in `(0, 1)` aperto, `check_clinical_consistency` e `run_exploratory_consistency_correction` booleani.
  - `_validate_tuning(tuning)` (righe `261–338`): richiede `protocol == "nested_cv"`, `inner_n_splits >= 2`, `inner_seed_stride >= 0` (default `100`), `selection_metric` in `_ALLOWED_TUNING_METRICS`, eventuale `tie_breaker_metrics` lista senza duplicati di `_ALLOWED_TUNING_METRICS` che non ripeta `selection_metric`, `refit_epoch_strategy == "median_best_epoch"`, e `search_space.aggregation_strategies` lista non vuota senza duplicati in `_ALLOWED_TUNING_AGGREGATIONS`.
  - `get_config()` (righe `340–342`): restituisce `self.config`.

### D. Flusso di esecuzione interno
`ConfigLoader(path)` → `_load_yaml(path)` → `_validate(raw_data)` → eventuale `_validate_evaluation` / `_validate_tuning` → `_to_namespace(raw_data)` → `.get_config()` restituisce il `SimpleNamespace` pronto all'uso.

### E. Relazioni con altri file
- **Non importa** altri moduli di `src/`.
- **È importato da:** [`scripts/run_nested_cv.py`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/scripts/run_nested_cv.py) e tutti i file di test principali (`tests/test_config_and_inner_splits.py`, `tests/test_preprocessing.py`, `tests/test_model.py`, `tests/test_trainer.py`).
- Quasi tutti i moduli di `src/` ricevono l'oggetto `SimpleNamespace` prodotto da `ConfigLoader` senza importarlo direttamente (disaccoppiamento tramite *duck typing* / contratto strutturale).

### F. Decisioni di design
- **Validazione a due livelli:** lo schema generale/pipeline è validato qui, mentre i parametri di architettura e ottimizzazione (`model`, `training`, e i dettagli di `search_space` come `hidden_units`/`dropout`/`l2`) sono validati nei moduli specifici (`model.py`, `trainer.py`, `nested_cv.py`). Vantaggio: `ConfigLoader` non dipende da TensorFlow/Keras e resta valido anche per config minimali come [`config_preprocessing.yaml`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/configs/config_preprocessing.yaml). Limite: un errore dentro `model` o `training` viene scoperto solo quando si costruisce il modello o la griglia.
- **Eccezioni `ValueError` uniformi:** scelta intenzionale (documentata anche in [`pyproject.toml`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/pyproject.toml#L43)) per semplificare la gestione degli errori di configurazione.

### G. Esempio pratico
Quando [`scripts/run_nested_cv.py`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/scripts/run_nested_cv.py#L160) esegue `ConfigLoader(args.config).get_config()` su [`experiment_config.yaml`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/configs/experiment_config.yaml), ottiene un `SimpleNamespace` in cui `config.splitting.n_splits` vale `5`, `config.tuning.search_space.hidden_units` è `[[32], [64, 32]]` e `config.model.hidden_units` è `[64, 32]`.

---

## File 2: [`src/utils/reproducibility.py`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/src/utils/reproducibility.py) (45 righe)

### A. Identità e responsabilità
Centralizza la validazione dei seed e l'inizializzazione dei generatori pseudo-casuali Python e NumPy per rendere deterministici e ripetibili split, bootstrap e inizializzazioni.

### B. Tecnologie e concetti
- **`random` (stdlib)** e **`numpy.random.seed` (stato globale legacy)** vs **`np.random.default_rng` (`Generator` moderno basato su PCG64)**: separare i generatori locali (`Generator`) dallo stato globale evita che un'operazione come il bootstrap alteri la sequenza casuale di altri componenti.
- **`PYTHONHASHSEED`**: variabile d'ambiente che controlla la *hash randomization* di Python. Come documentato esplicitamente nella docstring (righe `25–31`), impostarla a runtime tramite `os.environ` **non** modifica l'interprete già avviato, ma si propaga solo a eventuali sottoprocessi figli (per questo [`kaggle_job/kaggle_runner.py`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/kaggle_job/kaggle_runner.py#L42) la imposta nell'env prima di lanciare `subprocess.run`).

### C. Analisi dettagliata del codice
- `_validate_seed(seed: int) -> int` (righe `13–19`): verifica che `seed` sia un `int` non `bool` (altrimenti `TypeError`) e `>= 0` (altrimenti `ValueError`).
- `set_global_seed(seed: int) -> None` (righe `22–39`): valida il seed, imposta `os.environ["PYTHONHASHSEED"] = str(validated_seed)`, `random.seed(validated_seed)` e `np.random.seed(validated_seed)`. Nota esplicita (riga `34`): non importa intenzionalmente TensorFlow/Keras.
- `create_rng(seed: int) -> np.random.Generator` (righe `42–45`): valida il seed e restituisce un'istanza isolata `np.random.default_rng(validated_seed)`.

### D–E. Flusso e relazioni
- **Non importa** moduli interni né TensorFlow.
- **Importato da:** [`src/training/nested_cv.py`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/src/training/nested_cv.py) (`set_global_seed`), [`src/evaluation/bootstrap_ci.py`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/src/evaluation/bootstrap_ci.py) (`create_rng`), e [`tests/test_evaluation.py`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/tests/test_evaluation.py).

### F. Decisioni di design
Tenere fuori TensorFlow/Keras da `reproducibility.py` è una scelta architetturale precisa: in `scripts/run_nested_cv.py`, le variabili d'ambiente GPU (`CUDA_VISIBLE_DEVICES="-1"`) devono essere impostate *prima* del primo `import tensorflow`. Se `reproducibility.py` importasse TensorFlow, qualsiasi modulo che lo importa per usare `create_rng` o `set_global_seed` innescherebbe l'inizializzazione precoce di TF. (La parte Keras del seeding viene gestita localmente in `src/models/model.py` e `src/training/nested_cv.py`.)

### G. Esempio pratico
All'inizio di ogni fit in `nested_cv.py`, viene chiamato `set_global_seed(seed)` per sincronizzare Python e NumPy; separatamente, `bootstrap_ci.py` chiama `create_rng(random_seed)` per creare un `Generator` dedicato esclusivamente al ricampionamento dei pazienti.

---

## File 3: [`src/data/loader.py`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/src/data/loader.py) (129 righe)

### A. Identità e responsabilità
È il modulo di **caricamento, parsing degli identificativi e validazione strutturale/clinica dei dataset CSV**. Risolve il problema di tradurre le convenzioni sui nomi dei pazienti reali e sintetici in identificativi canonici e garantire che i dati rispettino tutte le invarianti del dominio prima di entrare in preprocessing o splitting.

### B. Tecnologie e concetti
- **Pandas DataFrame** e operazioni `groupby(...).nunique()`.
- **Convenzioni sugli ID del dominio PCNSL**:
  - Paziente reale (timepoint): formato `<ID_PAZIENTE>_<timepoint>`, ad es. `PCNSL041_baseline` o `PCNSL041_pre-bx`. Ogni timepoint ha 4 righe, una per ciascuna sequenza (`T1`, `T1gd`, `T2`, `Flair`).
  - Paziente sintetico (generato via inpainting Med-DDPM): formato `A<host_id>_<tp>__B<donor_id>_<tp>`, dove `A` è il paziente *Host* (parenchima sano) e `B` è il paziente *Donor* (tumore trapiantato).
- **Invariante clinica**: se `PFS_1y == 1` (vivo senza progressione a 1 anno), allora necessariamente `OS_1y == 1` (vivo a 1 anno). La coppia `(OS_1y=0, PFS_1y=1)` è clinicamente impossibile.

### C. Analisi dettagliata del codice
- `is_synthetic_patient_id(patient_id: str) -> bool` (righe `12–14`): verifica `"__" in str(patient_id)`.
- `extract_real_patient_id(full_id: str) -> str` (righe `17–19`): esegue `full_id.split("_")[0]`, rimuovendo il suffisso temporale (es. `"PCNSL041_baseline"` → `"PCNSL041"`).
- `get_synthetic_parents(synth_id: str) -> tuple[str, str]` (righe `22–35`):
  - Divide `synth_id` su `"__"`; se le parti non sono esattamente 2, solleva `ValueError`.
  - Rimuove il primo carattere da ciascuna parte (`parts[0][1:]` per rimuovere `'A'`, `parts[1][1:]` per rimuovere `'B'`) ed estrae i rispettivi ID reali tramite `extract_real_patient_id`, restituendo `(host_id, donor_id)`.
- `validate_dataframe_integrity(df, dataset_name, expected_rows, has_labels=True)` (righe `38–80`):
  - Verifica tramite `assert`:
    1. `len(df) == expected_rows` (riga `45`).
    2. Ogni `patient_id` (timepoint) abbia esattamente 4 sequenze distinte: `(df.groupby("patient_id")["sequence"].nunique() == 4).all()` (righe `49–50`).
    3. Il set di sequenze nel DataFrame sia esattamente `{"T1", "T1gd", "T2", "Flair"}` (righe `53–55`).
    4. Le colonne che iniziano con `"f"` siano esattamente `768` e prive di `NaN` (righe `59–63`).
    5. Se `has_labels=True`: nessuna riga con `(PFS_1y == 1) & (OS_1y == 0)` (righe `69–72`), e `OS_1y`/`PFS_1y` identiche tra le 4 sequenze dello stesso `patient_id` (righe `75–78`).
- `load_synthetic_unlabeled_dataset(data_dir, filename="synthetic_with_labels.csv", validate=True)` (righe `82–119`):
  - Legge il CSV dei sintetici, verifica per ogni `patient_id` unico che `is_synthetic_patient_id` sia True e `get_synthetic_parents` abbia successo, **elimina le colonne `OS_1y` e `PFS_1y`** (`df_synth.drop(columns=["OS_1y", "PFS_1y"], errors="ignore")`), ed eventualmente chiama `validate_dataframe_integrity(..., has_labels=False)`. Pensato per la Fase 1 non supervisionata dell'autoencoder.
- `load_all_datasets(data_dir: Path)` (righe `122–130`): carica tutti e 4 i CSV fissi (`synthetic_with_labels.csv`, `real_with_labels.csv`, `real_without_labels.csv`, `real_without_labels_ground_truth.csv`) e restituisce la quadrupla di DataFrame.

### D. Flusso e relazioni
- **Importa solo** `pathlib.Path` e `pandas`.
- **È importato quasi ovunque:**
  - `src/data/splitter.py` (`extract_real_patient_id`, `get_synthetic_parents`)
  - `src/preprocessing/aggregator.py` (`extract_real_patient_id`, `is_synthetic_patient_id`)
  - `src/training/nested_cv.py` (`extract_real_patient_id`, `validate_dataframe_integrity`)
  - `src/evaluation/metrics.py` (`extract_real_patient_id`)
  - `src/visualization/plots.py` (`extract_real_patient_id`)
  - `scripts/validate_data.py` e `notebooks/data_validation/01_data_validation_and_eda.ipynb`.

### E. Decisioni di design e punti di attenzione
- **Uso di `assert` in `validate_dataframe_integrity`:** è semplice e leggibile per script di validazione, ma in Python gli `assert` vengono disattivati se l'interprete viene lanciato con flag `-O` (ottimizzazione). Per validazioni di produzione/runtime critiche sarebbe preferibile `ValueError` esplicito (scelta invece adottata in `config.py` e `splitter.py`).
- **Assunzioni implicite nel parsing ID:** `extract_real_patient_id` assume che l'ID paziente base non contenga `_` prima del separatore di timepoint (`PCNSL041_baseline` funziona; `PCNSL_041_baseline` si troncherebbe a `PCNSL`). Inoltre `get_synthetic_parents` fa `parts[0][1:]` senza controllare esplicitamente che `parts[0].startswith("A")` e `parts[1].startswith("B")`.

### F. Esempio pratico
Dato un ID sintetico `"A041_baseline__B012_pre-bx"` (o `"APCN041_baseline__BPCN012_pre-bx"`):
`get_synthetic_parents` lo divide in `"A041_baseline"` e `"B012_pre-bx"`, rimuove `'A'` e `'B'`, e tramite `extract_real_patient_id` restituisce `("041", "012")` (oppure `("PCNSL041", "PCNSL012")` se l'ID era `APCNSL041_...`).

---

## File 4: [`src/data/splitter.py`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/src/data/splitter.py) (468 righe)

### A. Identità e responsabilità
È il **motore di suddivisione in cross-validation a livello di paziente unico, con prevenzione matematica del data leakage**. Risolve due problemi critici tipici dei dataset medici longitudinali con augmentation generativa:
1. **Leakage intra-paziente (longitudinale):** i 13 pazienti reali con due timepoint (`baseline`, `pre-bx`) devono stare integralmente nello stesso fold (mai uno in train e uno in validation).
2. **Leakage cross-paziente da inpainting generativo:** poiché i pazienti sintetici `A__B` conservano una forte somiglianza anatomica con Host `A` e tumorale con Donor `B`, nessun sintetico i cui genitori siano presenti nel fold di validazione può entrare nel training di quel fold.

### B. Tecnologie e concetti
- **Stratified Group Cross-Validation custom**: `scikit-learn` fornisce `StratifiedGroupKFold`, ma qui la stratificazione non avviene a livello di singola riga, bensì prima si aggregano i pazienti unici (`base_patient_id`), si assegna a ciascun paziente il suo stato clinico congiunto (3 classi), si applica `StratifiedKFold` (o fallback `KFold`) sugli ID unici dei pazienti, e poi si espandono gli ID dei pazienti nei rispettivi `timepoint_ids`.
- **Nested Quota Sampling (campionamento a quote annidate)**: per confrontare in modo equo diversi rapporti di augmentation sintetica (es. `0.0, 0.25, 0.5, 1.0, 2.0`), per ogni fold si genera *una sola* permutazione casuale dei sintetici eleggibili e si prendono prefissi crescenti (`nested_pool[:k]`). Così il set al 50% contiene esattamente tutto il set al 25% più ulteriori campioni, eliminando il rumore stocastico dovuto a campionamenti indipendenti.
- **Immutabilità tramite `@dataclass(frozen=True)` e `tuple`**: `FoldSplit` e `InnerFoldSplit` sono strutture immutabili in sola lettura.

### C. Analisi dettagliata del codice
- **Costanti** (righe `43–54`): `CLINICAL_STATE_LABELS` e `STRATUM_TO_STATE_LABEL` mappano gli stati `(0,0) -> 0`, `(1,0) -> 1`, `(1,1) -> 2` alle etichette leggibili `"OS=0, PFS=0"`, `"OS=1, PFS=0"`, `"OS=1, PFS=1"`.
- **Dataclass `FoldSplit`** (righe `57–71`): rappresenta un fold esterno. Contiene `fold_idx`, `train_real_patient_ids`, `val_real_patient_ids` (ID base unici), `train_real_timepoint_ids`, `val_real_timepoint_ids` (ID con suffisso temporale, corrispondenti alla colonna `patient_id` del CSV), `eligible_synthetic_ids` (tutti i sintetici senza genitori in val), `sampled_synthetic_by_ratio` (`dict[float, tuple[str, ...]]`), e `val_strata_counts`.
- **Dataclass `InnerFoldSplit`** (righe `74–87`): analogo per la CV interna, con in più `outer_fold_idx`, `used_stratified_split: bool` e `eligible_synthetic_ids` (default `()`).
- **`build_clinical_strata(df_real)`** (righe `90–127`):
  - Controlla la presenza delle colonne `{"patient_id", "OS_1y", "PFS_1y"}`.
  - Estrae `base_patient_id` tramite `extract_real_patient_id`.
  - Raggruppa per `base_patient_id` (ordinato `sort=True` per determinismo!).
  - Verifica che tutte le righe (timepoint e sequenze) dello stesso paziente abbiano un solo valore unico per `OS_1y` e uno per `PFS_1y`.
  - Mappa `(0,0) -> 0`, `(1,0) -> 1`, `(1,1) -> 2`; qualsiasi altra coppia (es. `(0,1)`) lancia `ValueError`. Restituisce una `pd.Series`.
- **`get_eligible_synthetic_ids(df_synth, val_patient_ids)`** (righe `130–150`):
  - Ordina gli ID sintetici unici (`sorted(...)`), estrae `(host_id, donor_id)` per ciascuno con `get_synthetic_parents`, e mantiene l'ID sintetico solo se `host_id not in val_set and donor_id not in val_set`.
- **`get_synthetic_ids_within_train_patients(df_synth, train_patient_ids)`** (righe `153–174`):
  - Condizione più restrittiva usata nella CV interna: mantiene il sintetico solo se **entrambi** i genitori sono dentro `train_set` (`host_id in train_set and donor_id in train_set`).
  - *Perché è più sicura nella Nested CV?* Nei fold interni, l'universo dei pazienti reali è già solo `outer_train`. Se si usasse "nessun genitore in `inner_val`", un sintetico il cui genitore apparteneva a `outer_val` potrebbe non risultare in `inner_val`, ma qui controllando che entrambi siano in `inner_train`, si garantisce matematicamente l'assenza di genitori sia da `inner_val` sia da `outer_val`.
- **`select_nested_synthetic_quotas(...)`** (righe `177–228`):
  - Rimuove eventuali duplicati preservando l'ordine (`dict.fromkeys`), calcola per ogni rapporto `r` il numero di campioni `raw_count = r * n_real_train_patients`.
  - Verifica con `np.isclose(raw_count, rounded_count, atol=quota_integer_tol)` che la quota produca un numero intero esatto (es. con `40` pazienti reali in train: `0.25 * 40 = 10`, `0.5 * 40 = 20`, `1.0 * 40 = 40`, `2.0 * 40 = 80`), lanciando `ValueError` in caso contrario.
  - Controlla che `len(unique_eligible) >= max_needed`.
  - Crea un `rng = np.random.default_rng(random_state)`, permuta gli indici fino a `max_needed` e ritaglia `nested_pool[:k]` per ogni rapporto `r`.
- **`generate_patient_folds(df_real, config, df_synth=None)`** (righe `231–336`):
  - Estrae parametri da `config.splitting` e `config.experiment.random_seed`.
  - Calcola `strata_series = build_clinical_strata(df_real).sort_index()` (l'ordinamento garantisce che lo split sia indipendente dall'ordine delle righe nel CSV!).
  - Se lo strato raro `(1,0)` ha meno pazienti di `n_splits`, registra un `logger.warning`.
  - Esegue `StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state).split(unique_patients, y_strata)`.
  - Per ogni fold: ricava i `train_pids` e `val_pids` ordinati, individua tutti i rispettivi timepoint `train_tp_ids` e `val_tp_ids` in `df_real`, conta i pazienti per strato in validazione, e se `df_synth is not None` chiama `get_eligible_synthetic_ids` + `select_nested_synthetic_quotas` usando seed `random_state + fold_idx * fold_seed_stride`.
- **`generate_inner_patient_splits(df_outer_train, config, outer_fold_idx, df_synth=None)`** (righe `339–469`):
  - Valida `outer_fold_idx >= 0` (no bool) e `inner_n_splits >= 2`.
  - Calcola `inner_seed = random_state + (outer_fold_idx + 1) * inner_seed_stride` (con `inner_seed_stride = 100` di default): il `+ 1` evita che `outer_fold_idx = 0` riusi esattamente `random_state` della suddivisione esterna!
  - Tenta `StratifiedKFold`; se `skf.split(...)` solleva `ValueError` (ad es. troppe poche osservazioni rispetto a `inner_n_splits` in qualche strato), cattura l'eccezione, logga un warning e ripiega su `KFold` deterministico impostando `used_stratified_split = False`.
  - Se `df_synth is not None`, usa `get_synthetic_ids_within_train_patients(df_synth, train_pids)`.

### D. Flusso di esecuzione interno (Nested CV)
1. `nested_cv.py` chiama `generate_patient_folds(df_real, config)` → produce `5` `FoldSplit`.
2. Per ciascun `outer_fold`, `nested_cv.py` filtra `df_real` sui `train_real_timepoint_ids` ottenendo `df_outer_train` e chiama `generate_inner_patient_splits(df_outer_train, config, outer_fold_idx)` → produce `4` `InnerFoldSplit`.

### E. Relazioni con altri file
- **Importa:** `extract_real_patient_id`, `get_synthetic_parents` da [`src/data/loader.py`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/src/data/loader.py).
- **Importato da:** [`src/training/nested_cv.py`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/src/training/nested_cv.py), [`tests/test_preprocessing.py`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/tests/test_preprocessing.py) e [`tests/test_config_and_inner_splits.py`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/tests/test_config_and_inner_splits.py).

### F. Decisioni di design
- **Ordinamento canonico ovunque:** `sort_index()`, `sorted(...)` su ID pazienti, timepoint e sintetici garantiscono che permutazioni delle righe del CSV non cambino gli split né i campionamenti.
- **Scelta su `outer_fold` vs `inner_fold` per i sintetici:** nella CV esterna viene usata l'esclusione rispetto a `val`, nella CV interna l'inclusione stretta dentro `inner_train`. È una difesa a doppio strato molto pulita (anche se attualmente, con `synthetic_ratios: [0.0]`, `df_synth` non viene passato in `run_nested_cv`).
- **Vincolo della quota intera:** `select_nested_synthetic_quotas` fallisce intenzionalmente se `ratio * n_real_train_patients` non è intero (es. `0.25 * 40 = 10` è valido, `0.3 * 40 = 12` è valido, ma `0.25 * 39 = 9.75` solleva `ValueError`). Questo forza rapporti statistici esatti ma richiede attenzione se dovesse cambiare il numero totale di pazienti reali.

### G. Esempio pratico
Con 50 pazienti reali interni e `n_splits=5`, `generate_patient_folds` produce 5 fold da 40 pazienti in `train_real_patient_ids` e 10 in `val_real_patient_ids`. Se un paziente (es. `PCNSL010`) ha 2 timepoint (`_baseline` e `_pre-bx`) ed entra in `val_pids` del fold 2, entrambi i timepoint finiscono in `val_real_timepoint_ids` del fold 2 e qualsiasi sintetico `A...__B...` con `PCNSL010` come Host A o Donor B viene escluso da `eligible_synthetic_ids` di quel fold. Poi nel fold esterno 2, `generate_inner_patient_splits` prende i 40 pazienti di `train_pids` e li divide in 4 fold interni da 30 train / 10 val con seed `42 + (2 + 1) * 100 = 342`.

---


Analyzed scaler.py:L1-189
Analyzed aggregator.py:L1-247
Analyzed model.py:L1-270

# Parte 3: Livello di Preprocessing e Modelli (`src/preprocessing/`, `src/models/`)

In questa parte analizziamo i quattro file responsabili della trasformazione numerica dei dati tabellari/tensoriali e della costruzione delle architetture neurali:
1. [`src/preprocessing/scaler.py`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/src/preprocessing/scaler.py)
2. [`src/preprocessing/aggregator.py`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/src/preprocessing/aggregator.py)
3. [`src/models/model.py`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/src/models/model.py)
4. [`src/models/autoencoder.py`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/src/models/autoencoder.py)

---

## File 1: [`src/preprocessing/scaler.py`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/src/preprocessing/scaler.py) (189 righe)

### A. Identità e responsabilità
Implementa la **standardizzazione Z-score per sequenza MRI, calibrata esclusivamente sul training set di ciascun fold**.
Risolve due problemi specifici degli embedding BrainIAC:
1. **Collinearità e componente anatomica comune:** come documentato nella EDA, i vettori grezzi hanno similarità coseno ~0.98 tra pazienti diversi e scale distributive differenti tra `T1`, `T1gd`, `T2` e `Flair`. Standardizzare ciascuna sequenza separatamente centra la distribuzione attorno a zero ed evita che una sequenza domini le altre nella fase successiva di aggregazione.
2. **Prevenzione del data leakage nello scaling:** calcolare media e deviazione standard sull'intero dataset prima dello split farebbe trapelare informazioni statistiche del validation/test set nel training.

### B. Tecnologie e concetti
- **Standardizzazione Z-score:** trasformazione $z = \frac{x - \mu}{\sigma}$ applicata indipendentemente per ogni colonna di feature (`f0`..`f767`) e per ogni sequenza (`T1`, `T1gd`, `T2`, `Flair`), per un totale di $4 \times 768$ coppie $(\mu, \sigma)$.
- **Pattern `fit` / `transform` / `fit_transform` (stile scikit-learn):** separa l'apprendimento dei parametri (`fit`, da chiamare solo sul training fold) dalla loro applicazione (`transform`, da usare su train, validation e test).
- **Stabilità numerica (`ddof=0`, `epsilon`, `float64` → `float32`, maschera a varianza nulla):** medie e deviazioni standard sono calcolate in doppia precisione (`float64`) per evitare errori di cancellazione numerica, poi memorizzate in `float32` per compatibilità e memoria con TensorFlow/Keras; le feature quasi costanti ($\sigma \le \epsilon$) vengono mappate a `0.0` senza dividere per zero.

### C. Analisi dettagliata del codice
- **Dataclass `_SequenceStats`** (righe `21–28`): contenitore privato che memorizza per una singola sequenza i tre array NumPy `mean` (`float32`), `scale` (`float32`) e `zero_variance_mask` (`bool`).
- **Classe `PerSequenceStandardScaler`** (righe `31–189`):
  - **`__init__(self, config)`** (righe `51–71`): legge da `config.preprocessing` l'ordine delle sequenze (`self.sequences`), il prefisso delle feature (`self.feature_prefix`) e la soglia `self.eps` (`scaling.epsilon`, verificando che sia `> 0.0`). Inizializza `self._stats_by_seq` e `self._feature_cols`.
  - **`_resolve_feature_cols(self, df)`** (righe `73–88`): seleziona le colonne che iniziano con `self.feature_prefix`. Ordina usando `_sort_key`, che se il suffisso dopo il prefisso è numerico (`"0"`, `"1"`, `"10"`, ...) lo formatta con zero-padding a 8 cifre (`00000000`, `00000001`, `00000010`) così da preservare l'ordine numerico (`f2` prima di `f10`), altrimenti usa l'ordine lessicografico.
  - **`_validate_known_sequences(self, df, context)`** (righe `90–102`): verifica che tutti i valori nella colonna `sequence` appartengano all'insieme `self.sequences`; in caso contrario solleva `ValueError`.
  - **`fit(self, df_train)`** (righe `104–143`):
    - Controlla la presenza della colonna `"sequence"`, valida le sequenze, risolve le colonne delle feature e svuota `_stats_by_seq`.
    - Per ogni `seq` in `self.sequences`: estrae le righe corrispondenti (`vals` di forma `(n_train_rows, 768)` in `float64`). Se `vals.shape[0] == 0` solleva `ValueError` (ogni sequenza configurata deve essere presente nel training fold).
    - Calcola `mean = np.mean(vals, axis=0, dtype=np.float64)` e `std = np.std(vals, axis=0, ddof=0, dtype=np.float64)` (deviazione standard di popolazione).
    - Costruisce `zero_var_mask = (~np.isfinite(std)) | (std <= self.eps)` e `safe_scale = np.where(zero_var_mask, 1.0, std)` per evitare divisioni per zero. Salva il `_SequenceStats` in `float32`.
  - **`transform(self, df)`** (righe `145–185`):
    - Verifica che `fit` sia già stato chiamato (`RuntimeError` se `_stats_by_seq` è vuoto), che esista `"sequence"`, che le sequenze siano note e che la lista esatta delle colonne delle feature (`cols == self._feature_cols`) coincida con quella vista nel `fit`.
    - Copia il DataFrame (`out = df.copy()`), così l'input originale non viene mutato (*side-effect free*).
    - Per ogni `(seq, stats)`: costruisce la maschera booleana `mask = seq_col == seq`. Se nessuna riga corrisponde (`not mask.any()`), salta la sequenza senza errori (utile per sottoinsiemi ridotti). Altrimenti calcola `scaled = (raw - stats.mean) / stats.scale`, forza a `0.0` le colonne in `stats.zero_variance_mask`, applica `np.nan_to_num(scaled, nan=0.0, posinf=0.0, neginf=0.0)` in `float32`, e sovrascrive `out.loc[mask, cols]`.
  - **`fit_transform(self, df_train)`** (righe `187–189`): scorciatoia `self.fit(df_train).transform(df_train)`.

### D. Flusso di esecuzione interno
`scaler = PerSequenceStandardScaler(config)` → `df_train_scaled = scaler.fit_transform(df_train)` (fissa `_feature_cols` e `_stats_by_seq`) → `df_val_scaled = scaler.transform(df_val)` (riusa esattamente `_stats_by_seq` del train senza ricalcolare nulla).

### E. Relazioni con altri file
- **Importa:** solo libreria standard, `numpy` e `pandas`.
- **Importato da:** [`src/training/nested_cv.py`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/src/training/nested_cv.py), [`tests/test_preprocessing.py`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/tests/test_preprocessing.py) e [`tests/test_config_and_inner_splits.py`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/tests/test_config_and_inner_splits.py).
- Il DataFrame scalato in uscita viene passato direttamente a `aggregate_sequences()` in [`src/preprocessing/aggregator.py`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/src/preprocessing/aggregator.py).

### F. Decisioni di design
Come documentato nella docstring alle righe `34–48`, applicare lo Z-score *prima* dell'aggregazione preserva le differenze statistiche tra sequenze MRI (es. `T2` vs `T1gd`) a costo di dover gestire 4 set di statistiche. L'alternativa (aggregare prima e scalare dopo) mescolerebbe distribuzioni diverse prima di normalizzarle.

### G. Esempio pratico
In un fold esterno con 40 pazienti in train (es. 50 timepoint = 200 righe) e 10 in validation (es. 13 timepoint = 52 righe), `scaler.fit_transform(df_train)` calcola media e std su 50 righe per `T1`, 50 per `T1gd`, 50 per `T2`, 50 per `Flair`; poi `scaler.transform(df_val)` applica le stesse medie/std alle 13 righe per sequenza della validazione.

---

## File 2: [`src/preprocessing/aggregator.py`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/src/preprocessing/aggregator.py) (246 righe)

### A. Identità e responsabilità
Trasforma il DataFrame tabellare "lungo" (4 righe per `patient_id`, una per sequenza MRI) in **array/tensori NumPy pronti per l'addestramento**, raggruppati per `patient_id` secondo una strategia configurabile (`mean`, `concat`, `per_sequence`, `tokens`).

### B. Tecnologie e concetti
- **`typing.Literal`**: restringe staticamente il tipo di `AggregationStrategy` ai soli 4 valori ammessi.
- **Rappresentazioni multi-modali per sequenze MRI:**
  - `mean`: media delle 4 sequenze → `(N, 768)`. Riduce drasticamente i parametri del classificatore a valle (utile con pochi dati).
  - `concat`: concatenazione nell'ordine fisso `[T1, T1gd, T2, Flair]` → `(N, 3072)`. Mantiene informazione specifica di sequenza ma quadruplica la dimensionalità di ingresso.
  - `per_sequence`: mantiene 4 righe separate per osservazione → `(4N, 768)`, popolando anche `sequences`.
  - `tokens`: tensore 3D `(N, 4, 768)`, dove ogni sequenza è un token distinto in un ordine fisso (progettato per il futuro Autoencoder/Transformer).

### C. Analisi dettagliata del codice
- **Tipo `AggregationStrategy`** (riga `24`): `Literal["mean", "concat", "per_sequence", "tokens"]`.
- **Dataclass `AggregatedDataset`** (righe `27–51`): contenitore immutabile (`frozen=True`) con campi: `features` (`np.ndarray`), `patient_ids` (`list[str]`, ID di timepoint o sintetici), `base_patient_ids` (`list[str]`), `sequences` (`list[str] | None`), `sequence_order` (`tuple[str, ...]`), `strategy`, `os_1y` (`np.ndarray | None`), `pfs_1y` (`np.ndarray | None`).
- **`_get_feature_columns(df, feature_prefix="f")`** (righe `54–64`): estrae e ordina numericamente le colonne delle feature (logica identica a `_resolve_feature_cols` in `scaler.py`).
- **`aggregate_sequences(df, config)`** (righe `67–246`):
  - Righe `78–96`: valida `strategy`, estrae `feature_prefix`, `strict_sequences`, `allow_duplicates`, `sequence_order`, e verifica che `df` contenga `"patient_id"` e `"sequence"`.
  - Righe `102–104`: determina `has_labels = ("OS_1y" in df.columns) and ("PFS_1y" in df.columns)` (permette di aggregare sia dati etichettati che sintetici non etichettati).
  - Righe `114–216`: ciclo su `df.groupby("patient_id", sort=False)` (preserva l'ordine di apparizione dei pazienti nel DataFrame):
    1. Calcola `base_id`: se `is_synthetic_patient_id(pid_str)` è True mantiene `pid_str` intero; altrimenti usa `extract_real_patient_id(pid_str)`. *(Motivo: i timepoint reali longitudinali condividono lo stesso `base_patient_id` per l'aggregazione delle metriche a livello paziente, mentre ogni ID sintetico rappresenta una chimera indipendente.)*
    2. Verifica duplicati di sequenza (`if not allow_duplicates and seq_series.duplicated().any()` → `ValueError`).
    3. Se `strict_sequences=True`, verifica che il set delle sequenze dell'osservazione coincida esattamente con `expected_set`.
    4. Costruisce `present_seqs` rispettando rigorosamente l'ordine `sequence_order` della configurazione (non l'ordine casuale delle righe nel CSV!).
    5. Se `has_labels`, verifica che `OS_1y` e `PFS_1y` abbiano valore unico tra le sequenze del timepoint.
    6. Estrae in `seq_to_vec` un vettore `float32` `(768,)` per ogni sequenza (facendo la media se `allow_duplicates=True`, altrimenti prendendo `vecs[0]`).
    7. Applica la strategia:
       - `mean` (righe `162–171`): `np.stack(...).mean(axis=0)` → vettore `(768,)`.
       - `concat` (righe `173–188`): richiede tutte le sequenze di `sequence_order`, poi `np.concatenate(..., axis=0)` → vettore `(3072,)`.
       - `tokens` (righe `190–205`): richiede tutte le sequenze di `sequence_order`, poi `np.stack(..., axis=0)` → matrice `(4, 768)`.
       - `per_sequence` (righe `207–216`): appende una voce per ogni sequenza in `present_seqs`, tracciando il nome sequenza in `out_sequences`.
  - Righe `218–236`: impila i risultati (`np.stack` → `(N, 4, 768)` per `tokens`; `np.vstack` → `(N, D)` per le altre strategie) oppure crea un array vuoto con la shape corretta se `df` era vuoto.
  - Righe `238–247`: restituisce l'`AggregatedDataset` con `os_1y` e `pfs_1y` in `float32` (o `None`).

### D. Flusso di esecuzione interno
`DataFrame scalato` → validazione parametri & colonne → `groupby("patient_id", sort=False)` → verifica sequenze & coerenza etichette per osservazione → costruzione vettore/matrice secondo `strategy` → assemblaggio array NumPy `float32` → `AggregatedDataset`.

### E. Relazioni con altri file
- **Importa:** `extract_real_patient_id`, `is_synthetic_patient_id` da [`src/data/loader.py`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/src/data/loader.py).
- **Importato da:** [`src/training/nested_cv.py`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/src/training/nested_cv.py), [`tests/test_preprocessing.py`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/tests/test_preprocessing.py) e [`tests/test_config_and_inner_splits.py`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/tests/test_config_and_inner_splits.py).

### F. Decisioni di design
- **Ordine canonico delle sequenze:** grazie a `present_seqs = [s for s in sequence_order if s in actual_set]`, anche se nel CSV le 4 righe di un paziente compaiono come `Flair, T2, T1, T1gd`, in `concat` e `tokens` verranno sempre riordinate secondo `[T1, T1gd, T2, Flair]`.
- **De-duplicazione di logica minore:** `_get_feature_columns` replica `_resolve_feature_cols` di `scaler.py` (un candidato naturale per eventuale helper condiviso, segnalato tra le osservazioni architetturali in Parte 7).

### G. Esempio pratico
Durante il tuning in `nested_cv.py`, per testare un candidato con `aggregation_strategy = "concat"` invece di `"mean"`, `nested_cv.py` crea una copia del `config` con `preprocessing.aggregation.strategy = "concat"` e chiama `aggregate_sequences(df_scaled, cfg)`. A partire dallo stesso `df_scaled` (200 righe = 50 timepoint × 4 sequenze), `aggregate_sequences` produce un `AggregatedDataset` con `features.shape == (50, 3072)`, `patient_ids` lungo 50, e `os_1y.shape == (50,)`.

---

## File 3: [`src/models/model.py`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/src/models/model.py) (270 righe)

### A. Identità e responsabilità
È la **factory dei modelli Keras** per la classificazione multi-output (`OS_1y` e `PFS_1y`). Si occupa esclusivamente di leggere/validare i parametri architetturali e di compilazione, costruire la rete (MLP o baseline lineare) e fornire controlli di compatibilità su tensori di input e dizionari di target prima dell'addestramento.

### B. Tecnologie e concetti
- **Keras Functional API (`keras.Input`, `keras.Model`)**: a differenza di `keras.Sequential`, la Functional API consente facilmente architetture **multi-output** con un tronco (*trunk*) condiviso seguito da teste di predizione separate (qui un dizionario di output `{"OS_1y": ..., "PFS_1y": ...}`).
- **Multi-Task Learning (Hard Parameter Sharing)**: entrambi gli esiti clinici condividono i layer nascosti (`hidden_1`, `hidden_2`, ...), riducendo il rischio di overfitting rispetto a due reti completamente indipendenti su soli ~30–40 pazienti di training.
- **Regolarizzazione combinata L2 + Dropout**: ogni layer denso (inclusi i layer di uscita sigmoidei!) applica una penalità L2 ai pesi (`kernel_regularizer=keras.regularizers.l2(l2)`), e ogni layer nascosto è seguito da un `Dropout`.
- **Baseline lineare come caso limite (`hidden_units = []`)**: se `hidden_units` è vuota, non vengono aggiunti layer nascosti e ogni uscita diventa una regressione logistica con regolarizzazione L2 (`name="linear_baseline"`).

### C. Analisi dettagliata del codice
- **Costanti di modulo** (righe `23–32`):
  - `_ALLOWED_ARCHITECTURES = {"mlp"}`.
  - `_OPTIMIZERS = {"adam": keras.optimizers.Adam, "rmsprop": keras.optimizers.RMSprop}`.
  - `_MODEL_KEYS = ("architecture", "hidden_units", "activation", "dropout", "l2")` e `_COMPILE_KEYS = ("optimizer", "learning_rate", "loss_weights")`.
- **Helper privati** (righe `35–53`): `_is_positive_int`, `_is_number` (con `math.isfinite`), e `_to_dict` (converte ricorsivamente i `SimpleNamespace` in dizionari Python).
- **`get_model_params(config, overrides=None)`** (righe `56–79`):
  - Estrae `config.model` e `config.training` convertendoli in dict; raccoglie le sole chiavi `_MODEL_KEYS` + `_COMPILE_KEYS`.
  - Se `overrides` è fornito (es. una combinazione della grid search in `nested_cv.py`), controlla che tutte le chiavi siano note (altrimenti `ValueError`) e sovrascrive i valori nel dizionario `params` restituito, lasciando intatto `config`.
- **`validate_model_params(params, targets)`** (righe `82–136`):
  - `architecture` in `_ALLOWED_ARCHITECTURES`.
  - `hidden_units`: lista di interi positivi (lista vuota ammessa!).
  - `activation`: stringa riconosciuta da `keras.activations.get(activation)`.
  - `dropout`: numero finito in $[0, 1)$.
  - `l2`: numero finito $\ge 0$.
  - `optimizer` in `{"adam", "rmsprop"}`; `learning_rate > 0`.
  - `loss_weights`: `Mapping` con chiavi esattamente uguali a `set(targets)` e tutti pesi `> 0`.
- **`build_model(config, input_shape, seed=None, overrides=None)`** (righe `138–212`):
  - Legge `targets = list(config.experiment.targets)`, ottiene e valida `params`.
  - Verifica che `input_shape` sia una tupla 1D `(n_features,)` con `n_features > 0`.
  - Se `seed is not None`, chiama `keras.utils.set_random_seed(seed)` (inizializza i generatori TensorFlow/Keras oltre a Python/NumPy per l'inizializzazione dei pesi).
  - Costruisce `inputs = keras.Input(shape=input_shape, name="embedding")`.
  - Loop su `params["hidden_units"]`: per ogni `units` crea `Dense(units, activation=..., kernel_regularizer=l2(...), name=f"hidden_{i}")` + `Dropout(dropout, name=f"dropout_{i}")`.
  - Crea il dizionario `outputs`: per ogni `target` in `targets`, una testa `Dense(1, activation="sigmoid", kernel_regularizer=l2(...), name=target)(x)`.
  - Istanzia `keras.Model(inputs=inputs, outputs=outputs, name="mlp" if hidden_units else "linear_baseline")`.
  - Compila con l'ottimizzatore scelto, `loss={target: "binary_crossentropy" for target in targets}` e `loss_weights={target: float(...) for target in targets}`.
- **`check_input_compatibility(model, features)`** (righe `215–236`):
  - Verifica che `features` abbia dimensione `(n_samples, *expected)` dove `expected = tuple(model.inputs[0].shape)[1:]`, che `n_samples > 0`, che il dtype sia numerico e che tutti i valori siano finiti (no `NaN`/`inf`).
- **`check_target_compatibility(model, labels, n_samples=None)`** (righe `239–270`):
  - Verifica che `labels` sia un `Mapping` con chiavi identiche a `set(model.output_names)`.
  - Per ogni target: converte in `np.ndarray`, accetta sia `(N,)` sia `(N, 1)` (schiacciando a `(N,)`), controlla la lunghezza `n_samples` (se passata), e verifica che tutti i valori siano strettamente `0` o `1` (`np.isin(array, (0, 1)).all()`).

### D. Flusso di esecuzione interno
`build_model(config, input_shape, seed, overrides)` → `get_model_params` → `validate_model_params` → validazione `input_shape` → `keras.utils.set_random_seed(seed)` → costruzione grafo Functional API (Input → [Dense + Dropout]* → dict di Dense(1, sigmoid)) → `model.compile(...)` → ritorna `keras.Model`.

### E. Relazioni con altri file
- **Non importa** altri moduli di `src/`.
- **Importato da:**
  - [`src/training/trainer.py`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/src/training/trainer.py) (`check_input_compatibility`, `check_target_compatibility`).
  - [`src/training/nested_cv.py`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/src/training/nested_cv.py) (`build_model`, `get_model_params`, `validate_model_params`).
  - [`tests/test_model.py`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/tests/test_model.py) e [`tests/test_trainer.py`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/tests/test_trainer.py).

### F. Decisioni di design
- **Uscite nominate per dizionario anziché un unico layer `Dense(2)`:** usare `{target: Dense(1, sigmoid, name=target)}` permette a Keras di tracciare e pesare automaticamente le due loss (`OS_1y_loss`, `PFS_1y_loss`) e consente a `predict_probabilities` di accedere direttamente alle predizioni per nome target senza dipendere dall'ordine posizionale di un vettore a 2 colonne.
- **Validazione separata in `model.py`:** coerente con `ConfigLoader` (`src/utils/config.py`), che non importa TensorFlow/Keras e lascia a `model.py` la verifica di attivazioni e ottimizzatori Keras.

### G. Esempio pratico
Con `experiment_config.yaml` e un candidato della grid search `overrides={"hidden_units": [64, 32], "dropout": 0.5, "l2": 0.01}` su dati aggregati con `concat` (`input_shape=(3072,)`):
`build_model` costruisce un modello `mlp` con `Input(3072)` → `hidden_1(64, relu, l2=0.01)` → `dropout_1(0.5)` → `hidden_2(32, relu, l2=0.01)` → `dropout_2(0.5)` → due teste indipendenti `OS_1y(1, sigmoid, l2=0.01)` e `PFS_1y(1, sigmoid, l2=0.01)`.

---

## File 4: [`src/models/autoencoder.py`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/src/models/autoencoder.py) (51 righe)

### A. Identità e responsabilità
**Stato reale verificato nel codice:** questo file attualmente **non contiene alcun codice eseguibile**. Contiene esclusivamente una docstring di progettazione (righe `1–51`) che specifica l'architettura e le firme previste per un futuro **Autoencoder / Transformer a 2 fasi** su token multi-sequenza `(batch, 4, 768)`.

### B. Tecnologie e concetti descritti nella specifica
- **Tokenization delle sequenze MRI:** i 4 embedding BrainIAC (`T1`, `T1gd`, `T2`, `Flair`) formano una sequenza di lunghezza 4 (`(batch, 4, 768)`), già prodotta da `aggregate_sequences` con `strategy="tokens"`.
- **Sequence Positional Embedding apprendibile:** layer custom `SequencePositionalEmbedding` di forma `(1, n_sequences, d_model)` per distinguere le 4 modalità MRI (altrimenti l'attenzione tra token sarebbe permutazione-invariante).
- **Interruttore di ablazione `attention_on`:** confronta `MultiHeadAttention(heads=4) + Residual + LayerNorm + FFN` contro un blocco `FFN` per-token isolato (senza scambio tra sequenze).
- **Apprendimento a 2 fasi (Pre-training non supervisionato + Fine-tuning supervisionato):**
  - *Fase 1:* Encoder + Decoder allenati con MSE sui dati sintetici/non etichettati per comprimere `(batch, 4, 768)` in uno spazio latente `z` di dimensione `k` (`16, 32, 64`).
  - *Fase 2:* L'Encoder (congelato o fine-tuned) alimenta una testa MLP a 2 uscite (`OS_1y`, `PFS_1y`) con BCE.

### C. Analisi dettagliata del contenuto
- Righe `3–34`: diagramma ASCII completo di Encoder, Fase 1 (Decoder MSE) e Fase 2 (Classificatore MLP BCE).
- Righe `38–50`: elenco delle 5 entità pianificate da implementare:
  1. `SequencePositionalEmbedding(keras.layers.Layer)`
  2. `build_encoder(input_shape, d_model, latent_dim, attention_on, num_heads, dropout, l2) -> keras.Model`
  3. `build_decoder(latent_dim, output_shape, d_model, dropout, l2) -> keras.Model`
  4. `build_autoencoder_phase1(config, input_shape, seed, overrides) -> tuple[keras.Model, keras.Model]`
  5. `build_classifier_phase2(encoder, config, seed, overrides) -> keras.Model`

### D–E. Flusso e relazioni
- **Nessuna relazione runtime attuale:** non è importato da alcun file di `src/`, `scripts/` o `tests/`.
- **Collegamenti predisposti negli altri moduli:**
  - [`src/data/loader.py`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/src/data/loader.py#L82-L119) espone `load_synthetic_unlabeled_dataset()` esplicitamente per la Fase 1 dell'autoencoder.
  - [`src/data/splitter.py`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/src/data/splitter.py#L67) espone `eligible_synthetic_ids` (intero pool senza sottocampionamento) per la Fase 1.
  - [`src/preprocessing/aggregator.py`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/src/preprocessing/aggregator.py#L190-L205) implementa `strategy == "tokens"` per generare i tensori `(N, 4, 768)`.

### F. Decisioni di design e implicazioni
Il progetto è chiaramente costruito in modo incrementale (*milestone-based*): il repository attuale completa e consolida la pipeline di validazione, preprocessing, baseline MLP/lineare e Nested CV sui soli dati reali (`experiment_config.yaml`), mentre i ganci infrastrutturali per i sintetici e per l'autoencoder sono già stati predisposti ma la parte `autoencoder.py` è ancora allo stadio di blueprint progettuale.

---

Analyzed trainer.py:L1-259
Analyzed nested_cv.py:L1-600
Analyzed nested_cv.py:L601-1162

# Parte 4: Motore di Addestramento e Orchestrazione della Nested CV (`src/training/`)

In questa parte analizziamo i tre file del package `src/training/`:
1. [`src/training/__init__.py`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/src/training/__init__.py)
2. [`src/training/trainer.py`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/src/training/trainer.py)
3. [`src/training/nested_cv.py`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/src/training/nested_cv.py)

---

## File 1: [`src/training/__init__.py`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/src/training/__init__.py) (21 righe)

### A. Identità e responsabilità
È il file di facciata (*barrel export*) del package `src.training`. Espone le API pubbliche principali di [`nested_cv.py`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/src/training/nested_cv.py) consentendo import più brevi (`from src.training import run_nested_cv`).

### C. Analisi dettagliata
- Righe `3–11`: re-importa `CandidateSpec`, `NestedCVResult`, `OuterFoldResult`, `build_candidate_grid`, `predict_probabilities`, `run_nested_cv`, `save_nested_cv_artifacts`.
- Righe `13–21`: definisce `__all__` per controllare l'interfaccia pubblica del package.
- *Nota di verifica:* `load_real_internal_dataset` e le funzioni di `trainer.py` non sono incluse in `__all__`; infatti [`scripts/run_nested_cv.py`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/scripts/run_nested_cv.py#L152) e [`tests/test_trainer.py`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/tests/test_trainer.py#L10) importano direttamente da `src.training.nested_cv` e `src.training.trainer`.

---

## File 2: [`src/training/trainer.py`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/src/training/trainer.py) (259 righe)

### A. Identità e responsabilità
Incapsula il **ciclo di addestramento di una singola rete Keras** già costruita da `build_model()`, gestendo due regimi distinti della Nested CV:
1. **Addestramento con Early Stopping (`train_with_early_stopping`)** sui fold interni, per individuare l'epoca ottimale ed evitare overfitting.
2. **Addestramento a epoche fisse (`train_fixed_epochs`)** nel refit sul fold esterno completo, dove non esiste più un validation set separato su cui monitorare l'arresto precoce.

### B. Tecnologie e concetti
- **Early Stopping con `restore_best_weights`**: monitora la loss di validazione e interrompe il training se non migliora per `patience` epoche consecutive, ripristinando i pesi dell'epoca con loss minima.
- **Anti-leakage tramite stato dell'ottimizzatore (`optimizer.iterations`)**: in Keras, ogni step di discesa del gradiente incrementa `model.optimizer.iterations`. Controllare che sia `0` garantisce matematicamente che un modello già addestrato su un fold non possa essere riutilizzato per errore in un altro fold.
- **Mediana con arrotondamento *half-up* (`math.floor(median + 0.5)`)**: nella scelta delle epoche di refit sui fold esterni si usa la mediana delle migliori epoche dei fold interni (robusta agli outlier rispetto alla media), arrotondando i mezzi punti per eccesso (es. `[10, 11]` → mediana `10.5` → `11`, evitando il *banker's rounding* di `round(10.5) == 10` in Python).

### C. Analisi dettagliata del codice
- **Dataclass `TrainingResult`** (righe `29–46`): contiene `model` (`keras.Model`), `history` (`dict[str, list[float]]` in float nativi Python, serializzabile in JSON), `epochs_trained` (`int`) e `best_epoch` (`int | None = None`).
- **Validazione configurazione** (righe `49–103`):
  - `_is_int` (righe `49–50`): intero stretto (esclude `bool`).
  - `get_training_params(config)` (righe `53–63`): legge `batch_size`, `max_epochs` e `early_stopping.{monitor, patience, restore_best_weights}` da `config.training`.
  - `validate_training_params(params)` (righe `66–103`): impone `batch_size > 0`, `max_epochs > 0`, `monitor` stringa che inizia con `"val_"` e finisce con `"loss"` (così vale sempre la semantica "minore è meglio"), `patience >= 0`, `restore_best_weights` booleano.
- **Guardie e preparazione dati** (righe `106–135`):
  - `_check_untrained(model)` (righe `106–115`): verifica che `model.optimizer` esista e che `int(np.asarray(optimizer.iterations)) == 0`.
  - `_prepare(model, features, labels)` (righe `118–130`): converte `features` in `float32`, chiama `check_input_compatibility` e `check_target_compatibility` di [`src/models/model.py`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/src/models/model.py), e rimodella ogni vettore di target in `(n_samples, 1)` `float32` per allinearsi all'uscita `Dense(1)` di Keras.
  - `_to_plain_history` (righe `133–134`): converte i valori di `fit_history.history` in `float` Python standard.
- **`train_with_early_stopping(...)`** (righe `137–203`):
  - Valida i parametri, verifica `_check_untrained`, prepara train e val.
  - Crea `keras.callbacks.EarlyStopping(monitor=..., patience=..., restore_best_weights=...)`.
  - Se `seed is not None`, chiama `keras.utils.set_random_seed(seed)` subito prima di `model.fit(...)` (rende deterministico lo `shuffle=True` dei batch a ogni epoca).
  - Esegue `model.fit(..., validation_data=(x_val, y_val), shuffle=True, callbacks=[early_stopping])`.
  - Verifica che `monitor` sia presente in `history`, e calcola `best_epoch = int(np.argmin(monitored)) + 1` (indicizzato da 1).
- **`train_fixed_epochs(...)`** (righe `206–245`):
  - Verifica `n_epochs > 0`, `_check_untrained`, prepara train, applica `seed` opzionale, chiama `model.fit` per `n_epochs` esatte senza validation né callback; ritorna `TrainingResult(..., best_epoch=None)`.
- **`median_best_epoch(best_epochs)`** (righe `248–259`):
  - Verifica che `best_epochs` sia non vuota e composta da interi positivi; restituisce `math.floor(float(np.median(best_epochs)) + 0.5)`.

### D. Flusso di esecuzione interno
- *Regime fold interno:* `validate_training_params` → `_check_untrained` → `_prepare(train)` & `_prepare(val)` → `set_random_seed` → `model.fit` con `EarlyStopping` → estrazione `best_epoch` via `argmin`.
- *Regime refit esterno:* `validate_training_params` → check `n_epochs` → `_check_untrained` → `_prepare(train)` → `set_random_seed` → `model.fit` senza callback.

### E. Relazioni con altri file
- **Importa:** `check_input_compatibility`, `check_target_compatibility` da [`src/models/model.py`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/src/models/model.py).
- **Importato da:** [`src/training/nested_cv.py`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/src/training/nested_cv.py) e [`tests/test_trainer.py`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/tests/test_trainer.py).

### F. Decisioni di design
- Separare `train_with_early_stopping` e `train_fixed_epochs` da `nested_cv.py` mantiene `trainer.py` completamente agnostico rispetto ai DataFrame, ai pazienti longitudinali, allo scaling e alla cross-validation.
- Nota critica: `validate_training_params` controlla che `restore_best_weights` sia un `bool`, ma non impedisce `restore_best_weights=False`; se configurato a `False`, `TrainingResult.model` conterrebbe i pesi dell'ultima epoca anziché quelli di `best_epoch` (in `experiment_config.yaml` è impostato a `true`).

### G. Esempio pratico
Se nei 4 fold interni di un candidato `EarlyStopping` si ferma con migliori epoche `[35, 42, 38, 50]`, `median_best_epoch([35, 42, 38, 50])` calcola `floor(40.0 + 0.5) = 40`. Nel refit esterno, `nested_cv.py` crea un nuovo modello con `build_model` e chiama `train_fixed_epochs(..., n_epochs=40)`.

---

## File 3: [`src/training/nested_cv.py`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/src/training/nested_cv.py) (1.162 righe)

### A. Identità e responsabilità
È il **cuore orchestratore dell'esperimento completo di Nested Cross-Validation sui soli dati reali**. Coordina l'intero ciclo sperimentale: caricamento sicuro della coorte reale interna, costruzione deterministica della griglia di iperparametri, esecuzione dei 5 fold esterni × 4 fold interni, caching del preprocessing per strategia, selezione dei modelli, refit esterno, pooling OOF a livello paziente, bootstrap degli intervalli di confidenza, diagnostica di coerenza clinica, congelamento della configurazione canonica ("M6") ed esportazione di tutti gli artefatti (CSV, JSON, YAML).

### B. Tecnologie e concetti
- **Nested Cross-Validation (5 outer × 4 inner):** separa nettamente *model selection* (ciclo interno) e *performance estimation* (ciclo esterno). Ogni valutazione esterna usa un modello i cui iperparametri e numero di epoche sono stati scelti esclusivamente dentro il corrispondente training fold esterno.
- **Caching del preprocessing per strategia (`inner_data_cache`):** poiché nello spazio di ricerca i candidati variano su strategia di aggregazione (`mean`, `concat`) e iperparametri di rete (`hidden_units`, `dropout`, `l2`), scaling e aggregazione dipendono *solo* da `(strategy, inner_fold_idx)`, non dagli iperparametri della rete. Precalcolarli una volta per strategia evita lavoro ridondante.
- **Gerarchia deterministica dei seed + `keras.backend.clear_session()`:** su centinaia di addestramenti consecutivi (5 × 4 × 16 + 5 = **325** modelli con la griglia attuale), `clear_session()` libera il grafo TensorFlow/Keras evitando accumulo di memoria e rallentamenti; i seed derivati aritmeticamente da `base_seed` garantiscono indipendenza tra fold e riproducibilità esatta.
- **Congelamento canonico M6 su tutti i 20 fold interni:** oltre alla valutazione unbiased dei 5 fold esterni, il modulo aggrega le prestazioni di ciascun candidato sui $5 \times 4 = 20$ fold interni (senza toccare le metriche dei fold esterni!) per congelare un'unica configurazione canonica esportata in `canonical_m6_config.yaml`, pronta per valutazioni successive (es. coorte esterna o esperimenti con dati sintetici).

### C. Analisi dettagliata del codice

1. **Costanti e Dataclass di output (righe `80–201`)**:
   - `_ALLOWED_OVERRIDE_KEYS`: i soli 8 parametri di modello/compilazione sovrascrivibili nella griglia.
   - `_LOWER_IS_BETTER_METRICS = frozenset()`: tutte le metriche attive (`roc_auc`, `f1`, `accuracy`) vanno massimizzate.
   - `CandidateSpec` (righe `96–130`): rappresenta un candidato (`candidate_id` es. `"c000_mean"`, `candidate_idx`, `aggregation_strategy`, `model_overrides`). `to_flat_dict()` serializza liste/dict con `json.dumps` per i CSV.
   - `InnerCandidateSummary` (righe `133–153`): aggregato dei 4 fold interni per un candidato dentro un fold esterno.
   - `OuterFoldResult` (righe `156–180`): esito completo di un fold esterno (vincitore, epoca mediana, storia refit, predizioni OOF del fold, metriche, conteggi strati, tutti i riepiloghi interni).
   - `NestedCVResult` (righe `183–200`): risultato globale dell'intero esperimento.

2. **Helper di configurazione, filtro e caricamento (righe `203–274`)**:
   - `_namespace_to_plain` (righe `203–213`): converte `SimpleNamespace` e scalari NumPy (`np.generic.item()`) in tipi Python nativi per YAML/JSON.
   - `_config_with_strategy` (righe `216–220`): esegue `copy.deepcopy(config)` per cambiare `preprocessing.aggregation.strategy` senza mutare `config`.
   - `_filter_by_base_patients` (righe `223–228`): filtra il DataFrame confrontando `extract_real_patient_id(patient_id)` con l'insieme di `base_patient_ids` (mantenendo quindi tutti i timepoint longitudinali del paziente).
   - `_extract_target_dict` (righe `231–244`): estrae `{target: ndarray_float32}` da `AggregatedDataset`.
   - `load_real_internal_dataset` (righe `247–273`): legge il CSV reale interno, **rifiuta con `ValueError` la presenza di qualsiasi ID contenente `"__"`** (prevenzione di contaminazione da sintetici) e chiama opzionalmente `validate_dataframe_integrity`.

3. **Costruzione della griglia di ricerca: `build_candidate_grid(config)` (righe `276–332`)**:
   - Converte `config.tuning.search_space` in dict.
   - Ordina alfabeticamente le chiavi diverse da `aggregation_strategies` (`extra_keys = sorted(...)`), valida che siano in `_ALLOWED_OVERRIDE_KEYS` e che siano liste non vuote.
   - Per ogni strategia in `aggregation_strategies`, genera il prodotto cartesiano (`itertools.product`) delle liste di valori, assegnando ID progressivi `c000_mean`, `c001_mean`, ..., `c008_concat`, ... (con `experiment_config.yaml`: $2 \times 2 \times 2 \times 2 = 16$ candidati).

4. **Inferenza e ranking (righe `335–423`)**:
   - `predict_probabilities(model, features, targets, batch_size=16)` (righe `335–384`): verifica compatibilità input, chiama `model.predict(..., verbose=0)`, gestisce in modo difensivo tre formati possibili di ritorno di Keras (`Mapping` per output dict, `list/tuple` associato a `model.output_names`, o array singolo se c'è un solo target), appiattisce a 1D, controlla lunghezza, finitezza, intervallo $[-10^{-6}, 1+10^{-6}]$ e applica `np.clip(..., 0.0, 1.0)`.
   - `_metric_sort_value`, `_candidate_complexity_key`, `_rank_key_for_metrics` (righe `387–422`):
     - La chiave di ordinamento confronta prima la `selection_metric` (macro tra i target), poi i `tie_breaker_metrics` nell'ordine configurato, e infine uno spareggio di complessità che preferisce `mean` su `concat` (`0` vs `-1`), somma minore di `hidden_units` (`-total_units`), e `candidate_idx` più basso (`-candidate_idx`). Valori `NaN` sono mappati a `-inf` per finire sempre in fondo.

5. **Helper metriche veloci, preprocessing e coerenza (righe `425–531`)**:
   - `_make_fast_metric_fn` (righe `425–457`): closure ottimizzata usata nei 2.000 ricampionamenti bootstrap per evitare il costo di allocare dizionari completi in `compute_binary_metrics`. Calcola `roc_auc`, `accuracy`, `f1` con le stesse regole di `NaN` (es. `roc_auc` → `nan` se manca una classe; `f1` → `nan` se `2*tp + fp + fn == 0`).
   - `_scale_and_aggregate_pair` (righe `460–471`): istanzia un nuovo `PerSequenceStandardScaler`, fa `fit_transform(df_train)` e `transform(df_val)` senza rifittare, poi chiama `aggregate_sequences` su entrambi.
   - `_evaluate_predictions_by_target` (righe `474–499`): per ogni target aggrega le predizioni dai timepoint ai pazienti unici (`aggregate_predictions_to_patient_level`) e calcola le metriche binarie (`compute_binary_metrics`).
   - `_build_canonical_config_dict` (righe `502–531`): clona la configurazione originale, applica la strategia e gli override del vincitore globale dei 20 fold interni, e aggiunge la sezione `frozen_from_inner_cv`.

6. **Funzione principale `run_nested_cv(df_real, config, verbose=0)` (righe `534–986`)**:
   - Righe `550–569`: imposta `set_global_seed(base_seed)`, rifiuta eventuali ID sintetici (`"__"`), genera i candidati (`build_candidate_grid`) e i fold esterni (`generate_patient_folds(df_real, config, df_synth=None)`).
   - Righe `590–632` (inizio ciclo sui `outer_folds`):
     - Verifica `assert outer_train_set.isdisjoint(outer_val_set)`.
     - Filtra `df_outer_train` e `df_outer_val` per `base_patient_ids`.
     - Genera `inner_folds = generate_inner_patient_splits(df_outer_train, config, outer_fold_idx)`.
     - Popola `inner_data_cache[(strategy, inner_fold.fold_idx)]` verificando 3 invarianti anti-leakage (`inner_train` disgiunto da `inner_val`, entrambi disgiunti da `outer_val`) e fittando lo scaler solo su `df_in_train`.
   - Righe `634–733` (**Fase 1 — CV interna**):
     - Per ogni candidato e ogni fold interno: calcola `run_seed = base_seed + outer_idx * 10_000 + cand.candidate_idx * 100 + inner_fold.fold_idx`, chiama `keras.backend.clear_session()`, costruisce il modello, allena con `train_with_early_stopping`, predice su `agg_in_val`, aggrega a paziente unico e accumula metriche sia locali al fold esterno sia globali (`global_inner_metrics`, `global_inner_epochs`).
     - Calcola la media per target sui fold interni finiti (gestendo eventuali `NaN` in un singolo fold interno) e la media macro sui target, oltre a `median_best_epoch(fold_epochs)`.
   - Righe `735–763` (**Selezione interna**): verifica che almeno un candidato abbia `primary_metric` finita, seleziona `best_inner` via `max(..., key=_rank_key_for_metrics)`, incrementa `outer_win_counts`.
   - Righe `765–819` (**Fase 2 e 3 — Refit e Valutazione Esterna**):
     - Scala e aggrega `(df_outer_train, df_outer_val)` con la strategia vincitrice (scaler fittato su tutti i pazienti di `df_outer_train`).
     - Seed `refit_seed = base_seed + 500_000 + outer_idx * 1000`, `clear_session()`, `build_model`, `train_fixed_epochs(..., n_epochs=refit_epochs)`.
     - Valuta su `agg_out_val` tramite `predict_probabilities` e `_evaluate_predictions_by_target`. Salva `OuterFoldResult`.
   - Righe `823–880` (**Aggregazione Post-CV e Bootstrap**):
     - Per ogni target: calcola `fold_metric_summaries` (CI Student-t sui 5 fold esterni); raccoglie e ordina alfabeticamente le predizioni OOF di tutti i 50 pazienti unici (`pooled_records`), verificando l'assenza di duplicati; calcola `oof_metrics_by_target` globali; calcola `oof_bootstrap_cis` con seed `base_seed + 900_000 + t_idx * 100 + m_idx`.
   - Righe `882–920` (**Coerenza Clinica**):
     - Se abilitato (`check_clinical_consistency`) ed entrambi i target esistono, verifica che `OS_1y` e `PFS_1y` abbiano identico ordine di pazienti e chiama `check_clinical_consistency`.
     - Se `run_exploratory_consistency_correction` è `True`, calcola la correzione esplorativa su `OS_1y` senza mai sovrascrivere `oof_predictions`.
   - Righe `922–986` (**Congelamento Configurazione Canonica M6**):
     - Media ciascuna metrica su tutti i 20 fold interni per ogni candidato, calcola `median_best_epoch` globale sui 20 `best_epoch`, applica `_rank_key_for_metrics` per determinare `canonical_cand` e costruisce `canonical_m6_config_dict`.

7. **Esportazione artefatti: `save_nested_cv_artifacts(result, output_dir)` (righe `989–1162`)**:
   Crea `<output_dir>/tables/` e salva 8 file:
   1. `inner_cv_candidates.csv`: tutte le righe `(outer_fold × candidate)` con metriche interne e flag `selected_for_outer_fold`.
   2. `canonical_m6_selection.csv`: riepilogo per candidato sui 20 fold interni.
   3. `outer_fold_metrics.csv`: metriche e matrice di confusione per ogni `(outer_fold, target)`.
   4. `summary_metrics.csv`: confronto affiancato `fold_mean` + Student-t CI vs `oof_point_estimate` + Bootstrap CI.
   5. `oof_predictions.csv`: 1 riga per paziente unico reale (`base_patient_id`, `outer_fold_idx`, `timepoint_count`, `source_patient_ids`, `y_true_*`, `y_prob_*`).
   6. `summary_report.json`: report strutturato completo incluse note metodologiche su calibrazione OOF e validità descrittiva del CI Student-t.
   7. `training_histories.json`: curve delle loss durante i 5 refit esterni.
   8. `canonical_m6_config.yaml`: configurazione YAML congelata.

### D. Flusso di esecuzione interno
`run_nested_cv` → `build_candidate_grid` + `generate_patient_folds` → loop 5 fold esterni (`generate_inner_patient_splits` → cache scaling/aggregazione → loop 16 candidati × 4 fold interni con `train_with_early_stopping` → scelta vincitore → refit su train esterno con `train_fixed_epochs` → predizione OOF) → pooling 50 pazienti OOF → `summarize_fold_metrics` & `compute_patient_bootstrap_ci` → `check_clinical_consistency` → congelamento M6 sui 20 fold interni → `NestedCVResult` → `save_nested_cv_artifacts`.

### E. Relazioni con altri file
- **Importa da:** `loader.py`, `splitter.py`, `bootstrap_ci.py`, `metrics.py`, `model.py`, `aggregator.py`, `scaler.py`, `trainer.py`, `reproducibility.py`. È il modulo con il più alto *fan-out* dell'intera codebase.
- **Importato da:** [`src/training/__init__.py`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/src/training/__init__.py), [`scripts/run_nested_cv.py`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/scripts/run_nested_cv.py) e [`src/evaluation/plotting.py`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/src/evaluation/plotting.py) (per il type hint `NestedCVResult`).

### F. Decisioni di design e punti di attenzione
- **Pipeline attuale strettamente "real-only":** nonostante `splitter.py` supporti i sintetici, `run_nested_cv` passa esplicitamente `df_synth=None` (riga `568`) e blocca ogni ID con `"__"`. L'integrazione dei sintetici o dell'autoencoder richiederà un'estensione dedicata (o un nuovo orchestratore).
- **Duplicazione controllata di `_make_fast_metric_fn`:** replica la logica di `compute_binary_metrics` (`metrics.py`) per velocità nel bootstrap, rischiando divergenza futura se modificata una sola delle due (rischio però mitigato da test in `test_evaluation.py`).
- **Uso di `assert` nei controlli anti-leakage** (righe `594`, `620–622`, `672`, `850`, `892`): in esecuzione con `python -O` verrebbero saltati, anche se in esecuzione normale fungono da invarianti forti.

### G. Esempio pratico
Con [`configs/experiment_config.yaml`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/configs/experiment_config.yaml):
`build_candidate_grid` crea 16 candidati (`c000_mean`..`c007_mean` e `c008_concat`..`c015_concat`). In ognuno dei 5 fold esterni, per ogni strategia vengono precalcolati 4 split interni; ciascuno dei 16 candidati viene addestrato 4 volte (30 pazienti train, 10 val), poi il migliore (es. `c003_mean`) viene riaddestrato una volta su tutti i 40 pazienti esterni per la mediana delle sue 4 migliori epoche, e valutato sui 10 pazienti esterni. Al termine, le 50 predizioni OOF vengono aggregate in `oof_predictions.csv` e i 20 fold interni eleggono il modello canonico in `canonical_m6_config.yaml`.

---

Analyzed bootstrap_ci.py:L1-289
Analyzed metrics.py:L1-380
Analyzed plotting.py:L1-171
Analyzed plots.py:L1-621

# Parte 5: Valutazione Statistica, Metriche e Visualizzazione (`src/evaluation/`, `src/visualization/`)

In questa parte analizziamo i quattro moduli dedicati alla misura delle prestazioni, all'incertezza statistica, alla coerenza clinica e alla produzione dei grafici:
1. [`src/evaluation/bootstrap_ci.py`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/src/evaluation/bootstrap_ci.py)
2. [`src/evaluation/metrics.py`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/src/evaluation/metrics.py)
3. [`src/evaluation/plotting.py`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/src/evaluation/plotting.py)
4. [`src/visualization/plots.py`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/src/visualization/plots.py)

---

## File 1: [`src/evaluation/bootstrap_ci.py`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/src/evaluation/bootstrap_ci.py) (289 righe)

### A. Identità e responsabilità
Calcola gli **intervalli di confidenza (CI)** per le metriche di valutazione su campioni piccoli ($N=50$ pazienti reali). Affianca a ogni stima puntuale due indicatori complementari di incertezza:
1. **Student-t sui fold (`compute_student_t_ci`):** misura la variabilità tra i 5 fold esterni della CV.
2. **Bootstrap percentuale a livello paziente (`compute_patient_bootstrap_ci`):** stima l'incertezza campionaria sulle 50 predizioni OOF aggregate a paziente unico.

### B. Tecnologie e concetti
- **Intervallo t di Student vs Indipendenza nella CV:** nei $k$-fold i training set si sovrappongono al $(k-1)/k$ (qui 80%), quindi i punteggi dei fold non sono osservazioni i.i.d. Come dichiarato esplicitamente in docstring e report, il CI di Student-t è **puramente descrittivo** della stabilità tra split.
- **Bootstrap non parametrico stratificato sui pazienti:** ricampiona con reinserimento gli indici dei pazienti $B$ volte (es. $2.000$) senza assumere normalità della metrica. Con `stratified=True`, estrae separatamente dentro la classe `0` e la classe `1` mantenendo costante il numero di positivi e negativi: ciò è fondamentale per la `roc_auc` su campioni piccoli, perché un ricampionamento non stratificato rischierebbe di produrre replicati mono-classe (`NaN`).
- **Bootstrap sui percentili e asimmetria:** su campioni piccoli e metriche discrete (come `accuracy` o `f1`), `point_estimate` può occasionalmente cadere appena fuori da `[ci_low, ci_high]`; il modulo riporta i percentili grezzi senza forzature artificiali.

### C. Analisi dettagliata del codice
- **Dataclass `ConfidenceInterval`** (righe `51–72`): immutabile (`frozen=True`), memorizza `point_estimate`, `ci_low`, `ci_high`, `confidence_level`, `n_valid`, `n_invalid` e `method`.
- **`_validate_confidence_level(confidence_level)`** (righe `75–85`): rifiuta booleani (`TypeError`), valori non finiti o fuori dall'intervallo aperto `(0, 1)` (`ValueError`).
- **`compute_student_t_ci(values, confidence_level=0.95)`** (righe `90–160`):
  - Converte `values` in array 1D `float64`, separa i valori finiti (`valid_vals`) e conta eventuali `NaN`/`inf` in `n_invalid`.
  - Se `n_valid == 0`: ritorna `ConfidenceInterval` con tutti `NaN` e logga warning.
  - Se `n_valid < 2`: ritorna `point_estimate = mean_val` ma `ci_low = ci_high = NaN`.
  - Altrimenti calcola `sample_std = np.std(valid_vals, ddof=1)`, `se = sample_std / sqrt(n_valid)`, quantile critico `stats.t.ppf(1.0 - alpha / 2.0, df=n_valid - 1)`, e restituisce `mean_val ± t_crit * se` con `method="student_t_descriptive"`.
- **`compute_patient_bootstrap_ci(...)`** (righe `165–289`):
  - Valida `confidence_level`, `n_resamples >= 1` (intero non bool), array 1D di uguale lunghezza `>= 2`, probabilità finite in `[0.0, 1.0]`, etichette strettamente in `{0, 1}`.
  - Calcola `point_est = float(metric_fn(y_true_bin, y_prob_arr))` sul campione originale.
  - Istanzia un generatore isolato tramite `create_rng(random_state)` (da `src/utils/reproducibility.py`).
  - Precalcola `pos_indices` e `neg_indices`.
  - Ciclo `for _ in range(n_resamples)`:
    - Se `stratified and pos_indices.size > 0 and neg_indices.size > 0`: campiona `pos_indices` con reinserimento e `neg_indices` con reinserimento, poi concatena.
    - Altrimenti: `rng.integers(0, n_patients, size=n_patients)`.
    - Valuta `metric_fn(y_true_bin[sample_idx], y_prob_arr[sample_idx])`: se finito lo aggiunge a `valid_scores`, altrimenti incrementa `n_invalid`.
  - Se `n_valid == 0`, restituisce limiti `NaN`; altrimenti calcola `np.percentile(..., [100 * alpha/2, 100 * (1 - alpha/2)])` e restituisce `ConfidenceInterval` (`method="stratified_patient_bootstrap"` o `"patient_bootstrap"`).

### D–E. Flusso e relazioni
- **Importa:** `scipy.stats`, `numpy`, e `create_rng` da [`src/utils/reproducibility.py`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/src/utils/reproducibility.py).
- **Importato da:** [`src/evaluation/metrics.py`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/src/evaluation/metrics.py), [`src/training/nested_cv.py`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/src/training/nested_cv.py) e [`tests/test_evaluation.py`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/tests/test_evaluation.py).

### F. Decisioni di design
Accettare una callback generica `metric_fn(y_true, y_prob) -> float` disaccoppia il motore di ricampionamento bootstrap dalle specifiche metriche, permettendo a `nested_cv.py` di passare `_make_fast_metric_fn` (ottimizzata per 2.000 iterazioni) mantenendo la stessa API testabile su qualsiasi funzione.

---

## File 2: [`src/evaluation/metrics.py`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/src/evaluation/metrics.py) (380 righe)

### A. Identità e responsabilità
Gestisce tutta la **valutazione clinica e quantitativa a livello di paziente unico**:
1. Aggregazione delle predizioni da livello *timepoint* (es. 63 scansioni) a livello *paziente unico* (es. 50 pazienti) con tracciabilità completa.
2. Calcolo delle metriche binarie (`roc_auc`, `f1`, `accuracy`) e matrice di confusione.
3. Riepilogo tra fold tramite `bootstrap_ci.py`.
4. Diagnostica di coerenza clinica (`PFS_1y = 1 => OS_1y = 1`) e post-processing esplorativo non distruttivo.

### B. Tecnologie e concetti
- **Patient-level mean probability aggregation:** se un paziente ha due scansioni (`baseline` e `pre-bx`), le due probabilità predette vengono mediate in un'unica probabilità per paziente prima di calcolare ROC-AUC, F1 e Accuracy, evitando di contare due volte i pazienti longitudinali (che peraltro nella coorte interna appartengono per 9/13 alla classe favorevole `(1,1)`).
- **Coerenza clinica multi-task:** poiché `OS_1y` e `PFS_1y` hanno due teste sigmoidee indipendenti, la rete potrebbe predire $p(\text{PFS}) > p(\text{OS})$ o una combinazione binaria impossibile (`PFS=1, OS=0`). Il modulo diagnostica queste violazioni in sola lettura senza alterare le predizioni originali.

### C. Analisi dettagliata del codice
- **Costante `SCALAR_METRIC_NAMES`** (righe `16–20`): `("roc_auc", "f1", "accuracy")` — funge da contratto unico per tutto il progetto (usata in `nested_cv.py`, `plotting.py`, `scripts/run_nested_cv.py`).
- **Dataclass `PatientPredictions`** (righe `48–70`) e **`ClinicalConsistencyReport`** (righe `74–90`): entrambe `frozen=True`; `PatientPredictions` conserva anche `timepoint_counts` e `source_patient_ids` per garantire auditabilità completa in `oof_predictions.csv`.
- **Validatori privati** (righe `97–131`): `_validate_binary_labels`, `_validate_probabilities` (in `[0.0, 1.0]`), `_validate_threshold` (strettamente in `(0, 1)`).
- **`aggregate_predictions_to_patient_level(...)`** (righe `134–216`):
  - Convalida lunghezze identiche e **assenza di `patient_ids` duplicati** (un timepoint non può apparire due volte nello stesso gruppo di valutazione).
  - Verifica per ogni coppia `(tp_id, base_id)` che `extract_real_patient_id(tp_id) == base_id`.
  - Raggruppa per `base_id`, ordina alfabeticamente i pazienti e i timepoint interni, controlla che tutti i timepoint di uno stesso paziente abbiano `y_true` identica, e calcola `np.mean` delle probabilità.
- **`compute_binary_metrics(y_true, y_prob, threshold=0.5)`** (righe `219–293`):
  - Calcola `tp, tn, fp, fn` usando `y_prob_arr >= thresh`.
  - Se `n_pos == 0 or n_neg == 0`, logga warning e imposta `roc_auc = float("nan")` (niente numeri fittizi come `0.5` o `0.0`).
  - Se `2 * tp + fp + fn == 0`, logga warning e imposta `f1 = float("nan")`.
  - Calcola `accuracy = (tp + tn) / n_patients` e restituisce il dizionario completo con `confusion_matrix` e conteggi `n_patients`, `n_positive`, `n_negative`.
- **`summarize_fold_metrics(fold_metrics_list, confidence_level=0.95)`** (righe `297–317`):
  - Per ogni metrica in `SCALAR_METRIC_NAMES`, estrae i valori dai fold e delega a `compute_student_t_ci`. *(Nota: il `# TODO` alla riga 296 è ormai superato perché `nested_cv.py` passa già `config.evaluation.confidence_level`.)*
- **`check_clinical_consistency(...)`** (righe `320–360`):
  - Verifica univocità dei `base_patient_ids` e lunghezze identiche.
  - Calcola `prob_diff = pfs_arr - os_arr`: violazioni probabilistiche dove `prob_diff > 0.0`, violazioni binarie dove `(pfs_arr >= thresh) & (os_arr < thresh)`, e `max_probability_violation_margin = max(0.0, prob_diff)`.
- **`apply_exploratory_consistency_correction(prob_os, prob_pfs)`** (righe `363–380`):
  - Ritorna un **nuovo** array `np.maximum(os_arr, pfs_arr)` senza mutare mai gli input originali.

### D–E. Relazioni con altri file
- **Importa:** `extract_real_patient_id` da [`src/data/loader.py`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/src/data/loader.py); `ConfidenceInterval` e `compute_student_t_ci` da [`src/evaluation/bootstrap_ci.py`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/src/evaluation/bootstrap_ci.py).
- **Importato da:** [`src/training/nested_cv.py`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/src/training/nested_cv.py), [`src/evaluation/plotting.py`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/src/evaluation/plotting.py), [`scripts/run_nested_cv.py`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/scripts/run_nested_cv.py) e [`tests/test_evaluation.py`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/tests/test_evaluation.py).

### F. Decisioni di design
La restituzione esplicita di `NaN` + warning per metriche indefinite (anziché `zero_division=0` di scikit-learn) è una scelta metodologica sana: un fold con soli positivi non produce un F1 o AUC artificiosamente bassi/alti che falserebbero la media della CV, ma viene escluso e tracciato tramite `n_invalid`.

---

## File 3: [`src/evaluation/plotting.py`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/src/evaluation/plotting.py) (171 righe)

### A. Identità e responsabilità
Genera i **tre grafici diagnostici PNG della Nested CV** a partire da un oggetto `NestedCVResult`, salvandoli in `<output_dir>/figures/` in modalità *headless* (senza interfaccia grafica).

### B. Tecnologie e concetti
- **Backend Matplotlib `"Agg"` (`matplotlib.use("Agg")`)**: impostato prima di `import matplotlib.pyplot as plt` (righe `5–8`) per garantire il rendering su file anche su server Linux, container Docker o Kaggle Kernels privi di display X11.
- **Barre d'errore asimmetriche (`yerr=[err_low, err_high]`)**: necessarie perché gli intervalli di confidenza bootstrap percentili non sono simmetrici attorno a `point_estimate`.

### C. Analisi dettagliata del codice
- **`generate_nested_cv_figures(result, output_dir)`** (righe `16–171`):
  1. **Figura 1 — `inner_cv_candidates.png` (righe `24–59`)**: legge `result.canonical_m6_selection_table` e traccia barre affiancate per la ROC-AUC media nei 20 fold interni per ciascun target + la media macro tratteggiata (`hatch="//"`), con linea di riferimento casuale a `0.5`.
  2. **Figura 2 — `oof_roc_metrics.png` (righe `61–144`)**: griglia `(n_targets, 2)`:
     - Colonna sinistra: curva ROC OOF sui 50 pazienti unici (`roc_curve`, `roc_auc_score`) con il 95% Bootstrap CI riportato in legenda.
     - Colonna destra: barre per `roc_auc`, `f1`, `accuracy` con barre di errore asimmetriche dal 95% Bootstrap CI. Righe `101–110`: applica `max(0.0, ...)` agli scarti per evitare errori negativi se nel bootstrap percentile `point_estimate` cade leggermente fuori dall'intervallo (Matplotlib solleverebbe eccezione su `yerr < 0`!).
  3. **Figura 3 — `outer_refit_histories.png` (righe `146–169`)**: sovrappone le curve `refit_history["loss"]` dei 5 fold esterni indicando in legenda strategia scelta ed epoca mediana `E=...`.
  - Chiude esplicitamente ogni figura con `plt.close(fig)` per non saturare la memoria.

### D–E. Relazioni con altri file
- **Importa:** `SCALAR_METRIC_NAMES` da [`src/evaluation/metrics.py`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/src/evaluation/metrics.py) e `NestedCVResult` da [`src/training/nested_cv.py`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/src/training/nested_cv.py).
- **Importato da:** [`scripts/run_nested_cv.py`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/scripts/run_nested_cv.py#L187) (importazione lazy solo se `--no-plots` non è attivo).

### F. Decisioni di design e limiti
- Nella Figura 1 (`inner_cv_candidates.png`), le chiavi `f"{target}_roc_auc"` e `"macro_roc_auc"` sono cablate su `roc_auc`: funziona con l'attuale `SCALAR_METRIC_NAMES`, ma se la metrica di selezione diventasse un'altra senza includere `roc_auc` andrebbe parametrizzata.
- Impostare `matplotlib.use("Agg")` a livello di modulo è sicuro qui perché `plotting.py` viene importato solo alla fine dello script CLI (non in sessioni interattive notebook).

---

## File 4: [`src/visualization/plots.py`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/src/visualization/plots.py) (621 righe)

### A. Identità e responsabilità
Implementa le **tre figure scientifiche dell'Analisi Esplorativa dei Dati (EDA)** eseguita nel notebook `01_data_validation_and_eda.ipynb`: distribuzione dei target/timepoint (Fig. 1), analisi di collinearità coseno e dominanza Host A vs Donor B (Fig. 2), e proiezioni dello spazio latente PCA & UMAP/t-SNE per valutare compattezza e *domain shift* verso la coorte esterna (Fig. 3).

### B. Tecnologie e concetti
- **Seaborn + Matplotlib**: grafici statistici da pubblicazione (`countplot`, `heatmap`, `violinplot`, `scatterplot`) salvati a `300 DPI` in JPEG.
- **Cosine Similarity (`sklearn.metrics.pairwise.cosine_similarity`)**: misura l'allineamento direzionale tra vettori indipendentemente dalla norma euclidea ($\cos \theta = \frac{u \cdot v}{\|u\|\|v\|}$).
- **PCA vs UMAP (con fallback t-SNE):** la PCA cattura la struttura lineare globale (e viene fittata *solo* sui 50 pazienti reali interni prima di proiettare sintetici ed esterni); UMAP/t-SNE visualizza la topologia locale non lineare dell'intero manifold congiunto.

### C. Analisi dettagliata del codice
- **Configurazione di modulo** (righe `14–15`): imposta globalmente `sns.set_theme(style="whitegrid", context="paper", font_scale=1.15)` all'import e fissa `FIGURES_DIR = Path("results/figures")`.
- **Helper** (righe `18–46`): `_save_figure` (salva JPEG 300 DPI), `_get_feature_cols` (filtra colonne che iniziano con `"f"` nell'ordine del DataFrame), `_map_clinical_state` (mappa `(OS_1y, PFS_1y)` nei 3 stati leggibili).
- **`plot_target_distribution(df_real_in, df_synth, save=True)`** (righe `52–166`):
  - Raggruppa `df_real_in` per `base_id` contando `n_timepoints` (`"1 Scan"` vs `"2 Scans"`) e `df_synth` per `patient_id`.
  - Disegna 2 `countplot` affiancati con etichette numeriche sopra le barre (`ax.bar_label`) e salva `Fig1_Target_Distribution.jpeg`.
- **`plot_cosine_similarity_and_dominance(df_real_in, df_synth, save=True)`** (righe `172–405`):
  - **Pannello A (righe `193–200`):** per ciascuno dei 63 timepoint reali, calcola la matrice $4 \times 4$ di similarità coseno tra `[T1, T1gd, T2, Flair]` e ne fa la media.
  - **Z-score EDA (righe `202–224`):** per ogni sequenza, calcola la media per `base_id` (`real_seq_unique`) così da dare peso uguale a tutti i 50 pazienti (senza raddoppiare il peso dei 13 con 2 scansioni), fitta `StandardScaler()` e trasforma `df_real_z` e `df_synth_z`.
  - **Pannello B (righe `226–236`, `319–340`):** fa mean-pooling sulle 4 sequenze per paziente unico reale, estrae il triangolo superiore senza diagonale (`np.triu_indices(..., k=1)`, ovvero $\binom{50}{2} = 1225$ coppie) e confronta `Raw Embeddings` vs `Post Z-Score` con violin+boxplot.
  - **Pannello C (righe `238–294`, `342–371`):** per ogni ID sintetico `A...__B...`, estrae Host `A` e Donor `B` a livello di timepoint (con fallback su `base_id` se il timepoint esatto mancasse) e calcola la similarità coseno prima e dopo Z-score.
  - Restituisce `(fig, summary_df)` con medie e deviazioni standard delle 6 distribuzioni.
- **`plot_latent_space_projections(df_real_in, df_synth, df_real_out, df_gt=None, save=True, random_state=42)`** (righe `411–621`):
  - Applica Z-score per sequenza fittato solo sui 50 pazienti reali interni unici a tutte e tre le coorti (`df_r`, `df_s`, `df_e`), poi esegue mean-pooling per paziente (`50`, `225`, `12`).
  - Se `df_gt` è fornito, allinea le etichette reali esterne tramite `.loc[X_ext.index]`.
  - Fitta `PCA(n_components=2)` **solo** su `X_real` e proietta tutte e tre le coorti.
  - Prova `import umap` (`UMAP(n_neighbors=15, min_dist=0.15)`) su `X_all`; in caso di `ImportError` ripiega su `TSNE(n_components=2, perplexity=25, init="pca")`.
  - Costruisce griglia 2×2: riga superiore colorata per Coorte (usando `zorder` crescente `2 -> 3 -> 4` per far risaltare le 12 croci rosse esterne sopra i 225 punti sintetici); riga inferiore colorata per Stato Clinico con forma per Coorte. Salva `Fig3_Latent_Space_PCA_UMAP.jpeg`.

### D–E. Relazioni con altri file
- **Importa:** `extract_real_patient_id` da [`src/data/loader.py`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/src/data/loader.py).
- **Importato da:** [`notebooks/data_validation/01_data_validation_and_eda.ipynb`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/notebooks/data_validation/01_data_validation_and_eda.ipynb) (verificabile nella Parte 6).

### F. Decisioni di design e punti di attenzione
- **Differenza sottile di Z-score rispetto a `PerSequenceStandardScaler`:** qui nella EDA (`plots.py`), lo `StandardScaler` viene fittato sulle medie per `base_id` (50 righe per sequenza, peso uguale per paziente); nella pipeline di training (`scaler.py` + `nested_cv.py`), `PerSequenceStandardScaler` viene fittato su tutte le righe di timepoint del training fold (es. ~50 timepoint su 40 pazienti).
- **`_get_feature_cols` non ordina numericamente** a differenza di `scaler.py` e `aggregator.py` (si affida all'ordine già ordinato `f0..f767` nei CSV, ed è innocuo per media/PCA/coseno purché tutti i DataFrame abbiano lo stesso ordine di colonne).
- **Side effect all'import:** `sns.set_theme(...)` alla riga 14 modifica lo stile globale di Matplotlib/Seaborn appena il modulo viene importato; inoltre `FIGURES_DIR = Path("results/figures")` è fisso e non configurabile da parametro, motivo per cui gli output salvati nel repo sono poi stati archiviati in `results/data_validation/`.

---

Analyzed test_config_and_inner_splits.py:L1-393
Analyzed test_preprocessing.py:L1-506
Analyzed test_model.py:L1-140
Analyzed test_trainer.py:L1-182
Analyzed test_evaluation.py:L1-400
Ran read notebook cell sources · Exited with code 1
Ran read notebook cell sources
Analyzed canonical_m6_config.yaml:L1-88
Analyzed summary_report.json:L1-120
Ran check test coverage for nested_cv and plots
Ran check guida_kaggle_cli.md sections

# Parte 6: Configurazioni, Entry Point CLI/Kaggle, Notebook, Documentazione e Suite di Test

In questa parte completiamo l'analisi file-per-file esaminando:
1. File di configurazione ([`configs/config_preprocessing.yaml`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/configs/config_preprocessing.yaml), [`configs/experiment_config.yaml`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/configs/experiment_config.yaml))
2. Entry point CLI ([`scripts/validate_data.py`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/scripts/validate_data.py), [`scripts/run_nested_cv.py`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/scripts/run_nested_cv.py))
3. Esecuzione su Kaggle e Notebook EDA ([`kaggle_job/kaggle_runner.py`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/kaggle_job/kaggle_runner.py), [`kaggle_job/kernel-metadata.json`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/kaggle_job/kernel-metadata.json), [`notebooks/data_validation/01_data_validation_and_eda.ipynb`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/notebooks/data_validation/01_data_validation_and_eda.ipynb), [`notebooks/data_validation/kernel-metadata.json`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/notebooks/data_validation/kernel-metadata.json))
4. Documentazione ([`README.md`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/README.md), [`guida_kaggle_cli.md`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/guida_kaggle_cli.md), [`results/data_validation/report.md`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/results/data_validation/report.md))
5. Suite di test (`tests/test_*.py`) e architettura di testing.

---

## 1. Configurazioni YAML (`configs/`)

### File: [`configs/config_preprocessing.yaml`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/configs/config_preprocessing.yaml) (29 righe)
- **Responsabilità:** configurazione storica/minimale (milestone 3) per splitting e preprocessing con supporto ai rapporti sintetici (`synthetic_ratios: [0.0, 0.25, 0.5, 1.0, 2.0]`). Non include `evaluation`, `tuning`, `model`, `training`.
- **Utilizzo attuale:** mantenuta per retrocompatibilità e testata esplicitamente da `test_config_preprocessing_yaml_backward_compatibility` e `test_config_loader_yaml_and_nested_access`.

### File: [`configs/experiment_config.yaml`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/configs/experiment_config.yaml) (84 righe)
- **Responsabilità:** configurazione principale usata dalla pipeline Nested CV su soli dati reali (`pcnsl_real_only_nested_cv`).
- **Struttura delle sezioni:**
  - `experiment` (righe `1–6`): `random_seed: 42`, `targets: [OS_1y, PFS_1y]`.
  - `splitting` (righe `8–13`): `n_splits: 5`, `synthetic_ratios: [0.0]` (solo reali), `fold_seed_stride: 1`, `quota_integer_tol: 1.0e-9`.
  - `preprocessing` (righe `15–29`): feature con prefisso `f`, sequenze ordinate `[T1, T1gd, T2, Flair]`, `epsilon: 1.0e-8`, strategia di default `mean`, `strict_sequences: true`, `allow_duplicates: false`.
  - `evaluation` (righe `31–38`): soglia `0.5`, aggregazione paziente `mean_prob`, `bootstrap_resamples: 2000`, `bootstrap_stratified: true`, `confidence_level: 0.95`, `check_clinical_consistency: true`, `run_exploratory_consistency_correction: false`.
  - `tuning` (righe `40–61`): `protocol: nested_cv`, `inner_n_splits: 4`, `inner_seed_stride: 100`, metrica primaria `roc_auc`, tie-breaker `[f1, accuracy]`, `refit_epoch_strategy: median_best_epoch`, e `search_space` su 4 assi (`aggregation_strategies: [mean, concat]`, `hidden_units: [[32], [64, 32]]`, `dropout: [0.3, 0.5]`, `l2: [1.0e-3, 1.0e-2]`) per $2^4 = 16$ candidati.
  - `model` (righe `63–71`): base `mlp`, `hidden_units: [64, 32]`, `activation: relu`, `dropout: 0.3`, `l2: 1.0e-3`.
  - `training` (righe `73–84`): `adam` (`lr=1.0e-3`), `loss_weights: {OS_1y: 1.0, PFS_1y: 1.0}`, `batch_size: 16`, `max_epochs: 200`, `early_stopping` su `val_loss` con `patience: 20` e `restore_best_weights: true`.

---

## 2. Entry point CLI (`scripts/`)

### File: [`scripts/validate_data.py`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/scripts/validate_data.py) (82 righe)
- **Responsabilità:** esegue l'audit completo di integrità e anti-leakage sui 4 CSV in `data/` (invocabile con `make validate`).
- **Flusso interno (`main()`, righe `11–82`):**
  1. Controlla esistenza di `data/*.csv` (righe `12–17`).
  2. Chiama `load_all_datasets(Path("data"))` (riga `19`).
  3. Esegue `validate_dataframe_integrity` con i conteggi attesi esatti: `900` righe per i sintetici (225 × 4), `252` per i reali interni (63 timepoint × 4), `48` per reali esterni e ground truth (12 × 4).
  4. Verifica l'allineamento 100% di `patient_id` e `sequence` tra `real_without_labels.csv` e `real_without_labels_ground_truth.csv` (12 pazienti unici, righe `36–48`).
  5. Conta i pazienti reali unici interni (`50` su `63` timepoint, righe `51–55`).
  6. Estrae tutti i genitori `(host, donor)` dai `225` sintetici con `get_synthetic_parents`, verifica che `parent_dependencies - real_patient_ids` sia vuoto (nessun genitore proviene dalla coorte esterna!).

### File: [`scripts/run_nested_cv.py`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/scripts/run_nested_cv.py) (197 righe)
- **Responsabilità:** entry point CLI principale per lanciare la Nested CV su soli dati reali.
- **Dettagli tecnici critici:**
  - Righe `10–13`: aggiunge `REPO_ROOT` a `sys.path` se assente, così funziona anche lanciando `python scripts/run_nested_cv.py` direttamente.
  - `_parse_args()` (righe `16–75`): espone `--config`, `--data-dir`, `--real-filename`, `--output-dir`, `--cpu-only`, `--deterministic-ops`, `--keras-verbose`, `--no-plots`, `--skip-data-validation`.
  - **Ordine di inizializzazione TensorFlow (righe `137–150`):** `if args.cpu_only: os.environ["CUDA_VISIBLE_DEVICES"] = "-1"` e `TF_CPP_MIN_LOG_LEVEL` vengono impostati **prima** di `import tensorflow as tf` (altrimenti TF ignorerebbe `CUDA_VISIBLE_DEVICES`!); subito dopo `import tensorflow as tf`, se `--deterministic-ops` è attivo chiama `tf.config.experimental.enable_op_determinism()`.
  - **Importazioni post-TF (righe `152–157`):** importa `nested_cv` e `ConfigLoader` *dopo* aver configurato TF, poi esegue:
    `ConfigLoader(args.config).get_config()` → `load_real_internal_dataset(...)` → `run_nested_cv(...)` → `save_nested_cv_artifacts(...)` → opzionale `generate_nested_cv_figures(...)` → `_print_summary(result)`.
  - `_print_summary(result)` (righe `78–130`): stampa tabella comparativa `Fold Mean (95% t-CI)` vs `Pooled OOF (95% Boot CI)` per `roc_auc`, `f1`, `accuracy`, matrice di confusione OOF, diagnostica di coerenza clinica e configurazione canonica M6 congelata.

---

## 3. Infrastruttura Kaggle e Notebook EDA (`kaggle_job/`, `notebooks/`)

### File: [`kaggle_job/kaggle_runner.py`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/kaggle_job/kaggle_runner.py) (59 righe) e [`kaggle_job/kernel-metadata.json`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/kaggle_job/kernel-metadata.json) (17 righe)
- **Responsabilità:** adattatore per eseguire `scripts/run_nested_cv.py` su Kaggle in modalità completamente offline (`"enable_internet": "false"`, `"enable_gpu": "false"`), montando i due dataset privati `matteotocci/impainting-csv` (CSV) e `matteotocci/pcnsl-code` (codice).
- **Funzionamento:**
  - `_resolve_dataset_root` (righe `9–19`) e `_find_parent_of` (righe `22–26`) gestiscono la variazione dei path di montaggio di Kaggle (`/kaggle/input/<slug>` vs `/kaggle/input/datasets/<owner>/<slug>` e sottocartelle).
  - Prepara `env` con `"PYTHONHASHSEED": "42"` (impostato *prima* di avviare Python, aggirando così il limite di runtime su `PYTHONHASHSEED`!) e `"PYTHONPATH": str(CODE_DIR)`.
  - Lancia via `subprocess.run(..., check=True)` `scripts/run_nested_cv.py` con `--cpu-only` e `--deterministic-ops` scrivendo in `/kaggle/working/results/nested_cv_real_only`.
- **Verifica sugli artefatti salvati in `results/kaggle_nested_cv/`:** l'esecuzione reale su Kaggle è documentata nei file di output salvati nel repo ([`canonical_m6_config.yaml`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/results/kaggle_nested_cv/results/nested_cv_real_only/tables/canonical_m6_config.yaml) e [`summary_report.json`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/results/kaggle_nested_cv/results/nested_cv_real_only/tables/summary_report.json)): la CV interna ha selezionato il candidato `c005_mean` (`aggregation: mean`, `hidden_units: [32]`, `dropout: 0.5`, `l2: 0.01`, `reference_real_only_median_epoch: 3`), ottenendo in OOF reale puro `OS_1y` ROC-AUC `0.492` (`95% CI [0.328, 0.665]`) e `PFS_1y` ROC-AUC `0.437`.

### File: [`notebooks/data_validation/01_data_validation_and_eda.ipynb`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/notebooks/data_validation/01_data_validation_and_eda.ipynb) e [`kernel-metadata.json`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/notebooks/data_validation/kernel-metadata.json)
- **Responsabilità:** notebook EDA composto da 2 celle di codice eseguite su Kaggle (`enable_internet: true`, dataset `matteotocci/impainting-csv`):
  - **Cella 0:** rileva `ON_KAGGLE = Path("/kaggle").exists()`; su Kaggle clona via `git clone` il repository in `/tmp/repo` (così il codice clonato non finisce in `/kaggle/working`!), localizza `synthetic_with_labels.csv` e imposta `os.chdir("/kaggle/working")`. In locale imposta i path relativi.
  - **Cella 1:** carica tutti i 4 CSV con `load_all_datasets`, stampa la tabella di contingenza 2×2 `(OS_1y, PFS_1y)` sui 50 pazienti unici, verifica che la deviazione standard minima tra le 768 feature sia `> 0`, e chiama in sequenza `plot_target_distribution`, `plot_cosine_similarity_and_dominance` e `plot_latent_space_projections` (da `src/visualization/plots.py`).

---

## 4. Documentazione (`README.md`, `guida_kaggle_cli.md`, `report.md`)

- [`README.md`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/README.md): descrive contesto clinico PCNSL, target `OS_1y`/`PFS_1y`, composizione dei 4 CSV, difese anti-leakage (longitudinale + genealogia A/B), output di `make validate` e sintesi dei risultati EDA. *(Nota: la sezione `5. Repository Structure` contiene ancora `*TODO*`.)*
- [`guida_kaggle_cli.md`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/guida_kaggle_cli.md): guida operativa dettagliata alla Kaggle CLI (autenticazione, dataset con sottocartelle per codice offline vs `git clone` online, gestione errori).
- [`results/data_validation/report.md`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/results/data_validation/report.md): commento interpretativo in italiano alle 3 figure EDA (`Fig1`..`Fig3`).

---

## 5. Architettura di Testing (`tests/`)

La suite conta **5 file** (`1.621` righe totali) eseguiti tramite `pytest` (con `pythonpath = ["."]` in `pyproject.toml`). I test fungono da **documentazione eseguibile** delle invarianti metodologiche critiche.

### Test 1: [`tests/test_config_and_inner_splits.py`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/tests/test_config_and_inner_splits.py) (393 righe)
- **Cosa verifica:**
  - Retrocompatibilità di `config_preprocessing.yaml` e caricamento completo di `experiment_config.yaml`.
  - Rifiuto di valori invalidi (`decision_threshold=1.0`, `inner_n_splits=1`, `per_sequence` in tuning, target sconosciuto, `pr_auc` nei tie-breaker, `model` non dizionario).
  - Isolamento dei 4 fold interni per tutti i 5 fold esterni: disgiunzione tra `inner_train`, `inner_val` e `outer_val`; copertura completa di `outer_train`; raggruppamento intatto dei timepoint longitudinali; determinismo tra chiamate ripetute.
  - Gestione dello strato raro `(OS=1, PFS=0)` per `n_rare in [0, 1, 2]` (verifica emissione warning in `caplog` e mantenimento `used_stratified_split=True`).
  - Fallback a `KFold` quando `StratifiedKFold.split` fallisce (simulato tramite `monkeypatch.setattr`).
  - Isolamento totale di `PerSequenceStandardScaler` nei fold interni (alterare con `*500 + 9999` le feature di `inner_val` o `outer_val` non cambia media/std/maschera dello scaler fittato su `inner_train`) e verifica numerica esatta che lo Z-score per sequenza preceda `mean` e `concat`.
- **Fixture/Helper:** `_make_toy_real_df` (genera coorte toy con 13 pazienti longitudinali e offset diversi per sequenza) e `tmp_path`/`caplog`/`monkeypatch` di `pytest`.

### Test 2: [`tests/test_preprocessing.py`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/tests/test_preprocessing.py) (506 righe)
- **Cosa verifica:**
  - `ConfigLoader` su `config_preprocessing.yaml` e rifiuto di rapporti duplicati, `epsilon=0.0`, sezioni mancanti.
  - `generate_patient_folds`: 5 fold da 40/10 pazienti, zero sovrapposizioni, raggruppamento timepoint, determinismo, errore su quote frazionarie (`3-fold` con ratio `0.5`), errore se sintetici eleggibili insufficienti.
  - Prevenzione leakage sui genitori `Host A` e `Donor B` e proprietà di **annidamento** delle quote sintetiche (`S(0.25) ⊂ S(0.5) ⊂ S(1.0) ⊂ S(2.0)`).
  - Strato raro e rifiuto di coppie `(0, 1)` clinicamente invalide.
  - `aggregate_sequences`: forme e dtype `float32` per `mean`, `concat`, `per_sequence`, rispetto di un ordine sequenze personalizzato (`["Flair", "T2", "T1gd", "T1"]`), errori su sequenze mancanti o duplicate.
  - `PerSequenceStandardScaler`: effetto di `epsilon` su feature a bassa varianza, mapping sicuro a `0.0` per feature costanti, immutabilità dei parametri fittati durante `transform` su dati perturbati, rifiuto sequenze sconosciute.

### Test 3: [`tests/test_model.py`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/tests/test_model.py) (140 righe)
- **Cosa verifica:**
  - Uscita dict `{"OS_1y", "PFS_1y"}` con shape `(N, 1)` e probabilità in `(0, 1)`.
  - Conteggio esatto dei parametri (`51_362` per `(768,) -> [64, 32] -> 2 teste`; `2 * 769 = 1538` per `hidden_units=[]`, ovvero `linear_baseline`).
  - Determinismo dei pesi iniziali a parità di seed; non mutazione di `config` quando si passa `overrides`.
  - 10 casi parametrizzati di parametri invalidi, shape 2D non piatta `(4, 768)` rifiutata, `check_input_compatibility` (inclusi `NaN` e dimensione sbagliata), `check_target_compatibility`, e 2 epoche di `model.fit` con loss finita.

### Test 4: [`tests/test_trainer.py`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/tests/test_trainer.py) (182 righe)
- **Cosa verifica:**
  - `train_with_early_stopping`: `best_epoch` corrisponde a `argmin(val_loss) + 1`; sia con arresto anticipato (`patience=3`) sia a `max_epochs` (`patience=100`), la loss valutata sul modello restituito coincide con `min(val_loss)` (prova del ripristino pesi migliori).
  - Determinismo completo della `history` con stesso `seed`.
  - `train_fixed_epochs`: esegue esattamente `n_epochs=7` senza `val_loss` e rifiuta `n_epochs=0`.
  - `_check_untrained`: un modello già addestrato (anche per 1 epoca) viene rifiutato con `"already been trained"`.
  - Rifiuto dati/target errati, 6 parametri invalidi di `training`, e test di `median_best_epoch` (incluso arrotondamento `[10, 11] -> 11`).

### Test 5: [`tests/test_evaluation.py`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/tests/test_evaluation.py) (400 righe)
- **Cosa verifica:**
  - **Ispezione AST + sottoprocesso pulito** su `src/utils/reproducibility.py`: dimostra che né `tensorflow` né `keras` compaiono nell'AST né in `sys.modules` dopo `set_global_seed`.
  - `aggregate_predictions_to_patient_level`: ordinamento deterministico, media delle probabilità multi-timepoint, rifiuto etichette discordanti, timepoint duplicati, `base_patient_id` incoerenti.
  - `compute_binary_metrics`: valori esatti di confusion matrix, accuracy, F1, ROC-AUC, e gestione `NaN` su batch mono-classe.
  - `summarize_fold_metrics`: esclusione corretta dei fold `NaN`.
  - `check_clinical_consistency` e `apply_exploratory_consistency_correction` (verifica non-mutazione e azzeramento violazioni post-correzione).
  - `compute_student_t_ci` (confrontato con formula esatta `scipy.stats.t.ppf`) e `compute_patient_bootstrap_ci` (verifica esatta conteggi di classe `(4, 6)` su tutti i 301 richiami in modalità stratificata, conteggio `n_invalid` in modalità non stratificata e caso all-NaN, rifiuto probabilità fuori `[0, 1]`).

### Copertura complessiva e gap individuati
- **Livello unitario e integrazione parziale:** molto solido su `config.py`, `splitter.py` (outer + inner), `scaler.py`, `aggregator.py` (`mean`/`concat`/`per_sequence`), `model.py`, `trainer.py`, `metrics.py`, `bootstrap_ci.py` e `reproducibility.py`.
- **Componenti privi di copertura di test automatizzati (`0` test):**
  1. [`src/training/nested_cv.py`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/src/training/nested_cv.py) (`build_candidate_grid`, `predict_probabilities`, `run_nested_cv`, `save_nested_cv_artifacts`, e la coerenza tra `_make_fast_metric_fn` e `compute_binary_metrics`!).
  2. [`src/evaluation/plotting.py`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/src/evaluation/plotting.py) e [`src/visualization/plots.py`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/src/visualization/plots.py).
  3. [`scripts/run_nested_cv.py`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/scripts/run_nested_cv.py) e [`scripts/validate_data.py`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/scripts/validate_data.py) (nessun test end-to-end CLI).
  4. Funzionalità predisposte per la Fase 1/synthetics: `load_synthetic_unlabeled_dataset` (`loader.py`), `get_synthetic_ids_within_train_patients` con `df_synth` in `generate_inner_patient_splits` (`splitter.py`), e `strategy="tokens"` (`aggregator.py`).

---

# Parte 7: Sintesi Architetturale, Tracce End-to-End, Strutture Dati, Dipendenze, Criticità e Guida allo Studio

Con questa settima e ultima parte completiamo l'analisi collegando tutti i moduli studiati in una visione d'insieme operativa.

---

## 1. Architettura complessiva e relazioni tra componenti

### Diagramma architetturale ad alto livello

```mermaid
flowchart TB
    subgraph Entry["Entry Point ed Esecuzione"]
        KAG["kaggle_job/kaggle_runner.py"]
        CLI["scripts/run_nested_cv.py"]
        VAL["scripts/validate_data.py"]
        NB["notebooks/.../01_data_validation_and_eda.ipynb"]
    end

    subgraph ConfigRepro["Configurazione e Riproducibilità"]
        YAML["configs/experiment_config.yaml"]
        CFG["src/utils/config.py (ConfigLoader)"]
        REP["src/utils/reproducibility.py"]
    end

    subgraph CorePipeline["Core Pipeline ML (src/)"]
        LOAD["src/data/loader.py"]
        SPLIT["src/data/splitter.py"]
        SCAL["src/preprocessing/scaler.py"]
        AGG["src/preprocessing/aggregator.py"]
        MOD["src/models/model.py"]
        TR["src/training/trainer.py"]
        NCV["src/training/nested_cv.py"]
    end

    subgraph EvalVis["Valutazione e Grafici"]
        MET["src/evaluation/metrics.py"]
        BOOT["src/evaluation/bootstrap_ci.py"]
        PLOTE["src/evaluation/plotting.py"]
        VIS["src/visualization/plots.py"]
    end

    subgraph Artifacts["Output su Disco (results/)"]
        OUT_T["tables/ (CSV, JSON, canonical_m6_config.yaml)"]
        OUT_F["figures/ (PNG / JPEG)"]
    end

    KAG -->|subprocess| CLI
    YAML --> CFG
    CFG --> CLI
    CLI --> NCV
    CLI --> PLOTE
    VAL --> LOAD
    NB --> LOAD
    NB --> VIS

    NCV --> LOAD
    NCV --> SPLIT
    NCV --> SCAL
    NCV --> AGG
    NCV --> MOD
    NCV --> TR
    NCV --> MET
    NCV --> BOOT
    NCV --> REP

    SPLIT --> LOAD
    AGG --> LOAD
    TR --> MOD
    MET --> LOAD
    MET --> BOOT
    BOOT --> REP
    VIS --> LOAD
    PLOTE --> MET

    NCV -->|save_nested_cv_artifacts| OUT_T
    PLOTE -->|generate_nested_cv_figures| OUT_F
    VIS -->|_save_figure| OUT_F
```

### Meccanismi di comunicazione e ciclo di vita

- **Comunicazione intra-processo sincrona e funzionale:** tutti i moduli in `src/` comunicano tramite chiamate di funzione sincrone passando oggetti immutabili (`SimpleNamespace`, `@dataclass(frozen=True)`) e array NumPy/DataFrame Pandas. Non esistono code asincrone, thread worker, database o stato globale mutabile applicativo (ad eccezione dello stato RNG di NumPy/Python/TensorFlow e della cache locale `inner_data_cache` dentro `run_nested_cv`).
- **Comunicazione inter-processo:** presente solo in [`kaggle_job/kaggle_runner.py`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/kaggle_job/kaggle_runner.py#L40-L59), che avvia [`scripts/run_nested_cv.py`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/scripts/run_nested_cv.py) tramite `subprocess.run` per poter iniettare `PYTHONHASHSEED=42` *prima* della creazione dell'interprete Python che esegue l'esperimento.
- **Ciclo di vita dell'applicazione (Nested CV):**
  1. *Bootstrap ambientale:* impostazione `CUDA_VISIBLE_DEVICES="-1"`, logging, import di TensorFlow ed eventuale `enable_op_determinism()`.
  2. *Inizializzazione configurazione e dati:* validazione YAML (`ConfigLoader`) + caricamento e controllo integrità CSV (`load_real_internal_dataset`).
  3. *Pianificazione split e griglia:* costruzione deterministica di `CandidateSpec` e `FoldSplit`.
  4. *Esecuzione ciclica isolata:* per ogni fold esterno → split interni → precalcolo scaling/aggregazione → `clear_session()` + `build_model` + `train_with_early_stopping` (320 volte) → selezione candidato + refit su train esterno con `train_fixed_epochs` (5 volte) → valutazione OOF.
  5. *Post-elaborazione statistica ed export:* pooling OOF, Student-t CI, bootstrap stratificato (2.000 ricampionamenti × 3 metriche × 2 target), check coerenza clinica, congelamento canonico M6 sui 20 fold interni, salvataggio 8 file in `tables/` e 3 PNG in `figures/`.

---

## 2. Tracce di esecuzione End-to-End

### Traccia A: Esecuzione completa della Nested CV (`run_nested_cv.py`)

```mermaid
sequenceDiagram
    participant U as Utente / kaggle_runner.py
    participant CLI as scripts/run_nested_cv.py
    participant CFG as ConfigLoader
    participant NCV as nested_cv.py
    participant SPL as splitter.py
    participant PRE as scaler.py + aggregator.py
    participant MOD as model.py + trainer.py
    participant EV as metrics.py + bootstrap_ci.py
    participant PLT as plotting.py

    U->>CLI: Lancia CLI (--config, --data-dir, --cpu-only)
    CLI->>CLI: Imposta CUDA_VISIBLE_DEVICES="-1", importa TF
    CLI->>CFG: ConfigLoader(args.config).get_config()
    CFG-->>CLI: SimpleNamespace validato
    CLI->>NCV: load_real_internal_dataset(data_dir)
    NCV-->>CLI: df_real (252 righe, 0 ID sintetici)
    CLI->>NCV: run_nested_cv(df_real, config)
    NCV->>NCV: build_candidate_grid(config) -> 16 CandidateSpec
    NCV->>SPL: generate_patient_folds(df_real, config, df_synth=None)
    SPL-->>NCV: 5 FoldSplit (40 train / 10 val pazienti unici)

    loop Per ogni outer_fold (0..4)
        NCV->>SPL: generate_inner_patient_splits(df_outer_train)
        SPL-->>NCV: 4 InnerFoldSplit (30 train / 10 val)
        NCV->>PRE: _scale_and_aggregate_pair per strategia (mean, concat)
        PRE-->>NCV: inner_data_cache[(strategy, inner_idx)]
        loop Per ogni candidato (16) x inner_fold (4)
            NCV->>MOD: clear_session + build_model + train_with_early_stopping
            MOD-->>NCV: TrainingResult (best_epoch, model)
            NCV->>EV: predict_probabilities + aggregate_predictions_to_patient_level + compute_binary_metrics
        end
        NCV->>NCV: Sceglie best_inner via _rank_key_for_metrics
        NCV->>PRE: _scale_and_aggregate_pair(df_outer_train, df_outer_val)
        NCV->>MOD: clear_session + build_model + train_fixed_epochs(median_best_epoch)
        NCV->>EV: Predizione e aggregazione OOF sui 10 pazienti esterni
    end

    NCV->>EV: summarize_fold_metrics (t-CI) + compute_patient_bootstrap_ci (2000x)
    NCV->>EV: check_clinical_consistency(OS_1y, PFS_1y)
    NCV->>NCV: Selezione canonica M6 sui 20 fold interni
    NCV-->>CLI: NestedCVResult
    CLI->>NCV: save_nested_cv_artifacts -> 8 file in tables/
    CLI->>PLT: generate_nested_cv_figures -> 3 PNG in figures/
```

### Traccia B: Validazione dati e controllo leakage (`make validate`)
1. L'utente esegue `make validate` in [`Makefile`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/Makefile#L11-L12).
2. [`scripts/validate_data.py`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/scripts/validate_data.py#L19) chiama `load_all_datasets(Path("data"))` in [`src/data/loader.py`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/src/data/loader.py#L122).
3. Esegue 4 chiamate a `validate_dataframe_integrity(...)` verificando `900`, `252`, `48`, `48` righe, presenza delle 4 sequenze, 768 embedding privi di `NaN`, assenza di `(PFS=1, OS=0)` e coerenza intra-timepoint.
4. Verifica l'allineamento 100% tra `real_without_labels.csv` e `real_without_labels_ground_truth.csv` (12 pazienti esterni).
5. Estrae i genitori `(host, donor)` da tutti i 225 ID sintetici tramite `get_synthetic_parents` e verifica che `parent_dependencies - real_patient_ids` sia vuoto (`47` genitori interni, `0` esterni).

### Traccia C: Pipeline EDA su notebook (`01_data_validation_and_eda.ipynb`)
Cella 0 individua ambiente Kaggle/locale e imposta `data_dir` → Cella 1 chiama `load_all_datasets(data_dir)` → stampa tabella contingenza 2×2 e varianza minima → chiama `plot_target_distribution`, `plot_cosine_similarity_and_dominance` e `plot_latent_space_projections` in [`src/visualization/plots.py`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/src/visualization/plots.py), salvando 3 file JPEG a 300 DPI.

---

## 3. Strutture dati, trasformazioni e gestione dello stato

### Evoluzione del dato dall'input grezzo all'output finale

1. **CSV su disco (`real_with_labels.csv`):** DataFrame `(252, 772)` — colonne `patient_id` (es. `PCNSL041_baseline`), `sequence` (`T1`/`T1gd`/`T2`/`Flair`), `OS_1y`, `PFS_1y`, `f0`..`f767`. Un paziente con 2 scansioni occupa 8 righe.
2. **Sottoinsiemi per fold (`FoldSplit` / `InnerFoldSplit`):** i pazienti vengono raggruppati per `base_patient_id` (`extract_real_patient_id`) e mappati a `0, 1, 2` da `build_clinical_strata`. Gli split contengono solo tuple immutabili di ID (`train_real_patient_ids`, `train_real_timepoint_ids`, ecc.).
3. **Standardizzazione (`PerSequenceStandardScaler`):** `fit()` calcola 4 oggetti `_SequenceStats` (`mean`, `scale`, `zero_variance_mask`) esclusivamente sulle righe del training fold. `transform()` crea una **copia** del DataFrame e sostituisce le colonne `f0..f767` con valori `float32` centrati e scalati per sequenza.
4. **Aggregazione (`AggregatedDataset`, `@dataclass(frozen=True)`):** `aggregate_sequences()` comprime le 4 righe di ogni timepoint in:
   - `(N_tp, 768)` `float32` per `mean` (es. `(50, 768)` su 40 pazienti esterni);
   - `(N_tp, 3072)` `float32` per `concat`;
   - `(N_tp, 4, 768)` `float32` per `tokens` (predisposto per `autoencoder.py`);
   - `(4*N_tp, 768)` `float32` per `per_sequence`.
5. **Input/Output Keras (`trainer.py`, `model.py`):** `_prepare()` valida e rimodella le etichette in `{target: ndarray(N_tp, 1) float32}`. `model.predict()` restituisce probabilità `(N_tp, 1)`, normalizzate da `predict_probabilities()` in `{target: ndarray(N_tp,) float64}` in `[0.0, 1.0]`.
6. **Aggregazione valutativa (`PatientPredictions`, `@dataclass(frozen=True)`):** `aggregate_predictions_to_patient_level()` riduce i timepoint multipli di uno stesso paziente reale calcolando la media aritmetica delle probabilità, passando da `N_tp` righe a esattamente `N_pazienti_unici` voci (`10` per outer fold, `50` in OOF totale), ordinate alfabeticamente per `base_patient_id`.
7. **Sommari statistici (`ConfidenceInterval`, `ClinicalConsistencyReport`, `NestedCVResult`):** strutture immutabili (o contenitori finali) poi serializzate in CSV, JSON e YAML da `save_nested_cv_artifacts()`.

### Gestione dello stato e prevenzione mutazioni
- `ConfigLoader` produce un `SimpleNamespace`, ma ogni modifica temporanea (es. cambio strategia per la cache in `nested_cv.py` o `overrides` in `model.py`) usa `copy.deepcopy` o dizionari nuovi: `config` originale non viene mai alterato.
- `PerSequenceStandardScaler.transform` e `apply_exploratory_consistency_correction` allocano sempre copie (`df.copy()`, `copy=True`), lasciando inalterati i dati originali.
- `keras.backend.clear_session()` viene invocato prima di ogni creazione di modello in `nested_cv.py` per evitare che layer/stato residui di grafi precedenti restino in memoria.

---

## 4. Dipendenze esterne e tecnologie

| Dipendenza | Ruolo architetturale | File che la usano | Impatto se rimossa |
| :--- | :--- | :--- | :--- |
| **TensorFlow / Keras** (`tensorflow>=2.22.0rc1`, `keras>=3.15.1`) | Costruzione MLP multi-output, ottimizzatori Adam/RMSprop, regolarizzazione L2, EarlyStopping, inferenza | `model.py`, `trainer.py`, `nested_cv.py`, `run_nested_cv.py` | Pipeline di training e modelli non funzionante (cuore DL) |
| **NumPy** (`>=2.5.5`) | Vettorizzazione numerica (`float32`/`float64`), scaling, `Generator` PCG64, percentili bootstrap, masking | Quasi tutti i moduli `src/` e `tests/` | Impossibile eseguire calcoli numerici |
| **Pandas** (`>=3.1.1`) | Lettura/scrittura CSV, `groupby` su `patient_id`/`sequence`, manipolazione tabellare | `loader.py`, `splitter.py`, `scaler.py`, `aggregator.py`, `nested_cv.py`, `plots.py`, `scripts/*` | Impossibile caricare/manipolare i dataset |
| **Scikit-learn** (`>=1.9.1`) | `StratifiedKFold`, `KFold`, `roc_auc_score`, `roc_curve`; in EDA anche `StandardScaler`, `PCA`, `cosine_similarity`, `TSNE` | `splitter.py`, `metrics.py`, `nested_cv.py`, `plotting.py`, `plots.py` | Perso splitting stratificato, AUC e proiezioni EDA |
| **SciPy** (`>=1.18.1`) | Quantili distribuzione t di Student (`scipy.stats.t.ppf`) | `bootstrap_ci.py`, `test_evaluation.py` | Impossibile calcolare `compute_student_t_ci` |
| **Matplotlib / Seaborn** | Rendering grafici PNG headless (`Agg`) e figure EDA 300 DPI | `plotting.py`, `plots.py`, `01_data_validation_and_eda.ipynb` | Nessuna generazione di figure (il training core funzionerebbe con `--no-plots`) |
| **PyYAML (`yaml`)** | Parsing sicuro configurazioni YAML e export `canonical_m6_config.yaml` | `config.py`, `nested_cv.py`, `test_config_and_inner_splits.py` | **Critico:** impossibile caricare/salvare configurazioni |
| **UMAP (`umap-learn`)** *(opzionale)* | Riduzione dimensionale non lineare in EDA; gestito con `try/except ImportError` → fallback `TSNE` | `plots.py` | Il codice funziona comunque ripiegando automaticamente su t-SNE |
| **Dev toolchain** (`uv`, `ruff`, `ty`, `pytest`, `jupyter`) | Ambiente deterministico, linting, type checking statico, test suite, notebook | `Makefile`, `pyproject.toml`, `tests/` | Solo sviluppo/CI; non necessaria a runtime in produzione |

---

## 5. Punti di forza, criticità e debito tecnico

### Punti di forza architetturali
1. **Difesa stratificata contro il data leakage:** raggruppamento obbligatorio per paziente reale, controllo `_check_untrained` su `optimizer.iterations`, filtro genealogico `Host A` / `Donor B` (con inclusione stretta nei fold interni), scaler fittato solo su `df_train`, congelamento canonico M6 calcolato solo sui 20 fold interni senza toccare i fold esterni.
2. **Riproducibilità curata nei minimi dettagli:** ordinamento canonico di pazienti/colonne/chiavi griglia prima di ogni step casuale, seed isolati per bootstrap (`create_rng`), separazione di `reproducibility.py` da TensorFlow verificata via AST in test automatico.
3. **Onestà statistica e diagnostica:** uso di `NaN` espliciti al posto di fallback ingannevoli, CI sia Student-t che bootstrap stratificato, note metodologiche incorporate in `summary_report.json` sulla calibrazione OOF e sui limiti descrittivi del t-test su CV.

### Criticità e debito tecnico riscontrati nel codice

1. **Gap di copertura test su `src/training/nested_cv.py` (1.162 righe) e sui moduli di plotting/script:**
   - *Evidenza:* la ricerca in `tests/` conferma che `run_nested_cv`, `build_candidate_grid`, `predict_probabilities`, `save_nested_cv_artifacts`, `generate_nested_cv_figures`, `plots.py` e gli script CLI non hanno test automatizzati. Inoltre non esiste un test automatico che verifichi l'equivalenza numerica tra `_make_fast_metric_fn` (`nested_cv.py`) e `compute_binary_metrics` (`metrics.py`).
   - *Conseguenza:* una modifica futura a `nested_cv.py` o ai formati CSV/JSON esportati non verrebbe intercettata da `make check`.

2. **Dipendenza implicita `PyYAML` non dichiarata in [`pyproject.toml`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/pyproject.toml#L10-L19):**
   - *Evidenza:* `import yaml` è usato in `src/utils/config.py`, `src/training/nested_cv.py` e `tests/test_config_and_inner_splits.py`, ma `pyyaml` non compare in `dependencies` di `pyproject.toml` (è presente solo transitivamente nell'ambiente tramite altre librerie).
   - *Conseguenza:* se un'altra libreria rimuovesse la dipendenza transitiva da `pyyaml`, un'installazione pulita fallirebbe con `ModuleNotFoundError`.

3. **Architettura pianificata ma incompleta (`autoencoder.py` e integrazione sintetici):**
   - *Evidenza:* [`src/models/autoencoder.py`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/src/models/autoencoder.py) contiene solo la specifica testuale, e `run_nested_cv` in `nested_cv.py` impone `df_synth=None` bloccando i sintetici.
   - *Conseguenza:* il codice di supporto già scritto (`load_synthetic_unlabeled_dataset`, `strategy="tokens"`, `get_synthetic_ids_within_train_patients`) è al momento *dead/dormant code* privo di test.

4. **Uso di `assert` per controlli di integrità e invarianti runtime:**
   - *Evidenza:* `validate_dataframe_integrity` in [`src/data/loader.py`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/src/data/loader.py#L45-L78) e i controlli di disgiunzione in [`src/training/nested_cv.py`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/src/training/nested_cv.py#L594-L622) usano `assert`.
   - *Conseguenza:* eseguendo Python con `-O`, questi controlli vengono silenziosamente rimossi (a differenza di `if ...: raise ValueError(...)`).

5. **Duplicazioni di logica e piccoli accoppiamenti rigidi:**
   - L'ordinamento numerico delle colonne `f0..f767` è duplicato tra `PerSequenceStandardScaler._resolve_feature_cols` e `aggregator._get_feature_columns`, mentre `plots._get_feature_cols` non lo applica.
   - `plots.py` esegue `sns.set_theme(...)` a livello di import (effetto collaterale globale) e fissa `FIGURES_DIR = Path("results/figures")`.
   - `plotting.py` assume che `roc_auc` sia sempre presente nei dizionari della selezione M6 (`r[f"{target}_roc_auc"]`), accoppiandosi alla specifica scelta di `SCALAR_METRIC_NAMES`.
   - `extract_real_patient_id` (`full_id.split("_")[0]`) e `get_synthetic_parents` (`parts[0][1:]`) si affidano alla convenzione rigida di nomi privi di underscore extra e con prefisso di 1 carattere (`A`/`B`).
   - Residui di sviluppo minori: sezione 5 del `README.md` marcata `*TODO*`, commento `# TODO` obsoleto in `metrics.py:296`, e package segnaposto `src/progettodl/__init__.py` inutilizzato.

*(Nota: in base alle istruzioni ricevute, segnaliamo queste osservazioni esclusivamente a livello diagnostico senza modificare alcun file.)*

---

## 6. Guida allo studio e Glossario tecnico

### Percorso consigliato per padroneggiare il progetto

1. **Parti dal contesto e dai dati:** leggi [`README.md`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/README.md) e [`results/data_validation/report.md`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/results/data_validation/report.md), poi esegui/leggi [`scripts/validate_data.py`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/scripts/validate_data.py) e [`src/data/loader.py`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/src/data/loader.py).
2. **Comprendi configurazione e difesa dal leakage:** studia [`configs/experiment_config.yaml`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/configs/experiment_config.yaml), [`src/utils/config.py`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/src/utils/config.py) e [`src/data/splitter.py`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/src/data/splitter.py).
3. **Segui il dato dentro preprocessing e rete neurale:** studia [`src/preprocessing/scaler.py`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/src/preprocessing/scaler.py), [`src/preprocessing/aggregator.py`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/src/preprocessing/aggregator.py), [`src/models/model.py`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/src/models/model.py) e [`src/training/trainer.py`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/src/training/trainer.py).
4. **Esplora l'orchestratore e la valutazione:** leggi [`src/evaluation/metrics.py`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/src/evaluation/metrics.py) e [`src/evaluation/bootstrap_ci.py`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/src/evaluation/bootstrap_ci.py), poi ricostruisci passo passo `run_nested_cv()` in [`src/training/nested_cv.py`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/src/training/nested_cv.py) e l'entry point [`scripts/run_nested_cv.py`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/scripts/run_nested_cv.py).
5. **Usa i test come laboratorio:** leggi [`tests/test_config_and_inner_splits.py`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/tests/test_config_and_inner_splits.py) e [`tests/test_evaluation.py`](file:///Users/matteotocci/Desktop/Università/Magistrale/1°anno/DeepLearning/Progetto/ProgettoDL/tests/test_evaluation.py) per vedere esattamente cosa il progetto garantisce e come vengono costruiti i dataset *toy*.

**Flussi che dovresti saper tracciare autonomamente prima di estendere il codice:**
- Come si propaga un nuovo iperparametro aggiunto in `experiment_config.yaml` (`search_space` → `ConfigLoader` → `build_candidate_grid` → `get_model_params` → `build_model` → `canonical_m6_config.yaml`).
- Perché un paziente con 2 scansioni longitudinali contribuisce con 2 righe allo scaling/training ma con 1 sola voce al calcolo di AUC, F1, Accuracy e Bootstrap.
- Cosa servirebbe estendere in `nested_cv.py` (oltre a completare `autoencoder.py`) per introdurre l'augmentation con i pazienti sintetici senza rompere l'isolamento anti-leakage già predisposto in `splitter.py`.

---

### Glossario tecnico essenziale

- **PCNSL (*Primary Central Nervous System Lymphoma*):** linfoma cerebrale raro su cui si basa la coorte clinica del progetto.
- **OS_1y / PFS_1y:** esiti binari a 365 giorni: *Overall Survival* (sopravvivenza) e *Progression-Free Survival* (sopravvivenza senza progressione). Clinicamente `PFS_1y = 1` implica `OS_1y = 1`.
- **BrainIAC:** modello *foundation* ViT-B/16 pre-addestrato su risonanze cerebrali usato offline per estrarre vettori di feature a `768` dimensioni per sequenza MRI (`T1`, `T1gd`, `T2`, `Flair`).
- **Timepoint (`baseline`, `pre-bx`) vs Paziente base (`base_patient_id`):** uno stesso paziente reale può avere 1 o 2 esami in momenti diversi; lo split CV avviene sempre a livello di paziente base per evitare *intra-patient leakage*.
- **Host A / Donor B (Genealogia Sintetica `A...__B...`):** i pazienti sintetici Med-DDPM nascono inserendo il tumore di Donor B nel parenchima sano di Host A. Nessuno dei due genitori può comparire in validazione quando il sintetico è in training.
- **Z-score per sequenza:** standardizzazione `(x - mean) / std` calcolata indipendentemente per `T1`, `T1gd`, `T2`, `Flair` usando **solo** le statistiche del training fold, per rimuovere la collinearità anatomica comune (~0.98) senza data leakage.
- **Nested Cross-Validation (5 outer × 4 inner):** doppio ciclo di validazione incrociata che isola la scelta degli iperparametri e dell'epoca di arresto (ciclo interno) dalla stima imparziale delle prestazioni (ciclo esterno).
- **OOF (*Out-Of-Fold*):** predizioni raccolte sui pazienti dei rispettivi fold di validazione esterna quando non sono stati usati per addestrare quel modello (1 predizione pulita per ciascuno dei 50 pazienti unici).
- **Refit esterno (`median_best_epoch`):** riaddestramento del modello vincitore sull'intero training fold esterno (40 pazienti, senza validation set) per un numero di epoche fissato pari alla mediana delle migliori epoche dei 4 fold interni.
- **Configurazione canonica M6:** la configurazione iperparametrica congelata scegliendo il miglior candidato mediato su tutti i $5 \times 4 = 20$ fold interni (senza usare i punteggi esterni).
- **Bootstrap stratificato sui pazienti:** ricampionamento con reinserimento a livello di paziente unico mantenendo fisso il rapporto positivi/negativi per stimare intervalli di confidenza al 95% su campioni piccoli.

---
