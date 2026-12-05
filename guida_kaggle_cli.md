# Guida pratica alla CLI di Kaggle

Guida passo passo per usare Kaggle da terminale: installazione, gestione dei dataset (anche con sottocartelle di codice), esecuzione di notebook o script Python (online e offline) e risoluzione dei problemi comuni.

---

## 1. Installazione

```bash
pip install kaggle
kaggle --version

```

Se il comando non viene trovato, usa `python -m kaggle` oppure verifica che la cartella degli eseguibili Python (es. `~/.local/bin` o `.venv/bin`) sia nel `PATH`.

---

## 2. Autenticazione

1. Vai su [kaggle.com](https://www.kaggle.com), clicca sulla tua foto profilo e apri **Settings**.
2. Nella sezione **API** clicca su **Create New Token**: verrà scaricato il file `kaggle.json`.
3. Spostalo nella cartella predefinita e imposta i permessi corretti:

```bash
mkdir -p ~/.kaggle
mv ~/Downloads/kaggle.json ~/.kaggle/
chmod 600 ~/.kaggle/kaggle.json

```

In alternativa, puoi usare le variabili d'ambiente:

```bash
export KAGGLE_USERNAME=tuo_username
export KAGGLE_KEY=la_tua_chiave

```

> Le variabili d'ambiente hanno la precedenza sul file `kaggle.json`. Se ricevi errori di autenticazione inattesi, controlla con `env | grep KAGGLE` di non avere vecchie variabili impostate nel terminale.

---

## 3. Regola d'oro sui nomi e sugli slug

* Il comando per notebook e script è `kaggle kernels` (con la **s** finale), non `kernel`.
* Dataset e kernel si identificano sempre con `utente/slug`, ad esempio `matteotocci/impainting-csv` oppure `matteotocci/pcnsl-nested-cv-real-only`.

* Lo **slug** non coincide sempre con il titolo visibile sul sito: verificalo con `kaggle datasets list --mine` o `kaggle kernels list --mine` (un refuso nello slug produce spesso un falso errore di permessi).

---

## 4. Dataset: scaricare, creare e aggiornare

### 4.1 Cercare e scaricare un dataset

```bash
kaggle datasets list -s "titanic"                       # cerca dataset pubblici
kaggle datasets files zynicide/wine-reviews              # elenca i file contenuti
kaggle datasets download zynicide/wine-reviews --unzip -p ./dati

```

### 4.2 Creare un nuovo dataset (file singoli)

```bash
mkdir mio_dataset
cp *.csv mio_dataset/
kaggle datasets init -p mio_dataset       # genera dataset-metadata.json

```

Apri `mio_dataset/dataset-metadata.json` e sostituisci i segnaposto predefiniti con il tuo slug e titolo (se lasci `INSERT_SLUG_HERE`, Kaggle restituisce `Default slug detected`):

```json
{
  "title": "Mio Dataset",
  "id": "tuo_username/mio-dataset",
  "licenses": [{"name": "CC0-1.0"}]
}

```

Pubblica il dataset:

```bash
kaggle datasets create -p mio_dataset

```

### 4.3 Aggiornare un dataset esistente

Per file singoli nella radice della cartella:

```bash
kaggle datasets version -p mio_dataset -m "Aggiornamento dati"

```

### 4.4 Caricare o aggiornare un dataset con sottocartelle (es. codice sorgente)

Di default, la CLI di Kaggle **salta le sottocartelle** (`Skipping folder... use '--dir-mode' to upload folders`) e restituisce `400 Client Error: Bad Request` se nella cartella ci sono solo directory.

Quando vuoi caricare una struttura di progetto (es. `src/`, `configs/`, `scripts/`), prepara una **cartella di staging pulita** (senza `.venv`, `.git`, `__pycache__` o vecchi output) e usa `--dir-mode tar` (oppure `zip`) per preservare l'albero delle directory:

```bash
# 1. Prepara una cartella di staging pulita
rm -rf /tmp/staging_codice
mkdir -p /tmp/staging_codice
cp -R src configs scripts /tmp/staging_codice/

# Rimuovi eventuali cache locali
find /tmp/staging_codice -type d \( -name "__pycache__" -o -name ".pytest_cache" -o -name ".ruff_cache" \) -exec rm -rf {} +

# 2. Crea o aggiorna dataset-metadata.json
cat <<'EOF' > /tmp/staging_codice/dataset-metadata.json
{
  "title": "PCNSL Code",
  "id": "tuo_username/pcnsl-code",
  "licenses": [{"name": "other"}]
}
EOF

# 3. Pubblica la nuova versione preservando le sottocartelle
kaggle datasets version -p /tmp/staging_codice --dir-mode tar -m "Aggiornamento codice"

```

Per elencare i tuoi dataset: `kaggle datasets list --mine`.

---

## 5. Eseguire codice su Kaggle (Notebook e Script)

Kaggle permette di lanciare da CLI sia **Notebook Jupyter** (`.ipynb`) sia **Script Python** (`.py`).

### 5.1 Struttura della cartella del kernel

Ogni kernel ha la propria cartella con il file di codice e `kernel-metadata.json` (il nome del file di metadati deve essere esattamente questo):

```text
mio_kernel/
├── kaggle_runner.py         # oppure 01_notebook.ipynb
└── kernel-metadata.json

```

> Tieni la cartella in cui scarichi gli output **fuori** dalla cartella del kernel, altrimenti il successivo `push` caricherà anche i vecchi risultati.

### 5.2 Requisito per i Notebook (`.ipynb`): il `kernelspec`

Kaggle esegue i `.ipynb` tramite Papermill, che richiede `metadata.kernelspec`. Se manca, il run fallisce con `No kernel name found in notebook`. Per aggiungerlo:

```bash
python - <<'EOF'
import json
p = "01_notebook.ipynb"
nb = json.load(open(p))
nb["metadata"]["kernelspec"] = {
    "display_name": "Python 3",
    "language": "python",
    "name": "python3",
}
json.dump(nb, open(p, "w"), indent=1)
EOF

```

### 5.3 Configurare `kernel-metadata.json`

Puoi generare il file base con `kaggle kernels init -p .` e compilarlo in base al tipo di esecuzione:

```json
{
  "id": "tuo_username/nome-kernel",
  "title": "Nome Kernel",
  "code_file": "kaggle_runner.py",
  "language": "python",
  "kernel_type": "script",
  "is_private": true,
  "enable_gpu": false,
  "enable_tpu": false,
  "enable_internet": false,
  "dataset_sources": [
    "tuo_username/impainting-csv",
    "tuo_username/pcnsl-code"
  ],
  "competition_sources": [],
  "kernel_sources": []
}

```

Campi chiave da controllare:

* **`kernel_type` e `code_file`**: usa `"script"` se `code_file` è un `.py` (es. `kaggle_runner.py`), oppure `"notebook"` se è un `.ipynb`.

* **`id`**: deve corrispondere allo slug del kernel su Kaggle (`utente/slug`).
* **`dataset_sources`**: elenca i dataset da montare automaticamente in `/kaggle/input/...` prima dell'avvio.

* **`enable_gpu`**: impostalo a `true` quando alleni reti neurali pesanti su GPU.
* **`enable_internet`**: impostalo a `true` solo se lo script deve clonare repository o scaricare pacchetti da internet; se usi dataset privati per dati e codice, puoi lasciarlo a `false` (consigliato per riproducibilità).



### 5.4 Lanciare, monitorare e scaricare i risultati

```bash
kaggle kernels push -p .                                  # carica ed esegue il job
kaggle kernels status tuo_username/nome-kernel            # controlla lo stato
kaggle kernels output tuo_username/nome-kernel -p ../output_kaggle

```

Stati possibili: `QUEUED`, `RUNNING`, `COMPLETE`, `ERROR`.

Per attendere il completamento dal terminale:

```bash
while true; do
  s=$(kaggle kernels status tuo_username/nome-kernel)
  echo "$s"
  echo "$s" | grep -qiE "complete|error|cancel" && break
  sleep 30
done

```

---

## 6. Importare i moduli della propria repo su Kaggle

Il comando `kaggle kernels push` carica solo il file indicato in `code_file`, non l'intero repository. Hai due strategie principali per usare i tuoi moduli (`src/`, `configs/`, `scripts/`):

### Strategia A — Dataset privato con il codice (consigliata, funziona anche offline)

Carichi il codice come dataset (vedi sezione 4.4) e lo aggiungi a `dataset_sources`. Nel tuo script runner risolvi dinamicamente i percorsi e imposti `PYTHONPATH`:

```python
import os, subprocess, sys
from pathlib import Path


def resolve_dataset(slug: str, owner: str = "tuo_username") -> Path:
    for p in [
        Path("/kaggle/input") / slug,
        Path("/kaggle/input/datasets") / owner / slug,
    ]:
        if p.exists():
            return p
    raise FileNotFoundError(f"Dataset '{owner}/{slug}' non trovato.")


code_root = resolve_dataset("pcnsl-code")
code_dir = sorted(code_root.rglob("run_nested_cv.py"))[0].parent.parent

data_root = resolve_dataset("impainting-csv")
data_dir = sorted(data_root.rglob("real_with_labels.csv"))[0].parent

env = {**os.environ, "PYTHONHASHSEED": "42", "PYTHONPATH": str(code_dir)}
subprocess.run(
    [
        sys.executable,
        str(code_dir / "scripts" / "run_nested_cv.py"),
        "--config",
        str(code_dir / "configs" / "experiment_config.yaml"),
        "--data-dir",
        str(data_dir),
        "--output-dir",
        "/kaggle/working/results/run_corrente",
    ],
    env=env,
    check=True,
)
```

### Strategia B — `git clone` all'avvio (richiede `enable_internet: true`)

Se preferisci clonare direttamente da GitHub (clonando in `/tmp` per non sporcare `/kaggle/working`):

```python
import os, subprocess, sys
from pathlib import Path

if Path("/kaggle").exists():
    repo = Path("/tmp/repo")
    if not repo.exists():
        subprocess.run(
            [
                "git",
                "clone",
                "--depth",
                "1",
                "https://github.com/TUO_UTENTE/TUA_REPO.git",
                str(repo),
            ],
            check=True,
        )
    sys.path.append(str(repo))
    os.chdir("/kaggle/working")
```

Per repository private, salva un token nei **Kaggle Secrets** (dalla UI web: *Add-ons → Secrets*) e leggilo con:

```python
from kaggle_secrets import UserSecretsClient

token = UserSecretsClient().get_secret("GITHUB_TOKEN")
```

---

## 7. Checklist prima di ogni push

Prima di lanciare un nuovo job su Kaggle:

1. **Verifica locale:** esegui `make check` e `pytest` per evitare errori di sintassi, import o tipi durante il run remoto.
2. **Aggiorna il dataset di codice (se hai modificato `src/` o `configs/`):** ricrea la cartella di staging pulita ed esegui `kaggle datasets version ... --dir-mode tar`.
3. **Controlla la cartella di output in `/kaggle/working`:** usa un nome cartella dedicato o pulito così i nuovi grafici e CSV non si mescolano con i risultati precedenti.
4. **Controlla `kernel-metadata.json`:** verifica `code_file`, `kernel_type`, `enable_gpu` e `dataset_sources`.



---

## 8. Gestione degli output e lettura dei log di errore

`kaggle kernels output` scarica tutto ciò che viene salvato in `/kaggle/working`, insieme al file `.log` dell'esecuzione.

Se lo stato del job è `ERROR`:

```bash
kaggle kernels output tuo_username/nome-kernel -p ../output_kaggle
tail -n 60 ../output_kaggle/*.log
grep -iE "error|exception|traceback" ../output_kaggle/*.log | head

```

---

## 9. Problemi comuni e soluzioni

| Errore | Causa e soluzione |
| --- | --- |
| `invalid choice: 'kernel'` | Il comando corretto è `kaggle kernels` con la `s` finale |
| `Default slug detected, please change values before uploading` | Hai lasciato `INSERT_SLUG_HERE` in `dataset-metadata.json`: imposta `title` e `id` |
| `Skipping folder: ... use '--dir-mode' to upload folders` + `400 Bad Request` | Stai caricando sottocartelle senza `--dir-mode tar` (o `zip`) |
| `Permission 'kernels.get' was denied` | Slug sbagliato (controlla con `kernels list --mine`), account diverso o kernel inesistente |
| `No kernel name found in notebook` | Manca `metadata.kernelspec` nel `.ipynb` (vedi sezione 5.2) |
| `ModuleNotFoundError: No module named 'src'` | `PYTHONPATH` non punta alla cartella che contiene `src/` oppure il dataset di codice non è stato aggiornato |
| `FileNotFoundError` su `/kaggle/input/...` | Percorso del dataset diverso (es. `/kaggle/input/datasets/utente/slug`): usa `Path("/kaggle/input").rglob(...)` |
| `401 Unauthorized` | Token `kaggle.json` errato o scaduto: rigeneralo dalle impostazioni |
| `kaggle: command not found` | Usa `python -m kaggle` oppure aggiungi la cartella `bin` del tuo ambiente al `PATH` |

---

## 10. Comandi di riferimento rapido

```bash
# Dataset
kaggle datasets list --mine
kaggle datasets download utente/dataset --unzip -p ./dati
kaggle datasets create -p ./cartella
kaggle datasets version -p ./cartella -m "messaggio"
kaggle datasets version -p ./cartella --dir-mode tar -m "messaggio con sottocartelle"

# Kernel (Notebook e Script)
kaggle kernels list --mine
kaggle kernels init -p .
kaggle kernels push -p .
kaggle kernels status utente/slug
kaggle kernels output utente/slug -p ./output
kaggle kernels pull utente/slug -p ./scaricato

```

```
