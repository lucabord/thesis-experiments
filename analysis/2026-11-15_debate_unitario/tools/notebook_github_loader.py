"""Cella di caricamento dati per il notebook di analisi, eseguibile anche con runpy."""

import json
import os
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from getpass import getpass
from pathlib import Path


REPO_URL = "https://github.com/lucabord/thesis-experiments.git"
# Solo per test o lavoro offline: deve essere impostata esplicitamente.
THESIS_EXPERIMENTS_DIR = os.environ.get("THESIS_EXPERIMENTS_DIR", str(Path.cwd() / "thesis-experiments")).strip()
IN_COLAB = bool(globals().get("IN_COLAB", "google.colab" in sys.modules))


def github_token():
    """Legge il segreto senza inserirlo nel notebook o nell'URL del repository."""
    token = os.environ.get("GITHUB_TOKEN", "").strip()
    if not token and IN_COLAB:
        try:
            from google.colab import userdata

            token = (userdata.get("GITHUB_TOKEN") or "").strip()
        except Exception:
            # Un segreto assente o non autorizzato può essere fornito con getpass.
            pass
    if not token and (IN_COLAB or sys.stdin.isatty()):
        token = getpass("Token GitHub (sola lettura): ").strip()
    if not token:
        raise RuntimeError(
            "Imposta GITHUB_TOKEN nei Segreti di Colab (abilitando l'accesso al "
            "notebook) oppure nell'ambiente. Il token deve poter leggere la repo."
        )
    return token


def clone_github_repository():
    """Clona il branch predefinito in una nuova directory temporanea."""
    token = github_token()
    repository = Path(tempfile.mkdtemp(prefix="thesis_experiments_")) / "repo"
    with tempfile.TemporaryDirectory(prefix="thesis_git_auth_") as auth_dir:
        askpass = Path(auth_dir) / "askpass.sh"
        askpass.write_text(
            '#!/bin/sh\ncase "$1" in\n'
            '*Username*) printf "%s" "x-access-token" ;;\n'
            '*) printf "%s" "$GITHUB_TOKEN" ;;\nesac\n',
            encoding="utf-8",
        )
        askpass.chmod(0o700)
        clone_env = os.environ.copy()
        clone_env.update(
            GITHUB_TOKEN=token,
            GIT_ASKPASS=str(askpass),
            GIT_TERMINAL_PROMPT="0",
        )
        # Nessun --branch: GitHub determina il branch predefinito corrente.
        try:
            result = subprocess.run(
                [
                    "git", "-c", "credential.helper=", "clone", "--depth", "1",
                    REPO_URL, str(repository),
                ],
                env=clone_env,
                capture_output=True,
                text=True,
                timeout=600,
            )
        except subprocess.TimeoutExpired:
            raise RuntimeError("Download GitHub oltre il limite di 10 minuti.") from None
        except FileNotFoundError:
            raise RuntimeError("Git non è installato nell'ambiente del notebook.") from None
        finally:
            clone_env.pop("GITHUB_TOKEN", None)
        if result.returncode:
            details = result.stderr.replace(token, "[TOKEN NASCOSTO]").strip()
            raise RuntimeError("Download GitHub fallito: " + details) from None
    return repository


def validate_experiments_root(directory):
    """Accetta il repository oppure la sua sottocartella experiments."""
    directory = Path(directory).expanduser().resolve()
    root = directory / "experiments" if (directory / "experiments").is_dir() else directory
    if not root.is_dir():
        raise FileNotFoundError(f"Cartella esperimenti assente: {root}")
    families = {path.name for path in root.iterdir() if path.is_dir()}
    if "DeepSeek" not in families:
        raise FileNotFoundError("Manca experiments/DeepSeek.")
    no_llm = root / "EXP_BASELINES" / "EXP_BASELINES_NO_LLM"
    if not no_llm.is_dir():
        raise FileNotFoundError("Manca experiments/EXP_BASELINES/EXP_BASELINES_NO_LLM.")
    qwen = [name for name in ("Qwen", "Qwen_32B") if name in families]
    if len(qwen) != 1:
        raise ValueError(
            "Serve un solo ramo experiments/Qwen oppure experiments/Qwen_32B. "
            "La presenza di entrambi richiede una selezione esplicita dei dati."
        )
    return root, qwen[0], families


def git_value(repository, *arguments):
    """Restituisce metadati Git locali, se presenti, senza contattare GitHub."""
    try:
        result = subprocess.run(
            ["git", "-C", str(repository), *arguments],
            capture_output=True,
            text=True,
            timeout=30,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return None
    return result.stdout.strip() if result.returncode == 0 else None


if THESIS_EXPERIMENTS_DIR:
    EXPERIMENTS_ROOT, QWEN_ROOT_NAME, found_families = validate_experiments_root(
        THESIS_EXPERIMENTS_DIR
    )
    REPO_DIR = EXPERIMENTS_ROOT.parent
    DATA_SOURCE = "local_override"
else:
    raise RuntimeError("This revision requires current local data: set THESIS_EXPERIMENTS_DIR.")

# Il parser e i confronti usano sempre la stessa etichetta, anche con cartella Qwen.
MODEL_FAMILY_ALIASES = {"Qwen": "Qwen_32B", "Qwen_32B": "Qwen_32B", "DeepSeek": "DeepSeek"}
DATA_ROOTS = [
    EXPERIMENTS_ROOT / "DeepSeek",
    EXPERIMENTS_ROOT / QWEN_ROOT_NAME,
    EXPERIMENTS_ROOT / "EXP_BASELINES" / "EXP_BASELINES_NO_LLM",
]


def is_duplicate_llm_baseline(path):
    """Esclude una copia annidata solo se esiste il corrispondente file diretto."""
    parts = path.relative_to(EXPERIMENTS_ROOT).parts
    if (
        len(parts) < 4
        or parts[0] not in ("DeepSeek", QWEN_ROOT_NAME)
        or parts[1:3] != ("EXP_BASELINES_LLM", "EXP_BASELINES_LLM")
    ):
        return False
    return EXPERIMENTS_ROOT.joinpath(*parts[:2], *parts[3:]).is_file()


def experiment_files(pattern):
    return sorted(
        path
        for root in DATA_ROOTS
        for path in root.rglob(pattern)
        if not is_duplicate_llm_baseline(path)
    )


summary_files = experiment_files("average/summary.json")
config_files = experiment_files("run_*/config.json")
distillation_decision_files = experiment_files("FLwithAP_distillation_decisions.csv")
cache_decision_files = experiment_files("FLwithAP_caching_decisions.csv")
agent_metrics_files = experiment_files("FLwithAP_agent_metrics.csv")
performance_files = experiment_files("FLwithAP_performance_metrics.csv")
if not summary_files or not config_files:
    raise ValueError("Nessun summary o config trovato nei rami selezionati.")

GITHUB_COMMIT = git_value(REPO_DIR, "rev-parse", "HEAD")
GITHUB_BRANCH = git_value(REPO_DIR, "branch", "--show-current")
DATA_SOURCE_INFO = {
    "source": DATA_SOURCE,
    "repository_url": REPO_URL if DATA_SOURCE == "github" else None,
    "git_commit": GITHUB_COMMIT,
    "git_branch": GITHUB_BRANCH,
    "experiments_root": str(EXPERIMENTS_ROOT),
    "qwen_directory": QWEN_ROOT_NAME,
    "loaded_at_utc": datetime.now(timezone.utc).isoformat(),
    "file_counts": {
        "summary": len(summary_files),
        "config": len(config_files),
        "distillation_decisions": len(distillation_decision_files),
        "cache_decisions": len(cache_decision_files),
        "agent_metrics": len(agent_metrics_files),
        "performance_metrics": len(performance_files),
    },
}
if globals().get("OUTPUT_DIR") is not None:
    provenance_path = Path(OUTPUT_DIR) / "data_source.json"
    provenance_path.parent.mkdir(parents=True, exist_ok=True)
    provenance_path.write_text(
        json.dumps(DATA_SOURCE_INFO, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

print("Sorgente dati:", DATA_SOURCE)
if DATA_SOURCE == "github":
    print("Repository GitHub:", REPO_URL)
print("Branch:", GITHUB_BRANCH or "non disponibile", "| Commit:", GITHUB_COMMIT or "non disponibile")
print("Cartelle:", sorted(found_families), "| Ramo Qwen:", QWEN_ROOT_NAME)
print("Summary:", len(summary_files), "| Config:", len(config_files))
