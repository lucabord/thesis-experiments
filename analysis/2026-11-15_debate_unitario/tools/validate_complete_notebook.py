"""Execute notebook cells in order against the explicitly selected local dataset."""

import contextlib
import base64
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import time
import traceback
import warnings

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/tesi-review-matplotlib")
os.environ.setdefault("XDG_CACHE_HOME", "/private/tmp/tesi-rq2-cache")
Path(os.environ["XDG_CACHE_HOME"]).mkdir(parents=True, exist_ok=True)

import matplotlib.pyplot as plt
import nbformat

root = Path(__file__).resolve().parents[1]
notebook_path = Path(sys.argv[1]) if len(sys.argv) > 1 else root / "Tesi_Analisi_Dati_meeting_distillation_cache_Qwen32_comparison_completo_revisionato.ipynb"
notebook = nbformat.read(notebook_path, as_version=4)
four_parts = notebook.metadata.get("flash_analysis", {}).get("layout") in {"four_parts", "five_parts"}
paired_protocol = notebook.metadata.get("flash_analysis", {}).get("protocol_version") == "paired_joint_binomial_v1"
default_output = "statistical_analysis_2026-11-06_rq2" if notebook.metadata.get("flash_analysis", {}).get("rq2_uncertainty") else "statistical_analysis_2026-11-04"
output_dir = Path(os.environ.get("THESIS_ANALYSIS_OUTPUT_DIR", str(root / default_output)))
output_dir.mkdir(exist_ok=True)
os.environ["THESIS_EXPERIMENTS_DIR"] = str(root / "thesis-experiments")
namespace = {"__name__": "__main__"}
report = {"notebook": str(notebook_path), "cells": [], "warnings": [], "success": False}
primary_input_names = ["analysis_df.csv", "flash_joint_tests.csv", "flash_joint_shortlist.csv", "flash_joint_paired_outcomes.csv"]
primary_input_sha256 = {name: hashlib.sha256((output_dir / name).read_bytes()).hexdigest() for name in primary_input_names if (output_dir / name).is_file()}
start = time.monotonic()
active_outputs = []
active_cell_id = None


def capture_display(*values, **kwargs):
    """Persist bounded table previews; full data remain in the exported CSVs."""
    for value in values:
        data = {"text/plain": repr(value)}
        if hasattr(value, "_repr_png_"):
            png = value._repr_png_()
            if isinstance(png, tuple):
                png = png[0]
            if png:
                data["image/png"] = png if isinstance(png, str) else base64.b64encode(png).decode("ascii")
        if hasattr(value, "_repr_html_"):
            html = value._repr_html_()
            if html:
                data["text/html"] = html
        active_outputs.append(nbformat.v4.new_output("display_data", data=data, metadata={}))


def show_and_close(*args, **kwargs):
    """Render all figures and release memory after the normal savefig calls."""
    for number in plt.get_fignums():
        figure = plt.figure(number)
        figure.canvas.draw()
        if active_cell_id == "thesis-images-render":
            stream = io.BytesIO()
            figure.savefig(stream, format="png", dpi=110, facecolor="white")
            active_outputs.append(nbformat.v4.new_output("display_data", data={
                "image/png": base64.b64encode(stream.getvalue()).decode("ascii"),
                "text/plain": "Figura della tesi (PNG e SVG ad alta risoluzione esportati)",
            }, metadata={}))
    plt.close("all")


plt.show = show_and_close

try:
    with (output_dir / "execution.log").open("w") as log:
        for index, cell in enumerate(notebook.cells):
            if cell.cell_type != "code":
                continue
            print(f"RUN {index} {cell.id}", flush=True)
            active_outputs = []
            active_cell_id = cell.id
            cell_start = time.monotonic()
            cell_log = io.StringIO()
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                with contextlib.redirect_stdout(cell_log), contextlib.redirect_stderr(cell_log):
                    exec(compile(cell.source, f"{notebook_path.name}:cell-{index}", "exec"), namespace)
            log.write(cell_log.getvalue())
            if cell_log.getvalue():
                active_outputs.insert(0, nbformat.v4.new_output("stream", name="stdout", text=cell_log.getvalue()))
            cell.outputs = active_outputs
            cell.execution_count = len(report["cells"]) + 1
            if cell.id == "environment-code":
                namespace["OUTPUT_DIR"] = output_dir
                namespace["display"] = capture_display
            report["cells"].append({"index": index, "id": cell.id, "seconds": round(time.monotonic() - cell_start, 3)})
            report["warnings"].extend({"cell_id": cell.id, "category": type(item.message).__name__, "message": str(item.message)} for item in caught)
            plt.close("all")
except Exception:
    report["error"] = traceback.format_exc()
    print(report["error"], flush=True)
else:
    report["success"] = True
    run_df = namespace["run_df"]
    report["run_counts"] = {str(key): int(value) for key, value in run_df.groupby(["model_family", "experiment_phase"]).size().items()}
    report["total_runs"] = len(run_df)
    report["source"] = namespace["DATA_SOURCE_INFO"]
    report["figures"] = len(list(output_dir.glob("*.png")))
    if four_parts:
        report["four_parts"] = {}
        for teacher in ["deepseek", "qwen"]:
            results = namespace[f"{teacher}_results"]
            report["four_parts"][teacher] = {
                section: {name: len(value) for name, value in tables.items() if hasattr(value, "to_csv")}
                for section, tables in results.items()
            }
            results["final"]["winners"].to_csv(output_dir / f"{teacher}_final_winners.csv", index=False)
        report["four_parts"]["cross"] = {
            phase: {name: len(value) for name, value in result.items() if hasattr(value, "to_csv")}
            for phase, result in namespace["cross_results"].items()
        }
        assert list(namespace["deepseek_results"]) == list(namespace["qwen_results"])
        assert len(namespace["static_runs"]) == 60
        assert len(namespace["deepseek_results"]["baseline"]["runs"]) == 60
        assert len(namespace["qwen_results"]["baseline"]["runs"]) == 60
        for teacher in ["deepseek", "qwen"]:
            tests = namespace[f"{teacher}_results"]["final"]["pairwise"]
            assert len(tests) == 14_310
            assert tests["n_pairs"].eq(10).all()
        for phase, expected in [("Original", 30), ("Cache", 330), ("Distillation", 180)]:
            tests = namespace["cross_results"][phase]["tests"]
            assert len(tests) == expected
            assert tests["n_pairs"].eq(10).all()
        report["four_parts"]["teacher_symmetry_checked"] = True
    if notebook.metadata.get("flash_analysis", {}).get("layout") == "five_parts":
        from PIL import Image
        thesis_dir = namespace["THESIS_IMAGE_DIR"]
        expected_pdfs = notebook.metadata["flash_analysis"]["thesis_images"]["figures"]
        assert len(expected_pdfs) == 7 and all(name.endswith(".pdf") for name in expected_pdfs)
        manifest = json.loads((thesis_dir / "manifest.json").read_text())
        assert sorted(expected_pdfs) == sorted(manifest["pdf_files"])
        assert manifest["n_comparisons"] == len(namespace["primary_joint_results"]["tests"])
        assert manifest["n_selected"] == len(namespace["primary_joint_results"]["shortlist"])
        assert set(manifest["context_row_counts"].values()) == {51}
        assert set(manifest["effect_codes"]) == {"negligible", "small", "medium", "large"}
        for name in expected_pdfs:
            pdf_path = thesis_dir / name
            assert pdf_path.read_bytes().startswith(b"%PDF-"), name
            for extension in [".png", ".svg"]:
                assert pdf_path.with_suffix(extension).is_file(), (name, extension)
            with Image.open(pdf_path.with_suffix(".png")) as preview:
                assert preview.width > 500 and preview.height > 100, name
            assert (namespace["DEST"] / name).read_bytes() == pdf_path.read_bytes(), name
        for relative, expected_hash in manifest["input_sha256"].items():
            assert hashlib.sha256((root / relative).read_bytes()).hexdigest() == expected_hash
        supplementary_dir = output_dir / "supplementary"
        supplementary = json.loads((supplementary_dir / "supplementary_metadata.json").read_text())
        selected = namespace["pd"].read_csv(supplementary_dir / "selected_effects.csv")
        assert len(selected) == len(namespace["primary_joint_results"]["shortlist"])
        assert selected["candidate_id"].is_unique
        for metric in ["val_f1", "total_fl_time_s", "total_tokens"]:
            assert set(selected[f"{metric}_a12_effect_label"]).issubset(manifest["effect_codes"])
        for name, expected_hash in supplementary["input_sha256"].items():
            assert hashlib.sha256((output_dir / name).read_bytes()).hexdigest() == expected_hash
        report["thesis_images"] = {"evidence_rows": len(selected), "pdf_files": expected_pdfs,
                                   "preview_count": 7, "output_directory": str(thesis_dir),
                                   "manifest_and_schema_checked": True}
        report["supplementary"] = supplementary["validation"]
    if paired_protocol:
        primary = namespace["primary_joint_results"]
        tests = primary["tests"]
        assert len(tests) == 204 and tests["n_pairs"].eq(10).all()
        assert len(primary["paired_outcomes"]) == 2040
        assert tests["context_family_size"].eq(51).all()
        assert tests.groupby(["model_family", "task", "scenario_id"]).size().eq(51).all()
        assert namespace["np"].isclose(tests["p_joint_holm_global"].min(), 204 / 1024)
        assert namespace["np"].array_equal(tests["supported_in_context"], tests["n_joint_success"].eq(10))
        outcomes = primary["paired_outcomes"]
        assert namespace["np"].array_equal(outcomes["quality_success"], outcomes["f1_difference"].ge(-.01))
        assert outcomes["run_id"].nunique() == 10
        report["paired_protocol"] = {
            "comparisons": len(tests), "paired_outcomes": len(outcomes),
            "supported_context": int(tests["supported_in_context"].sum()),
            "supported_global": int(tests["supported_globally"].sum()),
            "shortlist_3_objectives": len(primary["shortlist"]),
            "frontier_cost": int(tests["on_cost_frontier_eligible"].sum()),
            "frontier_quality_time": int(tests["on_quality_time_frontier_eligible"].sum()),
            "inclusive_f1_margin": True,
            "local_source_only": namespace["DATA_SOURCE_INFO"]["source"] == "local_override",
            "provider_changes": sum(
                json.loads((Path(namespace["analysis_df"].loc[
                    namespace["analysis_df"]["model_family"].eq(item.model_family)
                    & namespace["analysis_df"]["task"].eq(item.task)
                    & namespace["analysis_df"]["config_id"].eq(config), "summary_path"].iloc[0]).parents[2]
                    / "manifest.json").read_text())["llm"]["provider"] !=
                json.loads((Path(namespace["analysis_df"].loc[
                    namespace["analysis_df"]["model_family"].eq(item.model_family)
                    & namespace["analysis_df"]["task"].eq(item.task)
                    & namespace["analysis_df"]["config_id"].eq(item.id_b), "summary_path"].iloc[0]).parents[2]
                    / "manifest.json").read_text())["llm"]["provider"]
                for item in tests.itertuples() for config in [item.id_a]
            ),
        }
    if notebook.metadata.get("flash_analysis", {}).get("rq2_uncertainty"):
        rq2 = namespace["rq2_results"]
        rq2_intervals = rq2["intervals"]
        assert len(rq2_intervals) == 408
        assert rq2_intervals.n_runs.eq(10).all()
        assert rq2_intervals.groupby(["task", "model_family", "metric"]).size().eq(51).all()
        assert rq2["metadata"]["validation"]["independent_bca_intervals_verified"] == 408
        assert rq2["metadata"]["validation"]["warning_count"] == 0
        assert rq2["metadata"]["hypothesis_test"] is None
        rq2_dir = output_dir / "rq2"
        assert hashlib.sha256((rq2_dir / "rq2_run_observations.csv").read_bytes()).hexdigest() == rq2["metadata"]["observations_sha256"]
        rq2_manifest = json.loads((rq2_dir / "figures/manifest.json").read_text())
        assert hashlib.sha256((rq2_dir / "rq2_configuration_intervals.csv").read_bytes()).hexdigest() == rq2_manifest["input_sha256"]
        assert len(notebook.metadata["flash_analysis"]["rq2_uncertainty"]["figures"]) == 9
        for name in notebook.metadata["flash_analysis"]["rq2_uncertainty"]["figures"]:
            pdf_path = rq2_dir / "figures" / name
            assert pdf_path.read_bytes().startswith(b"%PDF-")
            assert (output_dir / "thesis_images" / name).read_bytes() == pdf_path.read_bytes()
            assert pdf_path.with_suffix(".svg").is_file()
            with Image.open(pdf_path.with_suffix(".png")) as preview:
                assert preview.width > (500 if "legend" in name else 1000)
                assert preview.height > (50 if "legend" in name else 600)
        report["rq2_uncertainty"] = rq2["metadata"]
    report["tables"] = {}
    for name, value in namespace.items():
        if name.endswith("_df") and hasattr(value, "to_csv"):
            value.to_csv(output_dir / f"{name}.csv", index=False)
            report["tables"][name] = len(value)
    current_primary_sha256 = {name: hashlib.sha256((output_dir / name).read_bytes()).hexdigest() for name in primary_input_names}
    assert not primary_input_sha256 or primary_input_sha256 == current_primary_sha256, "Primary data hashes changed during notebook integration"
    report["primary_input_sha256"] = current_primary_sha256
    report["primary_data_hash_unchanged"] = bool(primary_input_sha256 == current_primary_sha256)
finally:
    if sys.exc_info()[0] is not None:
        report["success"] = False
        report["error"] = traceback.format_exc()
        print(report["error"], flush=True)
    report["seconds"] = round(time.monotonic() - start, 3)
    if report["success"]:
        nbformat.validate(notebook)
        nbformat.write(notebook, notebook_path)
    (output_dir / "validation.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({key: report[key] for key in ["success", "seconds"]}), flush=True)
    sys.exit(0 if report["success"] else 1)
