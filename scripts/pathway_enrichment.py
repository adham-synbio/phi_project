"""
scripts/pathway_enrichment.py

Python/GSEApy version of pathway enrichment — same statistical design as
pathway_enrichment.R (clusterProfiler), reimplemented so it runs natively
in the project's existing Colab/A100 + Drive environment instead of
requiring an R kernel alongside the Python one.

METHOD: GO Biological Process over-representation analysis (ORA) via
gseapy.enrich() -- a local Fisher's-exact-test ORA against a GMT gene-set
file and a CUSTOM background (not gseapy's/Enrichr's whole-genome default).
This custom-background requirement is what makes gseapy.enrich() the right
function here rather than gseapy.enrichr() (which queries the Enrichr web
API using a fixed genome-wide background and would silently give a
statistically different, less defensible answer for this project).

PARAMETERS -- same as the R version, drawn from the drug-repurposing paper
reviewed earlier in this project (Section 2.5 tool stack):
    - term size filter: 15-500 genes
    - p-value cutoff: 0.01
    - BH-adjusted p-value ("Adjusted P-value" in gseapy's output) cutoff: 0.05

PROJECT CONVENTIONS ASSUMED (adjust the constants below if these don't
match your actual layout on Drive):
    PROJECT_ROOT              = /content/drive/MyDrive/ppi_project
    curated pair tables       = data/curated/human_virus_pairs_{train,test}.tsv
                                 (used to build the background universe if
                                 one isn't supplied explicitly)
    annotation outputs        = results/annotation/
    predictions table (batch mode, if you have one) is ASSUMED to have
    columns: pathogen_uniprot, human_uniprot, probability -- adjust
    --pred-cols if your actual predictions file uses different names.

GMT CACHING: the GO_Biological_Process_2023 gene set library (~50MB) is
downloaded once from Enrichr's library endpoint and cached to
results/annotation/.gmt_cache/ on Drive, so repeat runs across sessions
don't re-download it.

USAGE (single gene list):
    python pathway_enrichment.py \\
        --foreground results/predictions/sars_cov2_orf3a_interactors.txt \\
        --output-prefix results/annotation/sars_cov2_orf3a

    (background defaults to the full curated human universe, built
    automatically from data/curated/human_virus_pairs_{train,test}.tsv
    the first time it's needed, and cached to
    results/annotation/human_universe_uniprot.txt for reuse)

USAGE (batch, over a predictions table -- one enrichment run per pathogen
protein that has enough predicted interactors above the threshold):
    python pathway_enrichment.py \\
        --predictions results/predictions/sars_cov2_predictions.tsv \\
        --prob-threshold 0.7 \\
        --output-dir results/annotation/pathway_enrichment

DEPENDENCIES:
    pip install gseapy mygene --break-system-packages
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import pandas as pd
import requests

# ---------------------------------------------------------------------------
# Project layout -- edit these four lines if your Drive structure differs.
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(os.environ.get("PPI_PROJECT_ROOT", "/content/drive/MyDrive/ppi_project"))
CURATED_TRAIN = PROJECT_ROOT / "data/curated/human_virus_pairs_train.tsv"
CURATED_TEST = PROJECT_ROOT / "data/curated/human_virus_pairs_test.tsv"
ANNOTATION_DIR = PROJECT_ROOT / "results/annotation"
GMT_CACHE_DIR = ANNOTATION_DIR / ".gmt_cache"
UNIVERSE_CACHE = ANNOTATION_DIR / "human_universe_uniprot.txt"

GMT_LIBRARY = "GO_Biological_Process_2023"
GMT_URL = f"https://maayanlab.cloud/Enrichr/geneSetLibrary?mode=text&libraryName={GMT_LIBRARY}"

MIN_TERM_SIZE = 15
MAX_TERM_SIZE = 500
PVALUE_CUTOFF = 0.01
ADJ_PVALUE_CUTOFF = 0.05


def ensure_gmt_cached() -> Path:
    GMT_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    gmt_path = GMT_CACHE_DIR / f"{GMT_LIBRARY}.gmt"
    if gmt_path.exists() and gmt_path.stat().st_size > 0:
        return gmt_path
    print(f"Downloading {GMT_LIBRARY} gene set library (first run only, cached after this)...")
    resp = requests.get(GMT_URL, timeout=60)
    resp.raise_for_status()
    gmt_path.write_text(resp.text)
    print(f"Cached -> {gmt_path} ({gmt_path.stat().st_size / 1e6:.1f} MB)")
    return gmt_path


def filter_gmt_by_term_size(gmt_path: Path, min_size: int, max_size: int) -> Path:
    """
    gseapy.enrich() doesn't expose minGSSize/maxGSSize the way clusterProfiler
    does, so the term-size filter (15-500 genes, from the paper's recipe) is
    applied here directly on the GMT before running enrichment -- functionally
    identical to clusterProfiler's minGSSize/maxGSSize behavior.
    """
    filtered_path = gmt_path.with_name(gmt_path.stem + f"_size{min_size}-{max_size}.gmt")
    if filtered_path.exists():
        return filtered_path
    kept, dropped = 0, 0
    with open(gmt_path) as fin, open(filtered_path, "w") as fout:
        for line in fin:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue
            genes = [g for g in parts[2:] if g.strip()]
            if min_size <= len(genes) <= max_size:
                fout.write(line)
                kept += 1
            else:
                dropped += 1
    print(f"GMT term-size filter ({min_size}-{max_size} genes): kept {kept}, dropped {dropped}")
    return filtered_path


def uniprot_to_symbol(accessions, batch_size=100):
    """
    Maps UniProt accessions -> primary gene symbols via UniProt's
    /uniprotkb/accessions batch endpoint (built for exactly this: looking
    up many known accessions at once). Synchronous TSV response, no job
    submission/polling, batched at 100 accessions per request (that
    endpoint's documented practical limit).

    THIRD attempt at this function, and worth recording why the first two
    failed, since the failure modes were both silent/confusing rather than
    a clean error:
      1. GET /uniprotkb/search with accessions crammed into the query
         string broke on a long query (~5000 chars) with a 400 whose
         error URL showed an EMPTY query param -- not a "too long" error,
         which made it look like a code bug rather than a length limit.
      2. POST /idmapping/run -> stream, mapping to="UniProtKB", assumed
         each result's "to" field was a full nested entry object (as it
         is when mapping between two structured databases). In practice
         it came back as a bare accession string, so `.get("genes")`
         crashed with AttributeError.
    This third approach sidesteps both: no long query string (batched at
    100), and a flat TSV response with an explicit gene_primary column,
    nothing to misinterpret about response shape.
    """
    accessions = list(dict.fromkeys(a.strip() for a in accessions if a.strip()))
    if not accessions:
        return {}

    mapping = {}
    n_batches = (len(accessions) + batch_size - 1) // batch_size
    for i in range(0, len(accessions), batch_size):
        batch = accessions[i:i + batch_size]
        batch_num = i // batch_size + 1
        try:
            resp = requests.get(
                "https://rest.uniprot.org/uniprotkb/accessions",
                params={"accessions": ",".join(batch), "fields": "accession,gene_primary", "format": "tsv"},
                timeout=30,
            )
            resp.raise_for_status()
        except requests.exceptions.HTTPError as e:
            print(f"WARNING: batch {batch_num}/{n_batches} ({len(batch)} accessions) failed: {e} -- skipping this batch")
            continue

        lines = resp.text.strip().splitlines()
        if len(lines) <= 1:
            continue  # header only, no hits in this batch
        for line in lines[1:]:
            parts = line.split("\t")
            if len(parts) >= 2 and parts[1].strip():
                mapping[parts[0]] = parts[1].strip()

        if n_batches > 5 and batch_num % 10 == 0:
            print(f"  ... gene symbol lookup: {batch_num}/{n_batches} batches done")

    return mapping


def build_universe_from_curated_tables():
    if UNIVERSE_CACHE.exists():
        accs = [l.strip() for l in UNIVERSE_CACHE.read_text().splitlines() if l.strip()]
        print(f"Loaded cached background universe: {len(accs)} accessions ({UNIVERSE_CACHE})")
        return accs

    if not (CURATED_TRAIN.exists() and CURATED_TEST.exists()):
        raise FileNotFoundError(
            f"Can't auto-build background universe -- expected curated tables at "
            f"{CURATED_TRAIN} and {CURATED_TEST}. Pass --background explicitly instead, "
            f"or adjust CURATED_TRAIN/CURATED_TEST at the top of this script."
        )

    train_df = pd.read_csv(CURATED_TRAIN, sep="\t")
    test_df = pd.read_csv(CURATED_TEST, sep="\t")
    human_col = "human_acc" if "human_acc" in train_df.columns else "human_uniprot"
    accs = sorted(set(train_df[human_col]) | set(test_df[human_col]))

    ANNOTATION_DIR.mkdir(parents=True, exist_ok=True)
    UNIVERSE_CACHE.write_text("\n".join(accs))
    print(f"Built background universe from curated tables: {len(accs)} accessions -> {UNIVERSE_CACHE}")
    return accs


def get_background_symbols(background_acc):
    """
    Maps the background universe to gene symbols once and caches the
    result to disk, keyed by a hash of the accession list. In batch mode
    the same background (the full curated human universe) is reused
    across every pathogen protein -- without this cache, that's the same
    ~6,500-protein UniProt lookup repeated once per pathogen, which is
    both slow and unnecessary API load.
    """
    import hashlib
    key = hashlib.sha1("\n".join(sorted(background_acc)).encode()).hexdigest()[:16]
    cache_path = ANNOTATION_DIR / f".bg_symbols_cache_{key}.json"
    if cache_path.exists():
        with open(cache_path) as f:
            bg_map = json.load(f)
        print(f"Loaded cached background gene-symbol mapping: {len(bg_map)} proteins ({cache_path.name})")
        return bg_map

    bg_map = uniprot_to_symbol(background_acc)
    ANNOTATION_DIR.mkdir(parents=True, exist_ok=True)
    with open(cache_path, "w") as f:
        json.dump(bg_map, f)
    print(f"Cached background gene-symbol mapping: {len(bg_map)} proteins -> {cache_path.name}")
    return bg_map


def run_enrichment(foreground_acc, background_acc, output_prefix: str, bg_map=None):
    output_prefix_path = Path(output_prefix)
    output_prefix_path.parent.mkdir(parents=True, exist_ok=True)

    foreground_acc = list(dict.fromkeys(a.strip() for a in foreground_acc if a.strip()))
    background_acc = list(dict.fromkeys(a.strip() for a in background_acc if a.strip()))

    print(f"Foreground (predicted interactors): {len(foreground_acc)} proteins")
    print(f"Background (full curated universe): {len(background_acc)} proteins")

    if len(foreground_acc) < 3:
        msg = (f"SKIPPED: only {len(foreground_acc)} predicted interactor(s) -- too few for "
               f"meaningful over-representation analysis (minimum ~3-5 recommended). Expected "
               f"for single-protein or narrow queries, not a pipeline error.")
        print(msg)
        (output_prefix_path.parent / f"{output_prefix_path.name}_BP_enrichment_SKIPPED.txt").write_text(msg)
        return None

    fg_map = uniprot_to_symbol(foreground_acc)
    if bg_map is None:
        bg_map = uniprot_to_symbol(background_acc)

    fg_symbols = sorted(set(fg_map.values()))
    bg_symbols = sorted(set(bg_map.values()))

    print(f"Foreground mapped to gene symbols: {len(fg_symbols)} / {len(foreground_acc)} "
          f"({len(foreground_acc) - len(fg_map)} unmapped)")
    print(f"Background mapped to gene symbols: {len(bg_symbols)} / {len(background_acc)} "
          f"({len(background_acc) - len(bg_map)} unmapped)")

    if not fg_symbols:
        msg = ("SKIPPED: 0 foreground proteins mapped to gene symbols -- cannot run enrichment. "
               "Check that the input accessions are valid, currently-active UniProt accessions "
               "(a TrEMBL entry that's since been merged/demerged will fail to map).")
        print(msg)
        (output_prefix_path.parent / f"{output_prefix_path.name}_BP_enrichment_SKIPPED.txt").write_text(msg)
        return None
    if not bg_symbols:
        msg = "SKIPPED: 0 background proteins mapped to gene symbols -- cannot compute a valid background for ORA."
        print(msg)
        (output_prefix_path.parent / f"{output_prefix_path.name}_BP_enrichment_SKIPPED.txt").write_text(msg)
        return None

    import gseapy as gp

    gmt_path = ensure_gmt_cached()
    filtered_gmt = filter_gmt_by_term_size(gmt_path, MIN_TERM_SIZE, MAX_TERM_SIZE)

    enr = gp.enrich(
        gene_list=fg_symbols,
        gene_sets=str(filtered_gmt),
        background=bg_symbols,
        outdir=None,  # we write our own output files below, not gseapy's default layout
    )

    result_df = enr.results.copy()
    # gseapy's enrich() reports "Adjusted P-value" (BH) and "P-value" columns natively.
    sig_df = result_df[
        (result_df["P-value"] < PVALUE_CUTOFF) & (result_df["Adjusted P-value"] < ADJ_PVALUE_CUTOFF)
    ].sort_values("Adjusted P-value")

    out_tsv = f"{output_prefix}_BP_enrichment.tsv"
    sig_df.to_csv(out_tsv, sep="\t", index=False)
    print(f"Wrote {len(sig_df)} significant BP terms -> {out_tsv}")

    if len(sig_df) > 0:
        out_png = f"{output_prefix}_BP_enrichment.png"
        try:
            ax = gp.dotplot(
                sig_df.head(20),
                column="Adjusted P-value",
                x=None,
                title="GO Biological Process enrichment (predicted host interactors)",
                cmap="viridis_r",
                size=6,
                figsize=(6, max(3, min(10, 0.3 * len(sig_df)))),
                ofname=out_png,
            )
            print(f"Wrote dotplot -> {out_png}")
        except Exception as e:  # noqa: BLE001 -- plotting failure shouldn't kill the run
            print(f"WARNING: dotplot generation failed ({e}); TSV result is still valid and written.")
    else:
        print("No significant terms at p<0.01 / adj-p<0.05 -- writing empty table only, no plot.")

    summary = {
        "n_foreground_input": len(foreground_acc),
        "n_foreground_mapped": len(fg_symbols),
        "n_background_input": len(background_acc),
        "n_background_mapped": len(bg_symbols),
        "n_significant_terms": int(len(sig_df)),
        "params": {
            "min_term_size": MIN_TERM_SIZE, "max_term_size": MAX_TERM_SIZE,
            "pvalue_cutoff": PVALUE_CUTOFF, "adj_pvalue_cutoff": ADJ_PVALUE_CUTOFF,
            "gene_set_library": GMT_LIBRARY,
        },
    }
    out_json = f"{output_prefix}_BP_enrichment_summary.json"
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Wrote run summary -> {out_json}")
    return sig_df


def run_batch(predictions_tsv, prob_threshold, output_dir, pathogen_col, human_col, prob_col):
    df = pd.read_csv(predictions_tsv, sep="\t")
    for col in (pathogen_col, human_col, prob_col):
        if col not in df.columns:
            raise ValueError(
                f"Column '{col}' not found in {predictions_tsv}. Columns present: {list(df.columns)}. "
                f"If your predictions table uses different names, pass --pathogen-col/--human-col/--prob-col."
            )

    shortlist = df[df[prob_col] >= prob_threshold]
    print(f"{len(shortlist)} / {len(df)} predicted pairs above probability threshold {prob_threshold}")

    background = build_universe_from_curated_tables()
    bg_map = get_background_symbols(background)

    Path(output_dir).mkdir(parents=True, exist_ok=True)
    for pathogen_acc, group in shortlist.groupby(pathogen_col):
        foreground = group[human_col].tolist()
        prefix = str(Path(output_dir) / pathogen_acc.replace("|", "_"))
        print(f"\n=== {pathogen_acc}: {len(foreground)} predicted interactors ===")
        run_enrichment(foreground, background, prefix, bg_map=bg_map)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--foreground", help="text file, one human UniProt accession per line (single-query mode)")
    parser.add_argument("--background", help="text file, one human UniProt accession per line; defaults to auto-built full curated universe")
    parser.add_argument("--output-prefix", help="required in single-query mode, e.g. results/annotation/sars_cov2_orf3a")
    parser.add_argument("--predictions", help="TSV of predicted pairs (batch mode -- one enrichment run per pathogen protein)")
    parser.add_argument("--prob-threshold", type=float, default=0.7)
    parser.add_argument("--output-dir", default=str(ANNOTATION_DIR / "pathway_enrichment"), help="batch mode output directory")
    parser.add_argument("--pathogen-col", default="pathogen_uniprot")
    parser.add_argument("--human-col", default="human_uniprot")
    parser.add_argument("--prob-col", default="probability")
    args = parser.parse_args()

    if args.predictions:
        run_batch(args.predictions, args.prob_threshold, args.output_dir, args.pathogen_col, args.human_col, args.prob_col)
    elif args.foreground:
        if not args.output_prefix:
            parser.error("--output-prefix is required in single-query mode")
        foreground_acc = [l.strip() for l in Path(args.foreground).read_text().splitlines() if l.strip()]
        background_acc = (
            [l.strip() for l in Path(args.background).read_text().splitlines() if l.strip()]
            if args.background else build_universe_from_curated_tables()
        )
        run_enrichment(foreground_acc, background_acc, args.output_prefix)
    else:
        parser.error("Provide either --predictions (batch mode) or --foreground (single-query mode)")
