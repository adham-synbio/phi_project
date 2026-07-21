"""
scripts/mechanistic_hypothesis_elm.py

Addresses DARPA's requirement (item 4 of the topic description): "generate
ranked mechanistic hypotheses about infection pathways through automated
analysis." A probability score alone ("0.83 likely interaction") is not a
mechanistic hypothesis. This module adds a second, complementary layer on
top of the existing ML predictions: for each predicted pathogen-human pair,
check whether the pathogen protein carries a known short linear motif (ELM)
that matches a domain on the human partner. Where a match exists, output a
named, citable mechanism ("predicted via mimicry of the LIG_SH3_1 motif,
targeting SH3-domain signaling"). Where no match exists, the ML prediction
still stands on its own -- absence of a known motif does NOT mean the
interaction is wrong, only that it is mechanistically uncharacterized. That
distinction is preserved explicitly in the output, not silently dropped.

DESIGN NOTE (why this is a second layer, not a replacement): bare ELM regex
patterns are short and degenerate (often 3-6 residues) and match by chance
very frequently in any protein sequence. Using ELM hits alone as a
classifier would carry a high false-positive rate. Precedent from the
disordered-protein paper read earlier in this project: of already-known,
curated interactions, only ~11.6% were explainable through a characterized
ELM/domain-motif pairing -- so this module is scoped honestly as a
precision/interpretability layer for a subset of predictions, not a
recall mechanism.

PIPELINE POSITION:
  ML model (embeddings) -> ranked interaction probability   [existing]
                                    |
                    For each pair above a probability threshold:
                                    |
        run_elm_check(pathogen_uniprot_acc, human_uniprot_acc)
                                    |
              -> named mechanism string, if a match is found
              -> None, if not (prediction stands without a mechanism label)

DEPENDENCIES:
  pip install gget --break-system-packages
  (gget.elm calls out to the ELM database; requires network access)

USAGE (single pair, ad hoc):
  python mechanistic_hypothesis_elm.py --pathogen P0DTC1 --human P62258

USAGE (batch, over a predictions table):
  python mechanistic_hypothesis_elm.py \
      --predictions results/predictions/sars_cov2_predictions.tsv \
      --prob-threshold 0.7 \
      --out results/annotation/sars_cov2_mechanistic_hypotheses.tsv

  predictions table must have columns: pathogen_uniprot, human_uniprot, probability
"""

import argparse
import json
import sys
import time
from functools import lru_cache

import pandas as pd

try:
    import gget
except ImportError:
    print("gget is not installed. Run: pip install gget --break-system-packages", file=sys.stderr)
    raise


def ensure_elm_database_ready():
    """
    gget's ELM database files must be downloaded once before gget.elm()
    will work at all -- without this, every single call fails with
    "Some or all ELM database files are missing." This is a one-time,
    idempotent setup step (safe to call on every run; it's a no-op once
    already downloaded), so it's run automatically here rather than left
    as a manual step the caller has to know about and remember.
    """
    try:
        gget.setup("elm")
        print("gget ELM database ready.")
    except Exception as e:  # noqa: BLE001 -- don't let a setup hiccup silently proceed into 100% lookup failures
        print(f"WARNING: gget.setup('elm') raised {e}. If every pair below fails with "
              f"'ELM database files are missing', this setup step didn't complete -- "
              f"try running gget.setup('elm') manually in a separate cell first.")


@lru_cache(maxsize=None)
def _get_elm_hits_for_pathogen(pathogen_acc: str, retries: int = 2, sleep_sec: float = 1.0):
    """
    Cached wrapper around gget.elm() for the PATHOGEN side only. This is
    the fix for a real performance bug: gget.elm() does an expensive
    DIAMOND ortholog alignment plus regex motif search per call (1-17
    seconds observed), and the pathogen protein repeats across every one
    of its ~50 shortlisted human partners. Without caching, a batch of
    670 pairs across ~15 distinct pathogen proteins was recomputing the
    identical pathogen-side lookup ~50 times each -- the same DIAMOND/
    ORTHO/REGEX log block repeating over and over, and turning a ~2-minute
    job into the better part of an hour. With lru_cache keyed on
    pathogen_acc, each distinct pathogen protein is looked up exactly
    once no matter how many human partners it's checked against.

    Returns (status, regex_hits_or_None, homology_hits_or_None, error_or_None)
    rather than raising, so a genuine lookup failure for one pathogen
    doesn't need special-casing by every caller.
    """
    last_err = None
    for attempt in range(retries + 1):
        try:
            regex_hits, homology_hits = gget.elm(pathogen_acc, uniprot=True)
            return "ok", regex_hits, homology_hits, None
        except Exception as e:  # noqa: BLE001 -- network/lookup failures are expected and retried
            last_err = e
            if attempt < retries:
                time.sleep(sleep_sec)
                continue
            return "lookup_failed", None, None, str(last_err)


def run_elm_check(pathogen_acc: str, human_acc: str, retries: int = 2, sleep_sec: float = 1.0):
    """
    Query the ELM database for short linear motifs on the pathogen protein,
    then check whether the human partner has a Pfam domain known to bind
    that motif class. Returns a dict describing the match (or lack of one),
    never raises on a clean "no motif found" result -- only on a genuine
    lookup failure, which is retried.

    NOTE: gget.elm's domain-side matching is approximate (motif class ->
    typical binding domain family, e.g. LIG_SH3* -> SH3 domain-containing
    proteins) rather than a residue-level docking prediction. This module
    reports it as a hypothesis to investigate, not a proven mechanism --
    the output wording says "predicted via" and "candidate mechanism",
    never "confirmed."
    """
    status, regex_hits, homology_hits, err = _get_elm_hits_for_pathogen(pathogen_acc, retries, sleep_sec)

    if status == "lookup_failed":
        return {
            "pathogen_uniprot": pathogen_acc,
            "human_uniprot": human_acc,
            "status": "lookup_failed",
            "error": err,
            "mechanism": None,
        }

    if regex_hits is None:
        regex_hits = pd.DataFrame()
    if homology_hits is None:
        homology_hits = pd.DataFrame()

    n_total_hits = len(regex_hits) + len(homology_hits)
    if n_total_hits == 0:
        return {
            "pathogen_uniprot": pathogen_acc,
            "human_uniprot": human_acc,
            "status": "no_motif_found",
            "mechanism": None,
        }

    # Check each candidate motif (from BOTH the direct regex search and the
    # ortholog-based homology search -- an earlier version of this function
    # only used regex_hits, silently discarding homology_hits even though
    # gget.elm() computes it and it is the more sensitive of the two
    # searches) against the human partner's real Pfam domain IDs.
    #
    # NOTE, second revision: an earlier version of this function re-derived
    # the ELM-identifier -> Pfam-domain mapping from a separate reference
    # file (elm_interaction_domains.tsv), joined by ELMIdentifier. That was
    # unnecessary and less precise -- gget.elm() already returns the exact,
    # per-instance-resolved domain directly on each hit row
    # (InteractionDomainId/Description/Name columns), confirmed by
    # inspecting real output. Reading it straight off the row is both
    # simpler and more accurate: the separate-file join matched by ELM
    # CLASS (which can map to multiple domains), while the per-row value is
    # the specific domain gget itself resolved for that exact instance.
    human_pfam_ids = _get_human_pfam_ids(human_acc)

    matches = []
    for source, hits_df in (("regex", regex_hits), ("homology", homology_hits)):
        for _, hit in hits_df.iterrows():
            elm_identifier = hit.get("ELMIdentifier", "unknown_motif")
            pfam_id = hit.get("InteractionDomainId")
            if pfam_id and pfam_id in human_pfam_ids:
                matches.append({
                    "elm_identifier": elm_identifier,
                    "source": source,
                    "pfam_id": pfam_id,
                    "domain_description": hit.get("InteractionDomainDescription", ""),
                    "domain_name": hit.get("InteractionDomainName", ""),
                })

    if not matches:
        return {
            "pathogen_uniprot": pathogen_acc,
            "human_uniprot": human_acc,
            "status": "motif_found_no_domain_match",
            "n_motif_hits": n_total_hits,
            "mechanism": None,
        }

    # Report the single strongest (first) match as the headline mechanism,
    # keep all matches in case the caller wants the full list.
    best = matches[0]
    mechanism_str = (
        f"Candidate mechanism: predicted via mimicry of the {best['elm_identifier']} "
        f"motif ({best['source']} match), targeting the {best['domain_description']} "
        f"domain ({best['domain_name']}, {best['pfam_id']})."
    )

    return {
        "pathogen_uniprot": pathogen_acc,
        "human_uniprot": human_acc,
        "status": "mechanism_hypothesis_found",
        "mechanism": mechanism_str,
        "all_matches": matches,
    }


@lru_cache(maxsize=None)
def _get_human_pfam_ids(human_acc: str):
    """
    Pulls Pfam domain ACCESSION IDs (e.g. "PF00018", not the family short
    name) for the human protein via UniProt REST. Switched from collecting
    EntryName strings to collecting the actual Pfam ID specifically to
    match against elm_interaction_domains.tsv's "Interaction Domain Id"
    column, which is keyed on Pfam ID -- exact-ID matching replaces the
    earlier fuzzy substring matching on domain family names.
    """
    import requests

    url = f"https://rest.uniprot.org/uniprotkb/{human_acc}.json"
    try:
        resp = requests.get(url, timeout=10)
        resp.raise_for_status()
        data = resp.json()
    except Exception:
        return set()

    pfam_ids = set()
    for xref in data.get("uniProtKBCrossReferences", []):
        if xref.get("database") == "Pfam" and xref.get("id"):
            pfam_ids.add(xref["id"])
    return pfam_ids


def run_batch(predictions_tsv: str, prob_threshold: float, out_tsv: str):
    df = pd.read_csv(predictions_tsv, sep="\t")
    required_cols = {"pathogen_uniprot", "human_uniprot", "probability"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"predictions table missing required columns: {missing}")

    shortlist = df[df["probability"] >= prob_threshold].copy()
    print(f"{len(shortlist)} / {len(df)} predicted pairs above probability threshold {prob_threshold}")

    results = []
    for pos, (i, row) in enumerate(shortlist.iterrows(), start=1):
        res = run_elm_check(row["pathogen_uniprot"], row["human_uniprot"])
        res["probability"] = row["probability"]
        results.append(res)
        if pos % 25 == 0:
            print(f"  ... {pos}/{len(shortlist)} pairs checked")

    out_df = pd.DataFrame(results)
    out_df = out_df.sort_values(
        by=["status", "probability"],
        ascending=[True, False],
        key=lambda col: col.map({"mechanism_hypothesis_found": 0}).fillna(1) if col.name == "status" else col,
    )
    out_df.to_csv(out_tsv, sep="\t", index=False)

    n_with_mechanism = (out_df["status"] == "mechanism_hypothesis_found").sum()
    print(f"\n{n_with_mechanism} / {len(out_df)} shortlisted pairs got a named mechanistic hypothesis.")
    print(f"Wrote -> {out_tsv}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pathogen", help="single pathogen UniProt accession")
    parser.add_argument("--human", help="single human UniProt accession")
    parser.add_argument("--predictions", help="TSV of predicted pairs (batch mode)")
    parser.add_argument("--prob-threshold", type=float, default=0.7)
    parser.add_argument("--out", default="results/annotation/mechanistic_hypotheses.tsv")
    args = parser.parse_args()

    ensure_elm_database_ready()

    if args.predictions:
        run_batch(args.predictions, args.prob_threshold, args.out)
    elif args.pathogen and args.human:
        result = run_elm_check(args.pathogen, args.human)
        print(json.dumps(result, indent=2, default=str))
    else:
        parser.error("Provide either --predictions (batch mode) or both --pathogen and --human (single pair mode)")
