"""CLI (typer): entry point `python -m schabasch.cli ...` and the `schabasch` console_script."""
from __future__ import annotations

import json
from pathlib import Path

import typer

from . import candidate, config, db, dedup, features as _features, geo, hardfilters, judge, normalize, pipeline, slate, triage as _triage, users
from .sources import arbeitsagentur, jobspy_source

app = typer.Typer(add_completion=False, help="Schabaschkascuhen — a personal dream-job search pipeline")

# Multi-user: `schabasch --user bob <command>` runs the command against bob's overlay cfg + DB
# (config/users/bob.yaml → data/users/bob/…). None = not specified → the default user, except
# `tick`, which then loops ALL users sequentially (keeps the nightly plist a single command).
_USER: str | None = None


@app.callback()
def _global_opts(user: str = typer.Option(None, "--user",
                                          help="User key (config/users/<key>.yaml); omit = default user")):
    global _USER
    _USER = user


def _ctx():
    cfg = users.load(_USER)
    con = db.connect(cfg["paths"]["db"])
    return cfg, con


def _echo(obj) -> None:
    typer.echo(json.dumps(obj, ensure_ascii=False, indent=1, default=str))


@app.command("candidate")
def candidate_cmd(
    description: str = typer.Argument(None, help="Freeform description of the candidate"),
    cv_path: str = typer.Option(None, "--cv-path", help="Path to PDF/text CV"),
):
    """Extract structured CandidateProfile (skills, aspects) from description or CV file."""
    if not description and not cv_path:
        typer.echo("Provide a description argument or --cv-path", err=True)
        raise typer.Exit(1)
    cfg, con = _ctx()
    result = candidate.extract_candidate(cfg, con, description=description, cv_path=cv_path)
    _echo({
        "seniority": result.get("seniority"),
        "years_experience": result.get("years_experience"),
        "skills_count": len(result.get("skills") or []),
        "skills_preview": (result.get("skills") or [])[:8],
        "target_roles": result.get("target_roles"),
        "domains": result.get("domains"),
        "doc_hash": result.get("doc_hash"),
        "full_doc_chars": len((result.get("aspect_texts") or {}).get("full_doc", "")),
    })


@app.command("import-spike")
def import_spike():
    """One-off import of the spike pool (indeed/linkedin/arbeitsagentur)."""
    cfg, con = _ctx()
    _echo(pipeline.import_spike_data(cfg, con))


@app.command("import-career-source")
def import_career_source(
    json_path: str = typer.Option(..., "--json", help="Path to career-source export-profile --schabasch JSON"),
):
    """Import a career-source export-profile as the candidate profile (KG-first, no LLM).

    Bypasses the LLM intake: career-source already has structured canonical data,
    so we import it directly. aspect_texts are computed by the same code path
    used for LLM-extracted profiles, so downstream embedding/matching is identical.
    """
    import json as _json
    from pathlib import Path as _Path
    p = _Path(json_path)
    if not p.exists():
        typer.echo(f"File not found: {json_path}", err=True)
        raise typer.Exit(1)
    profile = _json.loads(p.read_text(encoding="utf-8"))
    cfg, con = _ctx()
    result = candidate.import_profile(con, profile, source=str(p))
    _echo({
        "imported": True,
        "seniority": result.get("seniority"),
        "years_experience": result.get("years_experience"),
        "skills_count": len(result.get("skills") or []),
        "skills_preview": (result.get("skills") or [])[:8],
        "target_roles": result.get("target_roles"),
        "domains": result.get("domains"),
        "languages": result.get("languages"),
        "doc_hash": result.get("doc_hash"),
        "full_doc_chars": len((result.get("aspect_texts") or {}).get("full_doc", "")),
    })


@app.command("score-jd")
def score_jd(
    jd_path: str = typer.Argument(..., help="JD text file path"),
    title: str = typer.Option(None, "--title", help="Override JD title"),
    company: str = typer.Option(None, "--company", help="Override company name"),
):
    """Score a single JD against the imported candidate profile.

    Computes the production fit_score directly: HyRE (LLM ideal-résumé cosine via
    qwen3:8b + bge-m3) blended with bge-m3 sparse-lexical, using the same weights
    the nightly pipeline uses. This is the signal measured at 80.3% pairwise
    accuracy on real user labels — NOT the old match_score (38.3%, anti-correlated).

    Requires a candidate profile (import-career-source) + ollama running.
    """
    from pathlib import Path as _Path
    from . import db as _db, features as _features
    from .llm import OllamaClient as _OllamaClient
    p = _Path(jd_path)
    if not p.exists():
        typer.echo(f"File not found: {jd_path}", err=True)
        raise typer.Exit(1)
    jd_text = p.read_text(encoding="utf-8")
    jd_title = title or jd_text.splitlines()[0][:100]
    cfg, con = _ctx()
    prof = candidate.load_candidate(con)
    if not prof:
        typer.echo("No candidate profile. Run: schabasch import-career-source --json <profile.json>", err=True)
        raise typer.Exit(1)
    # Insert JD as a vacancy (or update if same URL)
    vid = _db.upsert_vacancy(con, {
        "source": "manual-jd", "url": f"file://{p.resolve()}",
        "title": jd_title, "company": company, "description": jd_text,
    })
    # Step 1: extract_features (bge-m3 dense + sparse + sim_* signals)
    _features.extract_features(cfg, con)
    feat = _features.feature_row(con, vid) or {}
    # Step 2: Compute HyRE directly (LLM ideal-résumé → bge-m3 cosine)
    # This bypasses the batch pipeline (triage→normalize→judge→rerank) which is
    # designed for hundreds of vacancies and would process ALL described jobs.
    f_cfg = cfg.get("features", {})
    fit_w = f_cfg.get("fit_weights", {"hyre": 0.7, "sparse": 0.3})
    cv = candidate.candidate_doc(con)
    model = _features._load_model(f_cfg.get("model", "BAAI/bge-m3"))
    cv_vec = _features._encode_batch(model, [cv])["dense_vecs"][0]
    llm_cfg = cfg.get("llm", {})
    qwen = _OllamaClient(model=llm_cfg.get("judge_model", "qwen3:8b"),
                         num_ctx=int(llm_cfg.get("num_ctx", 8192)), temperature=0)
    ch = _features._content_hash(jd_title, jd_text)
    ivec = _features._hyre_ideal_vec(con, content_hash=ch, jd_text=f"{jd_title}\n{jd_text}",
                                     model=model, client=qwen)
    fit_hyre = _features._cosine01(cv_vec, ivec) if ivec is not None else None
    # Step 3: sparse-lexical score
    sparse_raw = feat.get("bgem3_sparse")
    if sparse_raw is None:
        sp = _features.bgem3_sparse_scores(model, cv, [f"{jd_title}\n{jd_text}"])
        sparse_raw = float(sp[0]) if sp else None
    sparse_norm = (min(1.0, float(sparse_raw) / _features._SPARSE_NORM_SCALE)
                   if sparse_raw is not None else None)
    # Step 4: blend into production fit_score
    fit_score = _features._blend_fit(
        xenc_full=None, llm_cov=None,
        fit_hyre=fit_hyre, sparse_norm=sparse_norm, weights=fit_w,
    ) if (fit_hyre is not None or sparse_norm is not None) else None
    _echo({
        "vacancy_id": vid,
        "title": jd_title,
        "fit_score": fit_score,
        "fit_hyre": fit_hyre,
        "sparse_norm": sparse_norm,
        "fit_weights": fit_w,
        "match_score_raw": feat.get("match_score"),
        "sim_skills_requirements": feat.get("sim_skills_requirements"),
        "sim_fullcv_fulljd": feat.get("sim_fullcv_fulljd"),
        "cov_musthave_maxsim": feat.get("cov_musthave_maxsim"),
        "n_musthave_missing": feat.get("n_musthave_missing"),
        "seniority_gap": feat.get("seniority_gap"),
        "candidate_seniority": prof.get("seniority"),
        "candidate_skills_count": len(prof.get("skills") or []),
        "note": ("fit_score = production HyRE+sparse blend (80.3% pairwise accuracy). "
                 "match_score_raw is the OLD signal (38.3%, anti-correlated — do NOT use)."),
    })


@app.command()
def tick(german: bool = typer.Option(False, "--german"),
         budget: int = typer.Option(None, "--budget"),
         tertiary: bool = typer.Option(False, "--tertiary")):
    """Full nightly run (canary→scrape→details→geo→hard→normalize→judge→slate).
    No --user → every configured user, sequentially (one model-heavy tick at a time)."""
    keys = users.list_users() if _USER is None else [_USER]
    for key in keys:
        cfg = users.load(key)
        con = db.connect(cfg["paths"]["db"])
        if len(keys) > 1:
            typer.echo(f"═══ tick [user: {key}] ═══")
        pipeline.nightly_tick(cfg, con, german_queries=german, budget=budget, tertiary=tertiary)


@app.command()
def scrape(german: bool = typer.Option(False, "--german")):
    """Scrape Indeed/LinkedIn + Arbeitsagentur search."""
    cfg, con = _ctx()
    q = cfg["search"].get("queries_de" if german else "queries_en")
    _echo({"jobspy": jobspy_source.scrape(cfg, con, queries=q),
           "arbeitsagentur": arbeitsagentur.search(cfg, con, queries=q)})


@app.command()
def details():
    """Fetch full Arbeitsagentur descriptions (v3 jobdetails)."""
    cfg, con = _ctx()
    _echo({"described": arbeitsagentur.fetch_details(cfg, con)})


@app.command()
def tertiary():
    """Tertiary fetchers (Should): Arbeitnow API + GermanTechJobs RSS, region filter."""
    cfg, con = _ctx()
    from .sources import tertiary as t
    _echo({"arbeitnow": t.fetch_arbeitnow(cfg, con),
           "germantechjobs": t.fetch_germantechjobs(cfg, con)})


@app.command()
def prefilter():
    """Geocoded coarse geo-filter."""
    cfg, con = _ctx()
    _echo(geo.prefilter(cfg, con))


@app.command("hard")
def hard():
    """Hard filters (hidden German, Zeitarbeit) before the LLM."""
    cfg, con = _ctx()
    _echo(hardfilters.apply_hard_filters(cfg, con))


@app.command("dedup")
def dedup_cmd(threshold: int = typer.Option(88, "--threshold")):
    """Fuzzy cross-board deduplication (RapidFuzz, logged-not-merged)."""
    cfg, con = _ctx()
    _echo(dedup.dedup_fuzzy(cfg, con, threshold=threshold))


@app.command("normalize")
def normalize_(budget: int = typer.Option(None, "--budget")):
    """Normalize DESCRIBED → cards (qwen3:8b)."""
    cfg, con = _ctx()
    _echo(normalize.normalize_pending(cfg, con, budget=budget))


@app.command("judge")
def judge_():
    """Judge scoring of the cards."""
    cfg, con = _ctx()
    _echo(judge.judge_pending(cfg, con))


@app.command("slate")
def slate_cmd(date: str = typer.Option(None, "--date"),
              rebuild: bool = typer.Option(False, "--rebuild",
                                           help="Drop today's saved slate and rebuild (apply de-dup now).")):
    """Build the slate (8 exploit + 2 explore) and print the cards."""
    from datetime import date as _date
    cfg, con = _ctx()
    d = date or _date.today().isoformat()
    s = slate.build_slate(cfg, con, d, rebuild=rebuild)
    _echo({"slate_date": d, "n": len(s),
           "cards": [{"rank": c["rank"], "slot": c["slot_type"], "score": c["score"],
                      "title": c["title"], "company": c["company"], "why": c["why"]} for c in s]})


@app.command()
def render(date: str = typer.Option(None, "--date"), out: str = typer.Option(None, "--out")):
    """Render today's slate to an HTML file (default data/slates/<date>.html)."""
    from datetime import date as _date
    cfg, con = _ctx()
    d = date or _date.today().isoformat()
    s = slate.build_slate(cfg, con, d)
    html = slate.render_html(s, d, user=_USER or "default")
    out_path = Path(out) if out else Path(cfg["paths"]["slate_dir"]) / f"{d}.html"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")
    typer.echo(str(out_path))


@app.command()
def canary():
    """Source canaries (min-row assertion)."""
    cfg, con = _ctx()
    _echo(jobspy_source.canary(cfg, con))


@app.command()
def serve(dry: bool = typer.Option(False, "--dry",
                                   help="Testing mode: log feedback instead of writing it (golden labels untouched)."),
          no_fetch: bool = typer.Option(False, "--no-fetch",
                                        help="Skip the retrain+fetch on startup (fast boot; use the existing slate)."),
          quiet: bool = typer.Option(False, "--quiet",
                                     help="Mute the rich startup/per-stage progress logging."),
          refetch: bool = typer.Option(False, "--refetch",
                                       help="Force a fresh fetch even if one ran within serve.refetch_after_hours.")):
    """Start the local feedback page (uvicorn). On start it retrains + fetches (with rich console
    progress) UNLESS a fetch ran within serve.refetch_after_hours (12h) — then the recent slate stands.
    --dry = don't persist feedback; --no-fetch = never fetch; --refetch = force; --quiet = mute logging."""
    cfg, _ = _ctx()
    from . import feedback_app
    feedback_app.serve(cfg, dry=dry, fetch_on_start=not no_fetch, quiet=quiet, refetch=refetch)


@app.command()
def enrich():
    """Enrich today's slate cards (clean re-parse + pros/cons + company review). Loads the
    bge-reranker — run foreground/supervised (model-heavy). Was previously only run inside a full tick."""
    from datetime import date
    from . import enrichment
    cfg, con = _ctx()
    today = date.today().isoformat()
    slate.build_slate(cfg, con, today)   # ensure slate_entry exists for today (enrich reads it)
    _echo(enrichment.enrich_slate(cfg, con, slate_date=today))


@app.command("rerank")
def rerank_cmd(top_k: int = typer.Option(None, "--top-k", help="Max SCORED vacancies to rerank")):
    """Cross-encoder re-rank top-K SCORED vacancies (bge-reranker-v2-m3, requires FlagEmbedding)."""
    cfg, con = _ctx()
    _echo(_features.rerank_scored(cfg, con, top_k=top_k))


@app.command("export-golden")
def export_golden(out: str = typer.Option(None, "--out")):
    """Export the golden dataset to CSV."""
    cfg, con = _ctx()
    out_path = Path(out) if out else Path(cfg["paths"]["golden_csv"])
    n = db.export_golden_csv(con, out_path)
    typer.echo(f"{n} rows -> {out_path}")


@app.command()
def funnel():
    """Show the latest funnel log + canaries + statuses."""
    cfg, con = _ctx()
    rows = con.execute(
        "SELECT run_at, stage, source, count, detail FROM funnel_log ORDER BY id DESC LIMIT 25"
    ).fetchall()
    canaries = con.execute(
        "SELECT run_at, source, verdict, rows FROM canary_log ORDER BY id DESC LIMIT 8"
    ).fetchall()
    status = dict(con.execute("SELECT status, COUNT(*) FROM vacancy GROUP BY status").fetchall())
    _echo({"funnel": [dict(r) for r in rows], "canaries": [dict(r) for r in canaries],
           "status_counts": status})


@app.command()
def cv(folds: int = typer.Option(5, "--folds"), runs: int = typer.Option(3, "--runs")):
    """5-fold CV agreement judge↔labels (gate ≥75% and > majority+10pp). See calibration.py."""
    from . import calibration
    cfg, con = _ctx()
    _echo(calibration.cross_validate(cfg, con, folds=folds, runs=runs))


@app.command()
def gaps():
    """Which skills are regularly missing for the jobs you WANT (😎/👸✨🧚/applied) — the gaps report."""
    from . import gaps as _gaps
    cfg, con = _ctx()
    rep = _gaps.gap_report(cfg, con)
    _echo({"n_wanted": rep["n_wanted"], "n_jobs_with_reqs": rep["n_jobs_with_reqs"],
           "reliable": rep["reliable"], "top_gaps": rep["rows"][:15]})


@app.command("features")
def features_cmd(limit: int = typer.Option(None, "--limit", help="Max vacancies to embed")):
    """Embed DESCRIBED vacancies with bge-m3 and compute aspect-pair features."""
    cfg, con = _ctx()
    _echo(_features.extract_features(cfg, con, limit=limit))


@app.command("triage")
def triage_cmd(limit: int = typer.Option(None, "--limit", help="Max vacancies to score")):
    """Score DESCRIBED vacancies → bucket (must/should/could/drop) via ML gate or match_score."""
    cfg, con = _ctx()
    _echo(_triage.triage_pending(cfg, con, limit=limit))


@app.command("triage-train")
def triage_train_cmd(force: bool = typer.Option(False, "--force", help="Retrain even if labels unchanged")):
    """Train LightGBM triage gate on labeled+featured vacancies."""
    cfg, con = _ctx()
    _echo(_triage.train(cfg, con, force=force))


@app.command("triage-eval")
def triage_eval_cmd():
    """Temporal holdout evaluation of the triage gate (train on oldest 80%, test on newest 20%)."""
    cfg, con = _ctx()
    _echo(_triage.evaluate(cfg, con))


@app.command("discover")
def discover_cmd(max_results: int = typer.Option(20, "--max-results", help="Max postings to discover")):
    """Run ReAct agent to find jobs beyond fixed boards (requires kl_agent_builder + ollama)."""
    try:
        from .sources import agent_discovery
    except ImportError as e:
        typer.echo(f"agent_discovery not available: {e}", err=True)
        raise typer.Exit(1)
    cfg, con = _ctx()
    _echo(agent_discovery.scrape(cfg, con, max_results=max_results))


@app.command("investigate")
def investigate_cmd(
    date: str = typer.Option(None, "--date"),
    top_n: int = typer.Option(5, "--top-n", help="Number of top vacancies to investigate"),
):
    """Deep-dive top-N SCORED vacancies via ReAct agent (requires kl_agent_builder + ollama)."""
    from datetime import date as _date
    try:
        from . import investigate
    except ImportError as e:
        typer.echo(f"investigate not available: {e}", err=True)
        raise typer.Exit(1)
    cfg, con = _ctx()
    d = date or _date.today().isoformat()
    _echo(investigate.investigate_top(cfg, con, slate_date=d, top_n=top_n))


if __name__ == "__main__":
    app()
