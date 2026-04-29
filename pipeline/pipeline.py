"""Multi-Agent Pipeline Orchestrator — v5.0

Architecture:
  - BiasAgent       : self-consistency sampling + bias_spans with char offsets
  - EvidenceAgent   : knowledge-augmented extraction + structured schema
  - FramingAgent    : structured framing_type + ideological lean output
  - AgentDebate     : conflict resolution between agents
  - ConsensusEngine : debate-integrated aggregation with span-aware scoring
"""
import sys
from pathlib import Path
from typing import Dict, Any, Optional
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.path.insert(0, str(Path(__file__).parent.parent))

from pipeline.agents.preprocessing_agent        import PreprocessingAgent
from pipeline.shared.evidence_store             import EvidenceStore
from pipeline.retrieval.knowledge_retriever     import KnowledgeRetriever
from pipeline.agents.scoring_agent              import ScoringAgent
from pipeline.agents.neutral_rewrite_agent      import NeutralRewriteAgent
from pipeline.agents.verifier_agent             import VerifierAgent
from pipeline.agents.quality_verification_agent import QualityVerificationAgent

from pipeline.agents.bias_agent     import BiasAgent
from pipeline.agents.evidence_agent import EvidenceAgent
from pipeline.agents.framing_agent  import FramingAgent

from pipeline.debate.agent_debate        import AgentDebate
from pipeline.consensus.consensus_engine import ConsensusEngine

from utils.common import setup_logger, save_json, append_jsonl, Timer, get_timestamp, create_filename
from utils.provenance import collect_provenance, compact_provenance
import config

PIPELINE_VERSION          = "v5.0"
TOTAL_PIPELINE_STEPS      = 11
REWRITE_BIAS_THRESHOLD    = 0.50  # raised: scores below 0.50 = uncertain, not worth rewriting
REWRITE_QUALITY_THRESHOLD = 0.70   # Upgrade 6: retry if quality below this
ENABLE_REWRITE_RETRY      = True   # Upgrade 6: set False to disable retry loop


class BiasDetectionPipeline:
    """
    Main pipeline v3.0 — 9 agents + debate module.

    Flow:
      [1]  Preprocessing
      [2]  Knowledge Retrieval  (retrieve bias definitions before reasoning)
      [3]  ┌─ Bias Detection ──────────────────────────────────┐
            │  Evidence Extraction   (parallel, independent)  │  ALL THREE
            │  Framing Analysis      (parallel, independent)  │  PARALLEL
            └─────────────────────────────────────────────────┘
               All three reasoning agents run in parallel → strengthens multi-agent claim
      [6]  Scoring
      [7]  Agent Debate  ─┐
      [8]  Consensus      ─┘  (weighted vote + argument quality)
      [9]  Verifier Agent    (3-part post-consensus logic check)
      [10] Neutral Rewrite  → Quality Verification retry loop
      [11] Quality Verification (final accepted rewrite)
    """

    def __init__(self, save_outputs: bool = True, save_intermediate: bool = True,
                 log_dir: Optional[Path] = None,
                 split_file: Optional[Path] = None):
        """Construct the multi-agent bias detection pipeline.

        Args:
            save_outputs, save_intermediate, log_dir: as before.
            split_file: optional canonical benchmark split JSONL. When
                provided, its MD5 is embedded in every per-article result as
                ``_provenance.split_md5`` so downstream paired comparisons
                can assert matching provenance.
        """
        self.save_outputs      = save_outputs
        self.save_intermediate = save_intermediate
        self.split_file        = Path(split_file) if split_file else None

        log_file    = (log_dir or config.LOGS_DIR) / f"pipeline_{get_timestamp()}.log"
        self.logger = setup_logger("Pipeline", log_file, level=config.LOGGING_CONFIG["level"])

        self.logger.info("=" * 80)
        self.logger.info("INITIALIZING MULTI-AGENT BIAS DETECTION PIPELINE v5.0")
        self.logger.info("Upgraded: BiasAgent + EvidenceAgent + FramingAgent + AgentDebate + ConsensusEngine")
        self.logger.info("=" * 80)

        # Gather run-provenance once; embed a compact version per record and
        # the full version into the pipeline log. Collection is best-effort —
        # a missing model / git / file never prevents the pipeline from
        # running, it just records ``None`` for the affected field.
        try:
            lexicon_paths = [
                config.PROJECT_ROOT / "knowledge" / "bias_definitions.json",
                config.PROJECT_ROOT / "knowledge" / "bias_lexicon.json",
                config.PROJECT_ROOT / "knowledge" / "bias_examples.json",
                config.PROJECT_ROOT / "knowledge" / "residual_bias_lexicon.json",
                config.PROJECT_ROOT / "knowledge" / "protected_terms.json",
            ]
            lc_cfg_prov = getattr(config, "LEARNED_CONSENSUS_CONFIG", {}) or {}
            lc_model_prov = (
                lc_cfg_prov.get("model_path")
                if lc_cfg_prov.get("enabled")
                else None
            )
            self.provenance = collect_provenance(
                pipeline_version=PIPELINE_VERSION,
                split_file=self.split_file,
                models=config.MODELS,
                lexicon_paths=lexicon_paths,
                project_root=config.PROJECT_ROOT,
                learned_consensus_model=lc_model_prov,
            )
            self._provenance_compact = compact_provenance(self.provenance)
            self.logger.info(
                f"Provenance: git={self.provenance.get('git_sha')} "
                f"split_md5={self.provenance.get('split_md5')} "
                f"config_md5={self.provenance.get('config_md5')}"
            )
        except Exception as e:                           # noqa: BLE001 — best-effort
            self.logger.warning(f"Provenance collection failed ({e}); skipping.")
            self.provenance          = {"pipeline_version": PIPELINE_VERSION}
            self._provenance_compact = {"pipeline_version": PIPELINE_VERSION}

        self._initialize_agents()

        self.stats = {
            "total_processed":      0,
            "verifier_accepted":    0,
            "verifier_overridden":  0,
            "biased_detected":      0,
            "neutral_detected":     0,
            "uncertain_detected":   0,
            "rewrites_created":     0,
            "rewrites_skipped":     0,
            "rule_based_decisions": 0,
            "debate_invoked":       0,
            "cache_hits":           0,
            "errors":               0,
        }

        self.logger.info(f"Pipeline {PIPELINE_VERSION} initialized — EvidenceStore + KnowledgeRetriever + 10 agents + debate + verifier")

    def _initialize_agents(self):
        models    = config.MODELS
        host      = config.OLLAMA_HOST
        cache     = config.PERFORMANCE_CONFIG.get("cache_dir")
        use_cache = config.PERFORMANCE_CONFIG.get("enable_caching", True)

        kwargs = dict(ollama_host=host, logger=self.logger,
                      cache_dir=cache, enable_cache=use_cache)

        self.preprocessing        = PreprocessingAgent(model=models["preprocessing"],            **kwargs)
        self.knowledge_retriever  = KnowledgeRetriever()   # no model needed — pure retrieval
        self.bias_agent           = BiasAgent(model=models["bias_detection"],                    **kwargs)
        self.evidence_agent       = EvidenceAgent(model=models["evidence_extraction"],           **kwargs)
        self.framing_agent        = FramingAgent(model=models["framing_analysis"],               **kwargs)
        self.scoring              = ScoringAgent(model=models["scoring"],                        **kwargs)
        self.neutral_rewrite      = NeutralRewriteAgent(model=models["neutral_rewrite"],         **kwargs)
        self.quality_verification = QualityVerificationAgent(model=models["quality_verification"], **kwargs)
        self.verifier             = VerifierAgent(model=models["consensus"],                      **kwargs)
        # VerifierAgent uses the same model as consensus (strongest available)

        self.debate_module    = AgentDebate(model=models["consensus"], ollama_host=host, logger=self.logger)

        # Learned-consensus gate — opt-in via ``LEARNED_CONSENSUS_CONFIG``
        # in config.py (env var ``MAPBD_LEARNED_CONSENSUS=1``). When active,
        # a calibrated logistic-regression classifier replaces the hand-tuned
        # strong-biased fast-path and debate-routing band. Tier-A/B veto and
        # single-agent short-circuit remain unchanged.
        lc_config   = getattr(config, "LEARNED_CONSENSUS_CONFIG", {}) or {}
        lc_instance = None
        if lc_config.get("enabled"):
            try:
                from pipeline.consensus.learned_consensus import LearnedConsensus
                lc_instance = LearnedConsensus.load(
                    lc_config["model_path"], logger=self.logger
                )
            except Exception as e:                          # noqa: BLE001
                self.logger.error(
                    f"Learned consensus requested but model load failed: {e}. "
                    f"Falling back to hand-tuned rules."
                )
                lc_instance = None

        self.consensus_engine = ConsensusEngine(
            debate=self.debate_module,
            learned=lc_instance,
            logger=self.logger,
        )

    def _run_parallel(self, tasks: Dict[str, tuple]) -> Dict[str, Any]:
        results = {}
        with ThreadPoolExecutor(max_workers=len(tasks)) as executor:
            future_to_key = {
                executor.submit(fn, input_data): key
                for key, (fn, input_data) in tasks.items()
            }
            for future in as_completed(future_to_key):
                key = future_to_key[future]
                try:
                    results[key] = future.result()
                except Exception as e:
                    self.logger.error(f"Parallel agent '{key}' raised: {e}")
                    raise
        return results

    def process_article(
        self,
        article: Dict[str, Any],
        skip_rewrite: bool = False,
        # ── Ablation flags (BENCHMARK_PLAN.md C1) ─────────────────────────────
        # Each flag replaces the corresponding step's output with a neutral
        # default so downstream agents still get the fields they expect.
        # `single_agent` is the most restrictive: BiasAgent only, no debate,
        # no verifier, no knowledge retrieval, no evidence, no framing.
        skip_retrieval: bool = False,
        skip_evidence:  bool = False,
        skip_framing:   bool = False,
        skip_debate:    bool = False,
        skip_verifier:  bool = False,
        single_agent:   bool = False,
    ) -> Dict[str, Any]:
        article_id = article.get("article_id", f"article_{get_timestamp()}")

        # `single_agent` implies all other skips
        if single_agent:
            skip_retrieval = skip_evidence = skip_framing = True
            skip_debate = skip_verifier = True
            skip_rewrite = True

        ablation_cfg = {
            "skip_rewrite":   skip_rewrite,
            "skip_retrieval": skip_retrieval,
            "skip_evidence":  skip_evidence,
            "skip_framing":   skip_framing,
            "skip_debate":    skip_debate,
            "skip_verifier":  skip_verifier,
            "single_agent":   single_agent,
        }

        self.logger.info("=" * 80)
        self.logger.info(f"PROCESSING ARTICLE: {article_id}")
        if any(v for k, v in ablation_cfg.items() if k != "skip_rewrite"):
            self.logger.info(
                f"  ABLATION CONFIG: "
                + ", ".join(k for k, v in ablation_cfg.items() if v)
            )
        self.logger.info("=" * 80)

        results = {
            "article_id":       article_id,
            "timestamp":        datetime.now().isoformat(),
            "pipeline_version": PIPELINE_VERSION,
            "ablation_config":  ablation_cfg,
            # Compact provenance stamp — lets downstream paired tests
            # (significance_tests.align_by_article_id) assert matching
            # code / config / split before comparing.
            "_provenance":      self._provenance_compact,
        }

        try:
            with Timer("Total pipeline") as total_timer:

                # [1/11] Preprocessing
                self.logger.info(f"\n[1/{TOTAL_PIPELINE_STEPS}] Preprocessing...")
                with Timer("Preprocessing") as t:
                    pre = self.preprocessing.process({
                        "text":       article["text"],
                        "article_id": article_id,
                        "metadata":   article.get("metadata", {}),
                    })
                results["preprocessing"]         = pre
                results["preprocessing"]["time"] = t.elapsed
                cleaned_text = pre["cleaned_text"]

                # [2/11] Knowledge Retrieval — ABLATION: skip_retrieval
                if skip_retrieval:
                    self.logger.info("\n[2/11] Knowledge Retrieval — SKIPPED (ablation)")
                    kb_context = {
                        "matched_categories": [],
                        "coverage":           0.0,
                        "prompt_block":       "",
                        "examples":           [],
                        "definitions":        [],
                    }
                    results["knowledge_retrieval"] = {
                        "matched_categories": [],
                        "coverage":           0.0,
                        "time":               0.0,
                        "skipped":            True,
                    }
                else:
                    self.logger.info("\n[2/11] Knowledge Retrieval...")
                    with Timer("Knowledge Retrieval") as t:
                        kb_context = self.knowledge_retriever.retrieve(cleaned_text)
                    results["knowledge_retrieval"] = {
                        "matched_categories": kb_context["matched_categories"],
                        "coverage":           kb_context["coverage"],
                        "time":               t.elapsed,
                    }
                    self.logger.info(
                        f"   Retrieved {len(kb_context['matched_categories'])} categories: "
                        f"{kb_context['matched_categories']}"
                    )

                # [3/11] Bias + Evidence + Framing — ALL THREE PARALLEL
                # Change §1: All three reasoning agents run in parallel.
                # This eliminates sequential information leakage and strengthens
                # the multi-agent design claim for the MLNLP paper.
                self.logger.info("\n[3/11] ┌─ Bias Detection ──────┐")
                self.logger.info(  "[4/11] │  Evidence Extraction  │  ALL THREE PARALLEL")
                self.logger.info(  "[5/11] └─ Framing Analysis ────┘")

                kb_block = kb_context["prompt_block"]

                # Build task dict conditionally based on ablation flags.
                # BiasAgent always runs. Evidence / Framing skipped → neutral stubs.
                tasks = {
                    "bias": (
                        self.bias_agent.process,
                        {"text": cleaned_text, "article_id": article_id,
                         "knowledge_context": kb_block},
                    ),
                }
                if not skip_evidence:
                    tasks["evidence"] = (
                        self.evidence_agent.process,
                        {"text": cleaned_text, "article_id": article_id,
                         "knowledge_context": kb_block},
                    )
                if not skip_framing:
                    tasks["framing"] = (
                        self.framing_agent.process,
                        {"text": cleaned_text, "article_id": article_id,
                         "knowledge_context": kb_block},
                    )

                with Timer("Bias+Evidence+Framing parallel") as t_par:
                    par = self._run_parallel(tasks)

                bias     = par["bias"]

                # ── Stubs for skipped agents (ABLATION) ────────────────────
                if skip_evidence:
                    self.logger.info("   EvidenceAgent — SKIPPED (ablation)")
                    evidence = {
                        "article_id":         article_id,
                        "biased_phrases":     [],
                        "loaded_terms":       [],
                        "unsupported_claims": [],
                        "evidence_summary":   "",
                        "confidence":         0.0,
                        "parse_failed":       False,
                        "skipped":            True,
                    }
                else:
                    evidence = par["evidence"]

                if skip_framing:
                    self.logger.info("   FramingAgent — SKIPPED (ablation)")
                    framing = {
                        "article_id":        article_id,
                        "framing_type":      "none",
                        "ideological_lean":  "unclear",
                        "emotional_tone":    {},
                        "perspective_bias":  {"favored": "", "marginalized": "", "explanation": ""},
                        "us_them_detected":  False,
                        "us_them_examples":  [],
                        "selective_patterns": [],
                        "language_analysis": {"us_them": False, "passive_voice": False,
                                              "intensifiers": [], "loaded_adjectives": []},
                        "framing_spans":     [],
                        "framing_summary":   "",
                        "confidence":        0.0,
                        "parse_failed":      True,   # triggers consensus abstention
                        "skipped":           True,
                    }
                else:
                    framing = par["framing"]

                results["bias_detection"]              = bias
                results["bias_detection"]["time"]      = t_par.elapsed
                results["evidence_extraction"]         = evidence
                results["evidence_extraction"]["time"] = t_par.elapsed
                results["framing_analysis"]            = framing
                results["framing_analysis"]["time"]    = t_par.elapsed

                sc = bias.get("self_consistency", {})
                self.logger.info(
                    f"   Parallel block: {t_par.elapsed:.2f}s | "
                    f"Bias spans: {len(bias.get('bias_spans', []))} | "
                    f"SC agreement: {sc.get('agreement', 0):.0%}"
                )

                # ── Populate EvidenceStore (shared reasoning memory) ──────────
                store = EvidenceStore(article_id=article_id)
                store.add_bias_spans_bulk(bias.get("bias_spans", []))
                store.add_evidence_bulk(evidence.get("biased_phrases", []))
                store.add_frames_bulk(framing.get("framing_spans", []))
                store.add_knowledge({"matched": kb_context.get("matched_categories", []),
                                     "prompt_block": kb_context.get("prompt_block", "")})
                results["evidence_store"] = store.to_dict()
                self.logger.info(
                    f"   EvidenceStore: {len(store.bias_spans)} spans, "
                    f"{len(store.evidence)} phrases, {len(store.frames)} frames, "
                    f"dominant_type={store.dominant_bias_type()}"
                )
                bias_spans_ctx = bias.get("bias_spans", [])

                # [5/9] Scoring
                self.logger.info("\n[6/11] Bias Scoring...")
                with Timer("Scoring") as t:
                    scoring = self.scoring.process({
                        "text":                cleaned_text,
                        "article_id":          article_id,
                        "bias_detection":      bias,
                        "evidence_extraction": evidence,
                        "framing_analysis":    framing,
                    })
                results["scoring"]         = scoring
                results["scoring"]["time"] = t.elapsed

                # [6/9] + [7/9] Agent Debate + Consensus
                self.logger.info("\n[7/11] Agent Debate + Argument Quality Scoring...")
                self.logger.info(  "[8/11] Consensus Aggregation...")
                with Timer("Debate+Consensus") as t:
                    consensus = self.consensus_engine.aggregate(
                        article_text=cleaned_text,
                        article_id=article_id,
                        bias_output=bias,
                        evidence_output=evidence,
                        framing_output=framing,
                        scoring_output=scoring,
                        skip_debate=skip_debate,
                    )
                results["consensus"]         = consensus
                results["consensus"]["time"] = t.elapsed

                if "debate" in consensus:
                    self.stats["debate_invoked"] += 1
                    self.logger.info(
                        f"   Debate: {consensus['debate'].get('rounds', 0)} round(s), "
                        f"resolved={consensus['debate'].get('conflict_resolved')}"
                    )
                # Argument quality score is computed inside AgentDebate._compute_argument_quality_score
                # and factored into the final weighted vote (see pipeline/debate/agent_debate.py)

                # [8/10] Verifier Agent — post-consensus logic check — ABLATION
                if skip_verifier:
                    self.logger.info("\n[9/11] Verifier Agent — SKIPPED (ablation)")
                    verification = {
                        "article_id":           article_id,
                        "valid":                True,
                        "verification_changed": False,
                        "recommended_verdict":  consensus.get("final_verdict", "neutral"),
                        "original_verdict":     consensus.get("final_verdict", "neutral"),
                        "confidence":           float(consensus.get("confidence", 0.5)),
                        "flaws":                [],
                        "explanation":          "Verifier skipped (ablation)",
                        "logical_consistency":  {"valid": True, "note": "skipped"},
                        "evidence_validity":    {"valid": True, "note": "skipped"},
                        "bias_classification":  {"valid": True, "note": "skipped"},
                        "contradiction_detection": {"contradictions_found": 0,
                                                    "types": [], "severity": "none"},
                        "re_evaluated":         False,
                        "parse_failed":         False,
                        "skipped":              True,
                        "time":                 0.0,
                    }
                else:
                    self.logger.info("\n[9/11] Verifier Agent (post-consensus check)...")
                    with Timer("Verifier") as t:
                        verification = self.verifier.process({
                            "text":           cleaned_text,
                            "article_id":     article_id,
                            "consensus":      consensus,
                            "bias_output":    bias,
                            "evidence_output": evidence,
                            "framing_output": framing,
                        })
                    verification["time"] = t.elapsed
                results["verification"] = verification

                # v5.4 Fix 6 — Verifier is restricted to ONE-DIRECTIONAL override:
                # BIASED → NEUTRAL only. The verifier may NOT flip a neutral
                # verdict to biased, and may NOT change biased → uncertain.
                # Rationale: ablation on 30 articles showed the bidirectional
                # verifier produced the same F1 as no_verifier (0.412 each).
                # Restricting to FP-catch preserves the precision benefit with
                # zero recall risk.
                current_verdict = consensus["final_verdict"].lower()
                proposed_verdict = (verification.get("recommended_verdict") or "").lower()
                allowed_flip = (current_verdict == "biased" and proposed_verdict == "neutral")

                if verification.get("verification_changed") and allowed_flip:
                    overridden_verdict = consensus["final_verdict"]
                    consensus["final_verdict"] = verification["recommended_verdict"]
                    consensus["verifier_override"] = {
                        "original": overridden_verdict,
                        "new":      verification["recommended_verdict"],
                        "reason":   verification.get("explanation", ""),
                        "policy":   "fp_catch_only",
                    }
                    self.stats["verifier_overridden"] += 1
                    self.logger.info(
                        f"   Verifier OVERRODE verdict (FP-catch): "
                        f"'{overridden_verdict}' → '{consensus['final_verdict']}', "
                        f"re_evaluated={verification.get('re_evaluated', False)}"
                    )
                elif verification.get("verification_changed") and not allowed_flip:
                    # Verifier proposed a flip we do NOT permit; log and keep
                    # the original consensus verdict for transparency.
                    self.logger.info(
                        f"   Verifier proposed {current_verdict}→{proposed_verdict} "
                        f"but override policy is fp_catch_only — IGNORED, "
                        f"keeping consensus verdict '{current_verdict}'"
                    )
                    verification["verification_changed"] = False
                    verification["override_suppressed"]   = True
                    verification["override_policy"]       = "fp_catch_only"
                    consensus["verifier_override"] = {
                        "original":  current_verdict,
                        "proposed":  proposed_verdict,
                        "policy":    "fp_catch_only",
                        "suppressed": True,
                        "reason":    verification.get("explanation", ""),
                    }
                    self.stats["verifier_accepted"] += 1
                else:
                    self.stats["verifier_accepted"] += 1
                    self.logger.info(
                        f"   Verifier ACCEPTED verdict: "
                        f"valid={verification.get('valid')}, "
                        f"flaws={len(verification.get('flaws', []))}, "
                        f"re_evaluated={verification.get('re_evaluated', False)}, "
                        f"check1={verification.get('logical_consistency', {}).get('valid', '?')}, "
                        f"check2={verification.get('evidence_validity', {}).get('valid', '?')}, "
                        f"check3={verification.get('bias_classification', {}).get('valid', '?')}"
                    )

                final_verdict    = consensus["final_verdict"].lower()
                consensus["final_verdict"] = final_verdict   # keep dict in sync
                raw_bias_score   = bias.get("bias_score")

                # Fix (v5.1): when BiasAgent fails all JSON parse runs it
                # returns bias_score=None. float(None or 0.0) = 0.0 which
                # causes the rewrite to be skipped even when verdict=BIASED.
                # Fall back to the scorecard overall_bias_score in this case
                # so the rewrite still runs when the consensus says biased.
                bias_agent_failed = raw_bias_score is None
                if bias_agent_failed:
                    fallback_score   = float(scoring.get("overall_bias_score") or 0.0)
                    final_bias_score = fallback_score
                    self.logger.warning(
                        f"   BiasAgent score is None (all runs failed) — "
                        f"using scorecard score {fallback_score:.3f} for rewrite threshold"
                    )
                else:
                    final_bias_score = float(raw_bias_score or 0.0)

                self.stats["total_processed"] += 1
                if consensus.get("rule_based"):
                    self.stats["rule_based_decisions"] += 1
                if final_verdict == "biased":
                    self.stats["biased_detected"] += 1
                elif final_verdict == "uncertain":
                    self.stats["uncertain_detected"] += 1
                else:
                    self.stats["neutral_detected"] += 1

                # [8/9] Neutral Rewrite  &  [9/9] Quality Verification
                rewrite_triggered = (
                    not skip_rewrite
                    and final_verdict == "biased"
                    and final_bias_score >= REWRITE_BIAS_THRESHOLD
                )

                if not rewrite_triggered:
                    reason = (
                        "skip_rewrite flag set"                if skip_rewrite else
                        f"verdict={final_verdict}"             if final_verdict != "biased" else
                        f"bias_score={final_bias_score:.2f} < {REWRITE_BIAS_THRESHOLD}"
                    )
                    self.logger.info(f"\n[10/11] Neutral Rewrite — SKIPPED ({reason})")
                    self.logger.info(f"[11/11] Quality Verification — SKIPPED (no rewrite)")
                    self.stats["rewrites_skipped"] += 1
                    results["neutral_rewrite"] = {
                        "rewrite_needed": False, "rewritten_text": None,
                        "changes_made": [], "skip_reason": reason, "time": 0.0,
                    }
                    results["quality_verification"] = {
                        "skipped": True, "skip_reason": "no rewrite performed", "time": 0.0,
                    }
                else:
                    self.logger.info(
                        f"\n[10/11] Neutral Rewriting "
                        f"(bias_score={final_bias_score:.2f} >= {REWRITE_BIAS_THRESHOLD}, "
                        f"retry={'enabled' if ENABLE_REWRITE_RETRY else 'disabled'})..."
                    )

                    # Upgrade 6: use retry loop when enabled
                    with Timer("Neutral Rewrite + Quality") as t:
                        if ENABLE_REWRITE_RETRY:
                            rewrite = self.neutral_rewrite.process_with_retry(
                                input_data={
                                    "original_text": cleaned_text,
                                    "article_id":    article_id,
                                    "bias_verdict":  consensus,
                                    "evidence":      evidence,
                                    "bias_spans":    bias.get("bias_spans", []),
                                },
                                quality_verifier=self.quality_verification,
                            )
                            # Use the QA result from the BEST attempt, not the last.
                            # quality_history is indexed 0-based per attempt;
                            # rewrite['attempt'] is the 1-based best attempt number.
                            history = rewrite.get("quality_history", [])
                            best_idx = rewrite.get("attempt", 1) - 1
                            if history:
                                quality = history[best_idx] if best_idx < len(history) else history[-1]
                            else:
                                quality = {"skipped": True}
                            if rewrite.get("retried"):
                                total_attempts = len(rewrite.get('quality_scores', [])) or rewrite.get('attempt', 1)
                                self.logger.info(
                                    f"   Rewrite retried: total_attempts={total_attempts}, "
                                    f"best_attempt={rewrite['attempt']}, "
                                    f"best_quality={rewrite.get('best_quality', 0):.3f}"
                                )
                        else:
                            rewrite = self.neutral_rewrite.process({
                                "original_text": cleaned_text,
                                "article_id":    article_id,
                                "bias_verdict":  consensus,
                                "evidence":      evidence,
                                "bias_spans":    bias.get("bias_spans", []),
                            })
                            quality = self.quality_verification.process({
                                "original_text":  cleaned_text,
                                "rewritten_text": rewrite["rewritten_text"],
                                "article_id":     article_id,
                            })

                    results["neutral_rewrite"]              = rewrite
                    results["neutral_rewrite"]["time"]      = t.elapsed

                    # If all rewrite attempts failed, skip QA and recheck entirely.
                    # Do NOT score original vs original -- that produces false 83% quality.
                    if rewrite.get("rewrite_failed"):
                        self.logger.warning(
                            f"   NeutralRewriteAgent: all attempts exhausted without "
                            f"valid rewrite -- skipping QA and bias recheck"
                        )
                        results["quality_verification"] = {
                            "skipped":     True,
                            "skip_reason": "rewrite_failed — all attempts returned original or empty",
                            "time":        0.0,
                        }
                        self.stats["rewrites_created"] += 1
                    else:
                        results["quality_verification"]         = quality
                        results["quality_verification"]["time"] = t.elapsed
                        self.stats["rewrites_created"] += 1

                    # ── BiasAgent re-check on rewritten text ─────────────────
                    rewritten_text = rewrite.get("rewritten_text") or ""
                    original_span_count = len(bias.get("bias_spans", []))
                    if rewritten_text and not rewrite.get("rewrite_failed"):
                        with Timer("BiasAgent recheck") as t_rc:
                            rewrite_bias_check = self.bias_agent.process({
                                "text":       rewritten_text,
                                "article_id": f"{article_id}_rewrite",
                            })
                        rewritten_bias_score = float(rewrite_bias_check.get("bias_score", 0.0))
                        rewritten_span_count = len(rewrite_bias_check.get("bias_spans", []))
                        # Fix 5 (audit): keep BOTH the clamped non-negative
                        # bias_reduction (used for averaging BRS where negatives
                        # would cancel) AND the signed delta so regressions are
                        # auditable instead of hidden.
                        bias_reduction_delta = round(
                            final_bias_score - rewritten_bias_score, 3
                        )
                        bias_reduction = max(0.0, bias_reduction_delta)

                        # If the rewrite produced MORE spans than the original,
                        # the rewrite failed (broken substitution, residual terms).
                        # Log this explicitly so it's visible in experiment records.
                        rewrite_worse = rewritten_span_count > original_span_count
                        if rewrite_worse:
                            self.logger.warning(
                                f"   BiasAgent recheck: rewritten article has MORE spans "
                                f"than original ({rewritten_span_count} > {original_span_count}) "
                                f"— rewrite introduced or retained bias terms; "
                                f"bias_reduction clamped to 0.000 and rewrite discarded"
                            )
                            bias_reduction = 0.0
                            # Discard degraded rewrite — mark as failed so the display
                            # shows FAILED rather than a rewrite that made things worse.
                            rewrite["rewrite_failed"] = True
                            rewrite["rewrite_worse"]  = True
                            rewrite["rewritten_text"] = None
                            results["neutral_rewrite"] = rewrite
                            results["quality_verification"] = {
                                "skipped":     True,
                                "skip_reason": (
                                    f"rewrite discarded — BiasAgent recheck found "
                                    f"{rewritten_span_count} spans vs {original_span_count} original"
                                ),
                                "time": 0.0,
                            }

                        results["rewrite_bias_check"] = {
                            "rewritten_bias_score":  rewritten_bias_score,
                            "original_bias_score":   final_bias_score,
                            "bias_reduction":         bias_reduction,
                            "bias_reduction_delta":   bias_reduction_delta,
                            "original_span_count":   original_span_count,
                            "rewritten_span_count":  rewritten_span_count,
                            "rewrite_worse":         rewrite_worse,
                            "evidence_score":        rewrite_bias_check.get("evidence_score"),
                            "time":                  t_rc.elapsed,
                        }
                        self.logger.info(
                            f"   BiasAgent recheck: original={final_bias_score:.3f} "
                            f"→ rewritten={rewritten_bias_score:.3f} "
                            f"(reduction={bias_reduction:.3f}) "
                            f"spans: {original_span_count} → {rewritten_span_count}"
                        )
                        if rewritten_bias_score > REWRITE_BIAS_THRESHOLD and not rewrite_worse:
                            self.logger.warning(
                                f"   BiasAgent recheck: rewritten bias {rewritten_bias_score:.3f} "
                                f"> threshold {REWRITE_BIAS_THRESHOLD} — rewrite incomplete"
                            )

                    self.logger.info(f"\n[{TOTAL_PIPELINE_STEPS}/{TOTAL_PIPELINE_STEPS}] Quality Verification complete")

            results["total_processing_time"] = total_timer.elapsed

            self.logger.info(f"\n{'=' * 80}")
            self.logger.info(f"COMPLETED: {article_id} in {total_timer.elapsed:.2f}s")
            self.logger.info(f"Final Verdict  : {final_verdict.upper()}")
            self.logger.info(f"Bias Score     : {final_bias_score:.3f}")
            self.logger.info(f"Bias Spans     : {len(bias.get('bias_spans', []))}")
            self.logger.info(f"SC Agreement   : {bias.get('self_consistency', {}).get('agreement', 0):.0%}")
            self.logger.info(f"Verifier valid : {verification.get('valid', True)}, changed={verification.get('verification_changed', False)}")
            self.logger.info(f"Rewrite ran    : {rewrite_triggered}")
            self.logger.info(f"Debate used    : {'debate' in consensus}")
            self.logger.info(f"Rule-based     : {consensus.get('rule_based', False)}")
            self.logger.info(f"{'=' * 80}\n")

            if self.save_outputs:
                if config.SAVE_CONFIG["save_individual_json"]:
                    filename = create_filename(
                        prefix="result", article_id=article_id, extension="json",
                        include_timestamp=config.SAVE_CONFIG["include_timestamps"],
                    )
                    save_json(results, config.OUTPUTS_DIR / filename,
                              pretty=config.SAVE_CONFIG["pretty_print"])
                if config.SAVE_CONFIG["save_jsonl"]:
                    append_jsonl(results,
                                 config.OUTPUTS_DIR / config.OUTPUT_FILES["bias_detection"])

                # ── Experiment log entry (Issue #10) ────────────────────────
                # Save a compact metrics-only record to outputs/experiments/
                # for reproducibility and batch evaluation.
                exp_entry = {
                    "article_id":          article_id,
                    "timestamp":           results.get("timestamp"),
                    "pipeline_version":    PIPELINE_VERSION,
                    "word_count":          results.get("preprocessing", {}).get("word_count", 0),
                    "final_verdict":       final_verdict,
                    "bias_score":          round(final_bias_score, 4),
                    "bias_spans":          len(bias.get("bias_spans", [])),
                    "sc_agreement":        bias.get("self_consistency", {}).get("agreement", 0),
                    "framing_type":        framing.get("framing_type", ""),
                    "ideological_lean":    framing.get("ideological_lean", ""),
                    "overall_scorecard":   round(float(scoring.get("overall_bias_score", 0)), 4),
                    "source_balance":      scoring.get("scores", {}).get("source_balance", 0),
                    "agent_agreement":     consensus.get("agent_agreement", 0),
                    "debate_used":         "debate" in consensus,
                    "rule_based":          consensus.get("rule_based", False),
                    "verifier_valid":      verification.get("valid", True),
                    "verifier_changed":    verification.get("verification_changed", False),
                    "rewrite_ran":         rewrite_triggered,
                    "rewrite_attempts":    results.get("neutral_rewrite", {}).get("attempt", 0),
                    "rewrite_quality":     results.get("quality_verification", {}).get("overall_quality", None),
                    "neutrality_score":    results.get("quality_verification", {}).get("neutrality_score", None),
                    "rewritten_bias":      results.get("rewrite_bias_check", {}).get("rewritten_bias_score", None),
                    "bias_reduction":      results.get("rewrite_bias_check", {}).get("bias_reduction", None),
                    "original_spans":      results.get("rewrite_bias_check", {}).get("original_span_count", None),
                    "rewritten_spans":     results.get("rewrite_bias_check", {}).get("rewritten_span_count", None),
                    "rewrite_worse":       results.get("rewrite_bias_check", {}).get("rewrite_worse", None),
                    "total_time_s":        round(total_timer.elapsed, 2),
                }
                exp_dir = config.OUTPUTS_DIR.parent / "outputs" / "experiments"
                exp_dir.mkdir(parents=True, exist_ok=True)
                append_jsonl(exp_entry, exp_dir / "experiment_log.jsonl")
                self.logger.info(f"   Experiment log entry saved → {exp_dir / 'experiment_log.jsonl'}")

            return results

        except Exception as e:
            self.logger.error(f"Pipeline error for {article_id}: {str(e)}")
            import traceback
            self.logger.error(traceback.format_exc())
            self.stats["errors"] += 1
            results["error"]                 = str(e)
            results["status"]                = "failed"
            results["total_processing_time"] = 0.0
            return results

    def get_statistics(self) -> Dict[str, Any]:
        total = self.stats["total_processed"]
        return {
            **self.stats,
            "success_rate": (total - self.stats["errors"]) / total if total else 0,
            "bias_rate":    self.stats["biased_detected"] / total if total else 0,
            "debate_rate":  self.stats["debate_invoked"] / total if total else 0,
        }

    def print_statistics(self):
        stats = self.get_statistics()
        print("\n" + "=" * 80)
        print(f"PIPELINE {PIPELINE_VERSION} STATISTICS")
        print("=" * 80)
        print(f"Total Processed     : {stats['total_processed']}")
        print(f"Biased Detected     : {stats['biased_detected']}")
        print(f"Neutral Detected    : {stats['neutral_detected']}")
        print(f"Uncertain Detected  : {stats['uncertain_detected']}")
        print(f"Rewrites Created    : {stats['rewrites_created']}")
        print(f"Rewrites Skipped    : {stats['rewrites_skipped']}")
        print(f"Rule-based Decisions: {stats['rule_based_decisions']}")
        print(f"Debate Invocations  : {stats['debate_invoked']}")
        print(f"Verifier Accepted   : {stats['verifier_accepted']}")
        print(f"Verifier Overridden : {stats['verifier_overridden']}")
        print(f"Errors              : {stats['errors']}")
        print(f"Success Rate        : {stats['success_rate']:.1%}")
        print(f"Bias Detection Rate : {stats['bias_rate']:.1%}")
        print(f"Debate Rate         : {stats['debate_rate']:.1%}")
        print("=" * 80 + "\n")