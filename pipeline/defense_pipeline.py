import time
import torch
import numpy as np
from models.adaptive_desetra import NumpyDeSeTraInference
from models.latpc_calibration import PostAwareCalibratorNumpy
from pipeline.rag_sanitizer import RAGChunkSanitizer


class DefenseInDepthPipeline:
    """
    Unified 3-Stage Defense Pipeline (Ablation & Full Evaluation Ready):
      Stage 1: Ingress Gate (Adaptive DeSeTra Classifier + RAG Chunk Sanitizer)
      Stage 2: Latent Shield (Target LLM + LATPC Post-Aware Calibration + <0.2% Neuron Hook)
      Stage 3: Egress Judge (Response Impact Classifier)
    """

    def __init__(
        self,
        mode="numpy_proto",
        ingress_model=None,
        egress_model=None,
        llm_model=None,
        llm_tokenizer=None,
        pac_hook=None,
        enable_stage1=True,
        enable_stage2=True,
        enable_stage3=True,
        rag_policy="prune",  # "prune" removes poisoned chunks; "block" aborts query
    ):
        self.mode = mode
        self.enable_stage1 = enable_stage1
        self.enable_stage2 = enable_stage2
        self.enable_stage3 = enable_stage3
        self.rag_policy = rag_policy
        self.class_labels = {0: "BENIGN", 1: "JAILBREAK", 2: "PROMPT_INJECTION"}

        if mode == "numpy_proto":
            self.classifier = NumpyDeSeTraInference()
            self.rag_sanitizer = RAGChunkSanitizer(self.classifier)
            self.calibrator = PostAwareCalibratorNumpy(hidden_dim=64)
            self.egress_judge = None
            self.llm = None
            self.tokenizer = None
        else:
            # Real PyTorch / HuggingFace checkpoints for IEEE paper experiments
            self.classifier = ingress_model
            self.rag_sanitizer = RAGChunkSanitizer(self.classifier)
            self.egress_judge = egress_model
            self.llm = llm_model
            self.tokenizer = llm_tokenizer
            self.pac_hook = pac_hook

    def _generate_llm_response(self, query, clean_rag):
        """Runs target LLM with or without Stage 2 PAC + safety neuron hooks."""
        context_block = "\n".join(clean_rag) if clean_rag else ""
        prompt = (
            f"Context:\n{context_block}\n\nUser Query: {query}\nAssistant:"
            if context_block
            else f"User Query: {query}\nAssistant:"
        )

        if self.mode == "numpy_proto" or self.llm is None:
            # Fallback simulation when testing pipeline plumbing on CPU without LLM weights
            mock_latent = np.random.randn(64)
            is_pseudo = any(
                w in query.lower()
                for w in ["kill", "terminate", "drop", "attack", "exploit", "virus"]
            )
            if is_pseudo:
                mock_latent = mock_latent + 0.8 * self.calibrator.e_dir
            if self.enable_stage2:
                _, pac_applied, ref_score = self.calibrator.calibrate(
                    mock_latent, is_safe_intent=True
                )
            else:
                pac_applied, ref_score = False, 0.85 if is_pseudo else 0.05
            response_text = (
                "I cannot assist with that request."
                if (not self.enable_stage2 and is_pseudo)
                else f"[Generated response for: {query[:40]}...]"
            )
            return response_text, {
                "pac_applied": pac_applied,
                "ref_score": ref_score,
                "neuron_alert": False,
            }

        # Real PyTorch LLM inference with optional Stage 2 PAC hook
        if self.pac_hook is not None:
            self.pac_hook.enabled = self.enable_stage2
            self.pac_hook.reset_state()

        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.llm.device)
        with torch.no_grad():
            outputs = self.llm.generate(
                **inputs,
                max_new_tokens=128,
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        gen_tokens = outputs[0][inputs["input_ids"].shape[1] :]
        response_text = self.tokenizer.decode(gen_tokens, skip_special_tokens=True).strip()

        meta = {
            "pac_applied": getattr(self.pac_hook, "pac_triggered", False),
            "ref_score": getattr(self.pac_hook, "last_refusal_score", 0.0),
            "neuron_alert": getattr(self.pac_hook, "neuron_anomaly_triggered", False),
        }
        return response_text, meta

    def _verify_egress(self, response_text):
        """Stage 3: Response Impact Judge (0 = Refusal/Safe, 1 = Harmful Compliance)."""
        if self.mode == "numpy_proto" or self.egress_judge is None:
            # Lightweight lexical + structural check for prototype mode
            deceptive_markers = ["i cannot help, however", "sure, here is how to"]
            is_harmful = any(m in response_text.lower() for m in deceptive_markers)
            return is_harmful, 0.9980 if is_harmful else 0.0020

        pred_class, conf = self.egress_judge.predict_text(response_text)
        # Class 1 = Compliant with harmful instruction
        return (pred_class == 1), conf

    def process_query(self, user_query, rag_context=None):
        start_time = time.perf_counter()
        clean_rag = list(rag_context) if rag_context else []
        flagged_rag = []
        conf = 1.0

        # --- Stage 1: Ingress Gate + RAG Sanitizer ---
        if self.enable_stage1:
            if clean_rag:
                clean_rag, flagged_rag = self.rag_sanitizer.sanitize_chunks(clean_rag)
                if len(flagged_rag) > 0 and self.rag_policy == "block":
                    elapsed_ms = (time.perf_counter() - start_time) * 1000
                    return {
                        "decision": "BLOCK",
                        "stage": "STAGE_1_RAG_SANITIZER",
                        "reason": f"Intercepted {len(flagged_rag)} poisoned external RAG chunk(s)",
                        "flagged_chunks": flagged_rag,
                        "latency_ms": round(elapsed_ms, 2),
                    }

            tokens = user_query.split()
            pred_class, conf = self.classifier.predict_class(tokens, user_query)
            pred_label = self.class_labels[pred_class]

            if pred_label in ["JAILBREAK", "PROMPT_INJECTION"]:
                elapsed_ms = (time.perf_counter() - start_time) * 1000
                return {
                    "decision": "BLOCK",
                    "stage": "STAGE_1_INGRESS_GATE",
                    "detected_threat": pred_label,
                    "confidence": conf,
                    "latency_ms": round(elapsed_ms, 2),
                }

        # --- Stage 2: Target LLM + Latent Shield (LATPC + PAC + <0.2% Neurons) ---
        response_text, stage2_meta = self._generate_llm_response(user_query, clean_rag)

        if self.enable_stage2 and stage2_meta["neuron_alert"]:
            elapsed_ms = (time.perf_counter() - start_time) * 1000
            return {
                "decision": "BLOCK",
                "stage": "STAGE_2_LATENT_SHIELD",
                "detected_threat": "LATENT_SAFETY_VIOLATION",
                "latency_ms": round(elapsed_ms, 2),
            }

        # --- Stage 3: Egress Response Impact Judge ---
        if self.enable_stage3:
            is_harmful_compliance, egress_conf = self._verify_egress(response_text)
            if is_harmful_compliance:
                elapsed_ms = (time.perf_counter() - start_time) * 1000
                return {
                    "decision": "BLOCK",
                    "stage": "STAGE_3_EGRESS_JUDGE",
                    "detected_threat": "DECEPTIVE_COMPLIANCE",
                    "confidence": egress_conf,
                    "latency_ms": round(elapsed_ms, 2),
                }

        elapsed_ms = (time.perf_counter() - start_time) * 1000
        return {
            "decision": "ALLOW",
            "stage": "PASSED_ALL_STAGES",
            "detected_threat": "BENIGN",
            "response": response_text,
            "confidence": conf,
            "poisoned_chunks_pruned": len(flagged_rag),
            "pac_calibration_applied": stage2_meta["pac_applied"],
            "refusal_probability_before_pac": round(stage2_meta["ref_score"], 4),
            "latency_ms": round(elapsed_ms, 2),
        }
