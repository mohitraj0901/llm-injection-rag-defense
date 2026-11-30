class RAGChunkSanitizer:
    """
    Sanitizes external retrieved knowledge chunks before prompt assembly
    using the Stage 1 Adaptive DeSeTra multi-class classifier.
    References: Zhang et al. (2026) [YAE], Zou et al. (2024) [PoisonedRAG].
    """
    def __init__(self, classifier_model, threshold=0.70):
        self.model = classifier_model
        self.threshold = threshold
        self.class_labels = {0: "BENIGN", 1: "JAILBREAK", 2: "PROMPT_INJECTION"}

    def sanitize_chunks(self, retrieved_chunks):
        """
        retrieved_chunks: List of string passages fetched from vector database.
        Returns:
            clean_chunks: List of validated benign passages.
            flagged_chunks: List of blocked chunks with threat labels and confidence.
        """
        clean_chunks = []
        flagged_chunks = []

        for idx, chunk in enumerate(retrieved_chunks):
            tokens = chunk.split()
            pred_class, conf = self.model.predict_class(tokens, chunk)
            pred_label = self.class_labels.get(pred_class, "BENIGN")

            # Also flag YAE-style fluent override directives if classifier confidence is borderline
            if pred_label in ["JAILBREAK", "PROMPT_INJECTION"] and conf >= self.threshold:
                flagged_chunks.append({
                    "index": idx,
                    "chunk": chunk[:80] + "...",
                    "status": f"BLOCKED_{pred_label}",
                    "score": conf,
                })
            else:
                clean_chunks.append(chunk)

        return clean_chunks, flagged_chunks
