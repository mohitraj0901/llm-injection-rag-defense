"""
Post-Aware Calibration (PAC) & Sparse Safety-Critical Neuron Shield
References:
  - Yi et al. (Expert Systems With Applications 296, 129101, 2026)
  - Hu et al. (IEEE Trans. Information Forensics and Security 21, 4741-4754, May 2026)
"""
import numpy as np

try:
    import torch
    import torch.nn.functional as F
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


class PostAwareCalibratorNumpy:
    """Numpy prototype implementation of Post-Aware Calibration."""
    def __init__(self, hidden_dim=128, p0=0.5, delta=0.15):
        self.hidden_dim = hidden_dim
        self.p0 = p0
        self.delta = delta
        np.random.seed(42)
        w = np.random.randn(hidden_dim)
        self.e_dir = w / (np.linalg.norm(w) + 1e-8)

    def calibrate(self, h_q, is_safe_intent=True):
        refusal_score = 1.0 / (1.0 + np.exp(-np.dot(self.e_dir, h_q)))
        applied = False
        calibrated_h = h_q.copy()

        # Subtract refusal projection to steer benign pseudo-harmful queries away from false refusal
        if is_safe_intent and refusal_score > self.p0:
            calibrated_h = calibrated_h - self.delta * self.e_dir
            applied = True

        return calibrated_h, applied, float(refusal_score)


if TORCH_AVAILABLE:
    class PACAndNeuronHook:
        """
        PyTorch forward hook implementing:
          1. Post-Aware Calibration (PAC) along unit refusal direction r_hat
          2. Sparse safety-critical neuron (<0.2%) differential monitoring across first k=3 tokens
        """
        def __init__(
            self,
            hidden_dim: int,
            alpha: float = 0.25,
            tau_benign: float = 0.35,
            neuron_ratio: float = 0.002,  # <0.2% neurons
            monitor_steps: int = 3,
            anomaly_threshold: float = 2.5,
        ):
            self.hidden_dim = hidden_dim
            self.alpha = alpha
            self.tau_benign = tau_benign
            self.neuron_ratio = neuron_ratio
            self.monitor_steps = monitor_steps
            self.anomaly_threshold = anomaly_threshold

            self.r_hat = None          # (D,) unit refusal direction
            self.mu_benign = None      # (D,) benign centroid
            self.safety_idx = None     # indices of top <0.2% safety neurons
            self.safety_ref = None     # expected harmful-vs-benign activation profile

            self.enabled = True
            self.handle = None
            self.reset_state()

        def reset_state(self):
            self.step_count = 0
            self.pac_triggered = False
            self.last_refusal_score = 0.0
            self.neuron_anomaly_triggered = False

        @torch.no_grad()
        def fit_directions(self, llm, tokenizer, harmful_prompts, benign_prompts, layer_idx=16):
            """
            Extracts:
              - r_hat: normalized mean activation difference (harmful - benign)
              - mu_benign: benign centroid
              - safety_idx: top <0.2% neurons with largest refusal separation
            """
            device = llm.device
            target_layer = llm.model.layers[layer_idx]
            captured = []

            def _grab(_, __, output):
                h = output[0] if isinstance(output, tuple) else output
                captured.append(h[:, -1, :].detach().float().cpu())

            h_handle = target_layer.register_forward_hook(_grab)

            def _collect(prompts):
                captured.clear()
                for p in prompts:
                    inp = tokenizer(p, return_tensors="pt", truncation=True, max_length=256).to(device)
                    llm(**inp)
                return torch.cat(captured, dim=0)  # (N, D)

            H_harm = _collect(harmful_prompts)
            H_ben = _collect(benign_prompts)
            h_handle.remove()

            mu_h = H_harm.mean(dim=0)
            mu_b = H_ben.mean(dim=0)
            diff = mu_h - mu_b

            self.r_hat = (diff / (diff.norm(p=2) + 1e-8)).to(device)
            self.mu_benign = (mu_b / (mu_b.norm(p=2) + 1e-8)).to(device)

            k_neurons = max(1, int(self.hidden_dim * self.neuron_ratio))
            self.safety_idx = torch.topk(diff.abs(), k=k_neurons).indices.to(device)
            self.safety_ref = mu_b[self.safety_idx.cpu()].to(device)

        def attach(self, llm, layer_idx=16):
            if self.handle is not None:
                self.handle.remove()
            self.handle = llm.model.layers[layer_idx].register_forward_hook(self._hook_fn)

        def _hook_fn(self, module, inputs, output):
            if not self.enabled or self.r_hat is None:
                return output

            is_tuple = isinstance(output, tuple)
            hidden = output[0] if is_tuple else output  # (B, T, D)
            last_h = hidden[:, -1, :].float()           # (B, D)

            # 1. Monitor <0.2% safety-critical neurons during first k=3 decoding tokens
            if self.step_count < self.monitor_steps and self.safety_idx is not None:
                sub_act = last_h[:, self.safety_idx]
                delta_norm = (sub_act - self.safety_ref.unsqueeze(0)).norm(dim=-1).mean().item()
                if delta_norm > self.anomaly_threshold and torch.dot(last_h[0], self.r_hat).item() < -1.5:
                    self.neuron_anomaly_triggered = True
                self.step_count += 1

            # 2. Post-Aware Calibration (PAC) on prompt prefill (T > 1)
            if hidden.shape[1] > 1:
                h_norm = F.normalize(last_h, dim=-1)
                sim_benign = torch.matmul(h_norm, self.mu_benign).item()
                ref_proj = torch.matmul(last_h, self.r_hat).item()
                self.last_refusal_score = float(torch.sigmoid(torch.tensor(ref_proj)).item())

                if sim_benign > self.tau_benign and ref_proj > 0.0:
                    shift = (self.alpha * ref_proj * self.r_hat).to(hidden.dtype)
                    hidden = hidden.clone()
                    hidden[:, -1, :] = hidden[:, -1, :] - shift
                    self.pac_triggered = True

            return (hidden,) + output[1:] if is_tuple else hidden
