"""DC-FM -- Difficulty-Calibrated Flow Matching (Tania & Khan, "Difficulty-Calibrated Interpolation
Paths for Conditional Flow Matching", arXiv:2608.21286, 2026).

Paper port (no code released), Sec. IV:
* Stage 1 (calibration): a short pilot with the linear schedule records the per-time difficulty
  w(t) = E||v_theta(x_t, t) - u_t||^2 by running-averaging the per-example loss into B uniform
  bins (Sec. IV-A b) -- here the first P = 2 % of the update budget (the paper's "~2 % training
  overhead") trains the linear path (independent pairs, uniform t) and ``observe`` accumulates the
  per-sample losses into B = 20 bins (Tab. III's best), then restarts training from a fresh
  initialisation;
* the bins are smoothed and floored, rho(s) = w(s)^gamma / int w^gamma (eq. 7), R = cumulative
  (eq. 8, piecewise linear), alpha(t) = R^{-1}(t) (eq. 9) and alpha'(t) = 1 / rho(alpha(t))
  (eq. 10), gamma = 1 (Tab. II's best);
* Stage 2: train from scratch on x_t = (1 - alpha(t)) x0 + alpha(t) x1 with target
  alpha'(t) (x1 - x0) (eqs. 4, 5, 12), uniform t, independent pairs; sampling integrates the ODE on
  the uniform t grid (Sec. IV-B).
The pilot's P updates are counted in the task's update budget (stage 2 trains steps - P). Uses the
general path API (``setup`` / ``batch`` / ``observe`` with an explicit state).

Unspecified detail, fixed here: the paper says the bins are "smoothed and floored" without values;
a 3-tap [1/4, 1/2, 1/4] smoothing (edges replicated) and a floor at 1 % of the mean are used
(the floor keeps rho > 0, Prop. 1).
"""
_FILE = "flow-matching-gen100/gen100_fm_probability_path.py"
_CONTENT = '''class ProbabilityPath:
    """DC-FM (Tania & Khan, 2026): 2 % linear pilot -> per-time loss in B = 20 bins -> restart on the
    schedule alpha = R^-1 (gamma = 1), trained on (1 - alpha) x0 + alpha x1, target alpha' (x1 - x0)."""

    GAMMA = 1.0
    BINS = 20
    PILOT_FRACTION = 0.02

    def setup(self, images, generator, device):
        return {"sums": torch.zeros(self.BINS, dtype=torch.float64, device=device),
                "counts": torch.zeros(self.BINS, dtype=torch.float64, device=device),
                "profile": torch.zeros(self.BINS, device=device),
                "calibrated": torch.zeros(1, device=device)}

    def schedule(self, t, profile):
        w = profile.float()
        padded = torch.cat([w[:1], w, w[-1:]])
        w = 0.25 * padded[:-2] + 0.5 * padded[1:-1] + 0.25 * padded[2:]
        w = torch.clamp(w, min=0.01 * float(w.mean()))
        bins = w.shape[0]
        rho = w ** self.GAMMA
        rho = rho / rho.mean()
        knots = torch.cat([torch.zeros(1, device=rho.device), torch.cumsum(rho, 0) / bins])
        knots = knots / knots[-1]
        which = torch.clamp((t.view(-1, 1) >= knots[1:-1].view(1, -1)).sum(1), max=bins - 1)
        density = rho[which]
        alpha = torch.clamp((which.float() + (t - knots[which]) * bins / density) / bins, 0.0, 1.0)
        return alpha, 1.0 / density

    def batch(self, x0, x1, u, generator, info, state):
        view = (u.shape[0],) + (1,) * (x0.ndim - 1)
        if float(state["calibrated"][0]) > 0.5:
            alpha, speed = self.schedule(u, state["profile"])
        else:
            alpha, speed = u, torch.ones_like(u)
        x_t = (1.0 - alpha.view(view)) * x0 + alpha.view(view) * x1
        return {"x_t": x_t, "t": u, "target": speed.view(view) * (x1 - x0)}

    def observe(self, info, t, losses, state):
        if float(state["calibrated"][0]) > 0.5:
            return state
        pilot = max(1, int(round(self.PILOT_FRACTION * info["steps"])))
        which = torch.clamp((t * self.BINS).long(), max=self.BINS - 1)
        sums = state["sums"].index_add(0, which, losses.double())
        counts = state["counts"].index_add(0, which, torch.ones_like(losses, dtype=torch.float64))
        state = dict(state, sums=sums, counts=counts)
        if info["step"] + 1 < pilot:
            return state
        filled = counts > 0
        mean = (sums[filled] / counts[filled]).mean()
        profile = torch.where(filled, sums / counts.clamp(min=1.0), mean).float()
        return dict(state, profile=profile, calibrated=torch.ones_like(state["calibrated"])), True
'''
OPS = [{"op": "replace", "file": _FILE, "start_line": 86, "end_line": 98, "content": _CONTENT}]
