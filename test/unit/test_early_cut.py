"""Width rules of dflash.early_cut (CPU): the probe's first row over theta or its load-aware price rule, FASER's
first flagged lens rank."""
import numpy as np
import torch

from dflash import early_cut


def _probe(tmp_path, d=8, k=4, theta=0.0, **kw):
    rng = np.random.default_rng(0)
    path = tmp_path / "p.npz"
    np.savez(path, layer=3, num_layers=32, block_size=16, budget=0.02, lam=1.0, theta=theta,
             mu=np.zeros(d, np.float32), med=np.float32(1.0), comps=rng.standard_normal((d, k)).astype(np.float32),
             mean=np.zeros(k + 5, np.float32), std=np.ones(k + 5, np.float32),
             beta=rng.standard_normal(k + 6), reproduces=True)
    return early_cut.ProbeCutter(path, "cpu", "cpu", **kw)


def test_probe_width_is_first_row_over_theta(tmp_path):
    cut = _probe(tmp_path)
    b, q, v, d = 3, 16, 50, 8
    logits = torch.randn(b, q - 1, v)
    block = torch.cat([torch.zeros(b, 1, dtype=torch.long), logits.argmax(-1)], 1)
    cut.drafted(logits, block)
    # drafter statistics against a direct computation
    logp = torch.log_softmax(logits, -1)
    assert torch.allclose(cut._draft[..., 0], logp.max(-1).values, atol=1e-5)
    assert torch.allclose(cut._draft[..., 1], -(logp.exp() * logp).sum(-1), atol=1e-4)
    top = logits.topk(2, -1).values
    assert torch.allclose(cut._draft[..., 2], top[..., 0] - top[..., 1])
    hidden = torch.randn(b, q, d)
    s = cut.scores(hidden)
    widths = cut._widths(hidden).tolist()
    for row in range(b):
        over = [j for j in range(1, q - 1) if s[row, j - 1] > cut.theta]
        assert widths[row] == (over[0] if over else q)


def test_probe_never_cuts_at_infinite_theta(tmp_path):
    cut = _probe(tmp_path, theta=np.inf)
    logits = torch.randn(2, 15, 20)
    cut.drafted(logits, torch.cat([torch.zeros(2, 1, dtype=torch.long), logits.argmax(-1)], 1))
    assert cut._widths(torch.randn(2, 16, 8)).tolist() == [16, 16]


COST = dict(a=85.7, b=0.19, ovh=4.1)


def _price_reference(surv, live, q, layer, num_layers, finished_width, cost):
    """Brute force over N: the global top-N of the live rows' survival, then each row's first draft outside."""
    a, b, ovh = cost["a"], cost["b"], cost["ovh"]
    rows, n = surv.shape
    index = [i for i, x in enumerate(live) if x]
    r, f = len(index), layer / num_layers
    flat = [(float(surv[i, j]), i, j) for i in index for j in range(n)]
    order = sorted(range(len(flat)), key=lambda t: -flat[t][0])  # stable: ties keep (row, j) order
    fixed = a + ovh + b * f * rows * q + b * (1 - f) * (r + (rows - r) * finished_width)
    best, best_n = -1.0, 0
    for count in range(len(flat) + 1):
        value = (r + sum(flat[t][0] for t in order[:count])) / (fixed + b * (1 - f) * count)
        if value > best:
            best, best_n = value, count
    kept = {(flat[t][1], flat[t][2]) for t in order[:best_n]}
    widths = []
    for i in range(rows):
        out = [j for j in range(n) if (i, j) not in kept]
        widths.append(out[0] + 1 if out else q)
    return widths, best_n


def _drafted(cut, b, q=16, v=50):
    logits = torch.randn(b, q - 1, v)
    cut.drafted(logits, torch.cat([torch.zeros(b, 1, dtype=torch.long), logits.argmax(-1)], 1))


def test_probe_price_rule_is_the_global_top_n(tmp_path):
    torch.manual_seed(1)
    cut = _probe(tmp_path, rule="price", cost=COST)
    for b, live in ((5, [True] * 5), (6, [True, False, True, True, False, True]), (32, [True] * 20 + [False] * 12)):
        _drafted(cut, b)
        hidden = torch.randn(b, 16, 8) * 3
        surv = cut.survival(cut.scores(hidden))
        assert (surv[:, 1:] <= surv[:, :-1]).all()  # monotone: a top-N is a prefix of every row
        got = cut._widths(hidden, live=live, finished_width=1).tolist()
        want, _ = _price_reference(surv.numpy(), live, 16, cut.layer, cut.num_layers, 1, COST)
        assert [w for w, a in zip(got, live) if a] == [w for w, a in zip(want, live) if a]
        assert all(w == 1 for w, a in zip(got, live) if not a)  # finished rows: nothing kept (decide() overrides)
        assert all(1 <= w <= 16 for w in got)
        live_w = [w for w, a in zip(got, live) if a]
        assert min(live_w) < 16 and max(live_w) > 1  # a mixed case, not all or nothing


def test_probe_price_rule_cuts_more_as_tokens_cost_more(tmp_path):
    torch.manual_seed(2)
    hidden = torch.randn(32, 16, 8) * 3
    kept = []
    for b in (0.01, 0.1, 0.5, 5.0):
        cut = _probe(tmp_path, rule="price", cost=dict(COST, b=b))
        torch.manual_seed(3)
        _drafted(cut, 32)
        kept.append(sum(cut._widths(hidden).tolist()))
    assert kept == sorted(kept, reverse=True) and kept[0] > kept[-1]


def test_probe_price_rule_through_decide(tmp_path):
    torch.manual_seed(4)
    cut = _probe(tmp_path, rule="price", cost=COST)
    _drafted(cut, 4)
    live = [True, False, True, True]
    layout = cut.decide(torch.randn(4, 16, 8), live, 1, lambda w: list(w))
    assert layout[1] == 1 and cut.stats["steps"] == 1
    assert cut.describe()["cut_rule"] == "price" and cut.describe()["cost"] == COST
    no_live = cut.decide(torch.randn(4, 16, 8), [False] * 4, 1, lambda w: list(w))
    assert no_live == [1, 1, 1, 1]


def test_probe_rule_needs_its_cost(tmp_path):
    import pytest
    with pytest.raises(ValueError):
        _probe(tmp_path, rule="price")
    with pytest.raises(ValueError):
        _probe(tmp_path, cost=COST)
    with pytest.raises(ValueError):
        _probe(tmp_path, rule="price", cost=dict(COST, b=0.0))


def test_parse_probe_cost():
    import pytest
    from dflash import batch_sweep
    assert batch_sweep.parse_probe_cost("85.7, 0.19,4.1") == COST
    for bad in ("85.7,0.19", "a,b,c", "0,0.19,1", "85,0.19,-1", "85,inf,1"):
        with pytest.raises(ValueError):
            batch_sweep.parse_probe_cost(bad)


def _survival_probe(tmp_path, head="mlp", s_surv=0.3, d=8, k=4, hidden=6, **kw):
    """An export_probe_survival.py-shaped export: PCA-k + 8 drafter features, an MLP (or logistic) head."""
    from dflash import survival
    rng = np.random.default_rng(1)
    width = k + len(survival.DRAFTER_FEATURES)
    extra = {}
    if head == "mlp":
        for i, (a, b) in enumerate(((width, hidden), (hidden, hidden), (hidden, 1))):
            extra[f"mlp_w{i}"] = rng.standard_normal((a, b)).astype(np.float32)
            extra[f"mlp_b{i}"] = rng.standard_normal(b).astype(np.float32)
    path = tmp_path / f"surv_{head}.npz"
    np.savez(path, layer=3, num_layers=32, block_size=16, budget=0.02, lam=1.0, theta=0.0, s_surv=s_surv, head=head,
             n_drafter=len(survival.DRAFTER_FEATURES), mu=np.zeros(d, np.float32), med=np.float32(1.0),
             comps=rng.standard_normal((d, k)).astype(np.float32), mean=np.zeros(width, np.float32),
             std=np.ones(width, np.float32), beta=rng.standard_normal(width + 1), reproduces=False, **extra)
    return early_cut.ProbeCutter(path, "cpu", "cpu", **kw)


def test_probe_mlp_head_and_survival_rule(tmp_path):
    from dflash import survival
    torch.manual_seed(5)
    cut = _survival_probe(tmp_path, rule="survival")
    _drafted(cut, 6)
    hidden = torch.randn(6, 16, 8)
    # the MLP by hand on [PCA-k, drafter features]
    h = hidden[:, 1:15]
    x = torch.cat(((h - cut.mu) / cut.med @ cut.comps, survival.drafter_features(cut._draft, 16)), -1)
    z = x
    for i, (w, b) in enumerate(cut.mlp):
        z = z @ w + b
        z = torch.nn.functional.gelu(z) if i < 2 else z
    assert torch.allclose(cut.scores(hidden), z[..., 0], atol=1e-5)
    S = cut.survival(cut.scores(hidden))
    widths = cut._widths(hidden).tolist()
    for row in range(6):
        below = [j for j in range(1, 15) if S[row, j - 1] < cut.s_surv]
        assert widths[row] == (below[0] if below else 16)
    assert cut.describe()["head"] == "mlp" and "s_surv" in cut.describe()["rule"]
    # the price rule takes any head
    price = _survival_probe(tmp_path, rule="price", cost=COST)
    _drafted(price, 6)
    assert all(1 <= w <= 16 for w in price._widths(hidden).tolist())


def test_probe_survival_rule_needs_s_surv(tmp_path):
    import pytest
    with pytest.raises(ValueError):
        _probe(tmp_path, rule="survival")  # a shipped (theta-only) export
    logistic = _survival_probe(tmp_path, head="logistic", rule="survival")
    _drafted(logistic, 2)
    assert logistic.scores(torch.randn(2, 16, 8)).shape == (2, 14)


def test_faser_width_is_first_flagged_row_plus_one():
    torch.manual_seed(0)
    d, v, q = 6, 30, 16
    head = torch.nn.Linear(d, v, bias=False)
    cut = early_cut.FaserCutter(31, 5, torch.nn.Identity(), head)
    hidden = torch.randn(2, q, d)
    z = head(hidden[:, :q - 1])
    block = torch.zeros(2, q, dtype=torch.long)
    block[:, 1:] = z.argmax(-1)          # every draft the lens top-1: rank 0, never flagged
    block[1, 1 + 4] = z[1, 4].argmin()   # row 4's next draft ranks last: flagged
    cut.drafted(None, block)
    assert cut._widths(hidden).tolist() == [q, 5]


def test_draft_stats_kernel_matches_reference():
    import pytest
    from dflash import draft_stats
    if not torch.cuda.is_available():
        pytest.skip("CUDA kernel")
    torch.manual_seed(0)
    z = (torch.randn(37, 248320, device="cuda") * 3).bfloat16()
    z[0, 5] = z[0, 9] = z[0].max() + 1          # tied maximum: margin 0
    z[1, :1000] = -float("inf")                  # masked entries
    d = torch.randint(1000, 248320, (37,), device="cuda")
    got, ref = draft_stats.stats(z, d), draft_stats._reference(z, d)
    assert got[0, 2].item() == 0.0
    assert torch.allclose(got, ref, atol=1e-4, rtol=1e-5)


def test_draft_stats_kernel_on_another_device():
    """The kernel must run on the logits' card, not the current device (the 3-card target head)."""
    import pytest
    from dflash import draft_stats
    if torch.cuda.device_count() < 2:
        pytest.skip("two CUDA devices")
    torch.manual_seed(0)
    z = (torch.randn(8, 248320, device="cuda:1") * 3).bfloat16()
    d = z.argmax(-1)
    with torch.cuda.device(0):
        got = draft_stats.stats(z, d)
    assert torch.allclose(got, draft_stats._reference(z, d), atol=1e-4, rtol=1e-5)


def _engine_probe(tmp_path, hidden_size, layer, num_layers, block, rule, head="logistic", seed=0, **kw):
    """A probe export for the tiny CPU target (PCA of the real hidden size; random weights that do cut)."""
    from dflash import survival
    rng = np.random.default_rng(seed)
    k, n = 4, (len(survival.DRAFTER_FEATURES) if rule == "survival" or head == "mlp" else 5)
    width = k + n
    extra = dict(s_surv=0.95, head=head, n_drafter=n) if n == 8 else {}
    if head == "mlp":
        for i, (a, b) in enumerate(((width, 8), (8, 8), (8, 1))):
            extra[f"mlp_w{i}"] = rng.standard_normal((a, b)).astype(np.float32)
            extra[f"mlp_b{i}"] = rng.standard_normal(b).astype(np.float32)
    path = tmp_path / f"engine_{rule}_{head}.npz"
    np.savez(path, layer=layer, num_layers=num_layers, block_size=block, budget=0.02, lam=1.0, theta=0.0,
             mu=np.zeros(hidden_size, np.float32), med=np.float32(1.0),
             comps=rng.standard_normal((hidden_size, k)).astype(np.float32), mean=np.zeros(width, np.float32),
             std=np.ones(width, np.float32), beta=rng.standard_normal(width + 1), reproduces=False, **extra)
    return early_cut.ProbeCutter(path, "cpu", "cpu", rule=rule, **kw)


def test_probe_rules_are_lossless_in_the_engine(tmp_path):
    """The split verify with the probe at L_e under each rule: the run stays the AR output, the widths vary."""
    from test_dcut import EOS, _dcut_setup
    from dflash.oracle import OracleBatchEngine
    target, draft, prompts, reference = _dcut_setup("qwen3.5")
    block, layer = 6, 1
    config = target.config
    for rule, head, kw in (("theta", "logistic", {}), ("survival", "mlp", {}),
                           ("price", "logistic", dict(cost=dict(a=1.0, b=2.0, ovh=0.5)))):
        cutter = _engine_probe(tmp_path, config.hidden_size, layer, config.num_hidden_layers, block, rule, head, **kw)
        engine = OracleBatchEngine(target, draft, eos_ids=[EOS], exit_layer=layer)
        result = engine.run_batch(prompts, 30, block, verify="split", cutter=cutter)
        assert result["tokens"] == reference, rule
        widths = {w for s in result["steps"] for w, a in zip(s["verify_widths"], s["active_rows"]) if a}
        assert len(widths) > 1, (rule, widths)
        assert result["early_cut"]["cut_rule"] == rule and result["early_cut"]["steps"] == len(result["steps"])
