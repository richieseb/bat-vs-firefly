"""
NIC project: Bat Algorithm vs Firefly Algorithm
Interactive Plotly Dash dashboard: (1) live 2D simulation, (2) statistical benchmark comparison.

Run:   python app.py      then open http://127.0.0.1:8050

Both algorithms work in a normalised search space [0, 1]^d (mapped to each benchmark's real
bounds only when the function is evaluated), and both get the same number of function
evaluations: population x (iterations + 1).
"""
import threading
import time
import traceback
import uuid
from functools import wraps

import numpy as np
import plotly.graph_objects as go
from dash import Dash, Input, Output, State, ctx, dash_table, dcc, html, no_update
from scipy.stats import mannwhitneyu

# ===================================================================== 1. BENCHMARKS ==
def sphere(X): return (X ** 2).sum(1)
def rosenbrock(X): return (100 * (X[:, 1:] - X[:, :-1] ** 2) ** 2 + (1 - X[:, :-1]) ** 2).sum(1)
def rastrigin(X): return 10 * X.shape[1] + (X ** 2 - 10 * np.cos(2 * np.pi * X)).sum(1)
def ackley(X):
    d = X.shape[1]
    return (-20 * np.exp(-0.2 * np.sqrt((X ** 2).sum(1) / d))
            - np.exp(np.cos(2 * np.pi * X).sum(1) / d) + 20 + np.e)
def griewank(X):
    i = np.arange(1, X.shape[1] + 1)
    return 1 + (X ** 2).sum(1) / 4000 - np.prod(np.cos(X / np.sqrt(i)), axis=1)

FUNCS = {
    "Sphere": (sphere, -5.12, 5.12, "Unimodal"),
    "Rosenbrock": (rosenbrock, -5.0, 10.0, "Unimodal (narrow valley)"),
    "Rastrigin": (rastrigin, -5.12, 5.12, "Multimodal"),
    "Ackley": (ackley, -32.768, 32.768, "Multimodal"),
    "Griewank": (griewank, -600.0, 600.0, "Multimodal"),
}

class Problem:
    def __init__(self, name, dim):
        self.name, self.dim = name, dim
        self.f, self.lb, self.ub, self.kind = FUNCS[name]
    def decode(self, U): return self.lb + U * (self.ub - self.lb)
    def evaluate(self, U): return self.f(self.decode(U))

# ===================================================================== 2. ALGORITHMS ==

def bat(p, n, iters, rng, fmin=0.0, fmax=2.0, A0=1.0, r0=0.5, alpha=0.9, gamma=0.9, track=False):
    d = p.dim
    X = rng.random((n, d)); V = np.zeros((n, d))
    fit = p.evaluate(X)
    A = np.full(n, A0); r = np.full(n, r0)
    b = fit.argmin(); best, bestf = X[b].copy(), fit[b]
    hist = [bestf]; pos = [p.decode(X)] if track else None
    for t in range(1, iters + 1):
        Fq = fmin + (fmax - fmin) * rng.random((n, 1))
        V = np.clip(V + (X - best) * Fq, -0.5, 0.5)
        Xn = np.clip(X + V, 0, 1)
        walk = rng.random(n) > r
        k = int(walk.sum())
        if k:
            Xn[walk] = np.clip(best + 0.1 * rng.uniform(-1, 1, (k, d)) * A.mean(), 0, 1)
        fn = p.evaluate(Xn)
        acc = (fn <= fit) & (rng.random(n) < A)
        X[acc], fit[acc] = Xn[acc], fn[acc]
        A[acc] *= alpha
        r[acc] = r0 * (1 - np.exp(-gamma * t))
        j = fn.argmin()
        if fn[j] < bestf:
            best, bestf = Xn[j].copy(), fn[j]
        hist.append(bestf)
        if track: pos.append(p.decode(X))
    return bestf, np.array(hist), pos

def firefly(p, n, iters, rng, alpha0=0.5, beta0=1.0, gamma=1.0, track=False):
    d = p.dim
    X = rng.random((n, d)); fit = p.evaluate(X)
    b = fit.argmin(); bestf = fit[b]
    hist = [bestf]; pos = [p.decode(X)] if track else None
    for t in range(1, iters + 1):
        alpha = alpha0 * 0.01 ** (t / iters)
        I = fit.copy()
        for j in range(n):
            m = I[j] < I
            k = int(m.sum())
            if not k: continue
            r2 = ((X[m] - X[j]) ** 2).mean(1)
            beta = beta0 * np.exp(-gamma * r2)
            X[m] += beta[:, None] * (X[j] - X[m]) + alpha * (rng.random((k, d)) - 0.5)
        ib = I.argmin()
        X[ib] += alpha * (rng.random(d) - 0.5)
        X = np.clip(X, 0, 1)
        fit = p.evaluate(X)
        j = fit.argmin()
        if fit[j] < bestf: bestf = fit[j]
        hist.append(bestf)
        if track: pos.append(p.decode(X))
    return bestf, np.array(hist), pos


ALGOS = ("Bat", "Firefly")
COL = {"Bat": "#e4572e", "Firefly": "#2a9d8f"}
OPTIMUM = {"Rosenbrock": (1.0, 1.0)}  # every other function has its minimum at the origin

PARAMS = {  # id: (label, default, min, max)
    "fmin": ("Bat: min frequency", 0.0, 0.0, 10.0),
    "fmax": ("Bat: max frequency", 2.0, 0.0, 10.0),
    "A0": ("Bat: initial loudness A0", 1.0, 0.01, 10.0),
    "r0": ("Bat: pulse rate r0", 0.5, 0.0, 1.0),
    "ba-alpha": ("Bat: loudness decay alpha", 0.9, 0.5, 0.999),
    "ba-gamma": ("Bat: pulse rate gain gamma", 0.9, 0.01, 10.0),
    "fa-alpha": ("Firefly: randomness alpha", 0.5, 0.0, 2.0),
    "fa-beta": ("Firefly: attractiveness beta0", 1.0, 0.0, 5.0),
    "fa-gamma": ("Firefly: light absorption gamma", 1.0, 0.0, 50.0),
}
PARAM_STATES = [State(k, "value") for k in PARAMS]


def clamp(v, lo, hi):
    return max(lo, min(hi, v))


def read_params(vals):
    out = {}
    for (k, (_, default, lo, hi)), v in zip(PARAMS.items(), vals):
        out[k] = default if v is None else clamp(float(v), lo, hi)
    out["fmax"] = max(out["fmax"], out["fmin"])
    return out


def run_algo(name, prob, n, iters, rng, P, track=False):
    if name == "Bat":
        return bat(prob, n, iters, rng, P["fmin"], P["fmax"], P["A0"], P["r0"],
                   P["ba-alpha"], P["ba-gamma"], track)
    return firefly(prob, n, iters, rng, P["fa-alpha"], P["fa-beta"], P["fa-gamma"], track)


# ========================================================================= 3. FIGURES ==

def sim_figure(prob, res, pop, iters):
    lb, ub = prob.lb, prob.ub
    g = np.linspace(lb, ub, 140)
    XX, YY = np.meshgrid(g, g)
    Z = np.log10(1 + prob.f(np.c_[XX.ravel(), YY.ravel()])).reshape(XX.shape)
    opt = OPTIMUM.get(prob.name, (0.0, 0.0))

    def pts(a, t):
        P_ = res[a][2][t]
        return P_[:, 0], P_[:, 1]

    style = {"Bat": dict(symbol="diamond", color=COL["Bat"]), "Firefly": dict(symbol="circle", color=COL["Firefly"])}
    traces = [go.Contour(x=g, y=g, z=Z, colorscale="Greys", showscale=False, line_width=0,
                         hoverinfo="skip", ncontours=30)]
    for a in ALGOS:
        x, y = pts(a, 0)
        traces.append(go.Scatter(x=x, y=y, mode="markers", name=a,
                                 marker=dict(size=10, line=dict(color="black", width=1.2), **style[a])))
    traces.append(go.Scatter(x=[opt[0]], y=[opt[1]], mode="markers", name="Global optimum",
                             marker=dict(symbol="star", size=16, color="gold", line=dict(color="black", width=1.2))))

    def title(t):
        return (f"{prob.name}: iteration {t}/{iters} | best so far: "
                f"Bat {res['Bat'][1][t]:.3g}, Firefly {res['Firefly'][1][t]:.3g}")

    frames = []
    for t in range(iters + 1):
        frames.append(go.Frame(
            name=str(t), traces=[1, 2],
            data=[go.Scatter(x=pts(a, t)[0], y=pts(a, t)[1]) for a in ALGOS],
            layout=go.Layout(title_text=title(t))))

    every = max(1, iters // 10)
    steps = [dict(method="animate", label=str(t) if t % every == 0 else "",
                  args=[[str(t)], dict(mode="immediate", frame=dict(duration=0, redraw=True),
                                       transition=dict(duration=0))]) for t in range(iters + 1)]
    fig = go.Figure(data=traces, frames=frames)
    fig.update_layout(
        title=title(0), template="plotly_white", height=600, margin=dict(t=60, b=10),
        xaxis=dict(range=[lb, ub], title="x1"), yaxis=dict(range=[lb, ub], title="x2", scaleanchor="x"),
        legend=dict(orientation="h", y=-0.08),
        updatemenus=[dict(type="buttons", direction="left", x=0.0, y=-0.18, buttons=[
            dict(label="Play", method="animate",
                 args=[None, dict(frame=dict(duration=90, redraw=True), fromcurrent=True,
                                  transition=dict(duration=0))]),
            dict(label="Pause", method="animate",
                 args=[[None], dict(mode="immediate", frame=dict(duration=0, redraw=False),
                                    transition=dict(duration=0))])])],
        sliders=[dict(active=0, steps=steps, x=0.15, len=0.85, y=-0.1,
                      currentvalue=dict(prefix="Iteration: "), ticklen=0)])
    return fig


def empty_fig(msg=""):
    f = go.Figure().update_layout(template="plotly_white", margin=dict(t=40, b=30))
    if msg:
        f.add_annotation(text=msg, showarrow=False, font=dict(size=14, color="gray"))
        f.update_xaxes(visible=False).update_yaxes(visible=False)
    return f


def fig_convergence(entry, pop, fname):
    fig = go.Figure()
    for a in ALGOS:
        d = entry[a]
        x = pop * (np.arange(len(d["med"])) + 1)
        q1 = np.maximum(d["q1"], 1e-300)
        q3 = np.maximum(d["q3"], 1e-300)
        fig.add_trace(go.Scatter(x=np.r_[x, x[::-1]], y=np.r_[q3, q1[::-1]], fill="toself",
                                 fillcolor=COL[a], opacity=0.15, line=dict(width=0),
                                 hoverinfo="skip", showlegend=False))
        fig.add_trace(go.Scatter(x=x, y=np.maximum(d["med"], 1e-300), name=a,
                                 line=dict(color=COL[a], width=2.5)))
    fig.update_layout(title=f"{fname}: convergence (median, IQR band)", template="plotly_white",
                      xaxis_title="Function evaluations", yaxis_title="Best fitness (log scale)",
                      yaxis_type="log", margin=dict(t=50, b=40), legend=dict(orientation="h", y=-0.2))
    return fig


def fig_box(entry, fname):
    fig = go.Figure()
    for a in ALGOS:
        fig.add_trace(go.Box(y=np.maximum(entry[a]["final"], 1e-300), name=a, marker_color=COL[a],
                             boxpoints="all", jitter=0.4, pointpos=0))
    fig.update_layout(title=f"{fname}: final fitness over runs", template="plotly_white",
                      yaxis_title="Final best fitness (log scale)", yaxis_type="log",
                      showlegend=False, margin=dict(t=50, b=40))
    return fig


def fig_time(res):
    names = list(res)
    fig = go.Figure()
    for a in ALGOS:
        fig.add_trace(go.Bar(x=names, y=[np.mean(res[n][a]["time"]) for n in names], name=a,
                             marker_color=COL[a]))
    fig.update_layout(title="Average runtime per run (seconds)", barmode="group",
                      template="plotly_white", margin=dict(t=50, b=40),
                      legend=dict(orientation="h", y=-0.2))
    return fig


# ========================================================================== 4. LAYOUT ==

def num(id_, label, value, lo=None, hi=None, step="any", width="100%"):
    return html.Div([html.Label(label, style={"fontSize": "12px", "display": "block"}),
                     dcc.Input(id=id_, type="number", value=value, min=lo, max=hi, step=step,
                               debounce=False, style={"width": width, "marginBottom": "6px"})],
                    style={"marginRight": "12px"})


app = Dash(__name__)
app.title = "Bat vs Firefly"
server = app.server  # for gunicorn

sidebar = html.Div(
    [html.H3("Algorithm parameters"), html.H4("Bat Algorithm", style={"color": COL["Bat"]})]
    + [num(k, PARAMS[k][0], PARAMS[k][1], PARAMS[k][2], PARAMS[k][3]) for k in list(PARAMS)[:6]]
    + [html.H4("Firefly Algorithm", style={"color": COL["Firefly"]})]
    + [num(k, PARAMS[k][0], PARAMS[k][1], PARAMS[k][2], PARAMS[k][3]) for k in list(PARAMS)[6:]],
    style={"width": "230px", "padding": "15px", "background": "#f4f4f4", "height": "100vh",
           "overflowY": "auto", "position": "sticky", "top": 0, "boxSizing": "border-box"})

row = {"display": "flex", "flexWrap": "wrap", "alignItems": "flex-end", "gap": "4px"}
btn = {"padding": "8px 16px", "fontWeight": "bold", "marginBottom": "6px"}

main = html.Div([
    html.H2("Bat Algorithm vs Firefly Algorithm"),
    html.P("Both algorithms get the same number of function evaluations: population × (iterations + 1)."),

    html.H3("1. Live simulation (2D)"),
    html.Div([
        html.Div([html.Label("Function", style={"fontSize": "12px", "display": "block"}),
                  dcc.Dropdown(id="sim-func", options=list(FUNCS), value="Rastrigin", clearable=False,
                               style={"width": "160px"})], style={"marginRight": "12px"}),
        num("sim-pop", "Population", 20, 4, 200, 1, "90px"),
        num("sim-iters", "Iterations", 60, 5, 300, 1, "90px"),
        num("sim-seed", "Seed", 1, 0, 99999, 1, "90px"),
        html.Button("Run simulation", id="sim-run", n_clicks=0, style=btn),
    ], style=row),
    html.Div(id="sim-status", style={"fontWeight": "bold", "margin": "6px 0"}),
    dcc.Loading(dcc.Graph(id="sim-graph", figure=empty_fig("Loading simulation..."))),

    html.H3("2. Benchmark comparison (statistical)"),
    html.Div([
        html.Div([html.Label("Functions", style={"fontSize": "12px", "display": "block"}),
                  dcc.Checklist(id="bench-funcs", options=list(FUNCS), value=list(FUNCS), inline=True,
                                inputStyle={"marginLeft": "10px", "marginRight": "3px"})],
                 style={"marginRight": "16px"}),
        num("bench-dim", "Dimension", 10, 2, 100, 1, "80px"),
        num("bench-runs", "Runs", 20, 3, 100, 1, "70px"),
        num("bench-pop", "Population", 30, 4, 300, 1, "90px"),
        num("bench-iters", "Iterations", 200, 5, 1000, 1, "90px"),
        html.Button("Run comparison", id="bench-run", n_clicks=0, style=btn),
    ], style=row),
    html.Div(id="bench-progress"),
    html.Div(id="bench-summary", children="Press Run comparison."),
    html.Div([html.Label("Show charts for: ", style={"marginRight": "8px"}),
              dcc.Dropdown(id="bench-func", options=[], clearable=False, style={"width": "180px"})],
             style={"display": "flex", "alignItems": "center", "margin": "12px 0"}),
    html.Div([dcc.Graph(id="g-conv", figure=empty_fig(), style={"width": "50%"}),
              dcc.Graph(id="g-box", figure=empty_fig(), style={"width": "50%"})], style={"display": "flex"}),
    dcc.Graph(id="g-time", figure=empty_fig()),
    dcc.Store(id="bench-store"),
    dcc.Store(id="bench-job"),
    dcc.Interval(id="bench-timer", interval=1000, disabled=True),
], style={"flex": 1, "padding": "15px 25px", "minWidth": 0})

app.layout = html.Div([sidebar, main], style={"display": "flex", "fontFamily": "sans-serif"})


# ======================================================================== 5. CALLBACKS ==

def guarded(n_out):
    """If a callback fails, show the traceback on the page (first output must be a Div)."""
    def deco(fn):
        @wraps(fn)
        def inner(*a):
            try:
                return fn(*a)
            except Exception:
                msg = html.Div([html.H4("Something went wrong. Send a screenshot of this box:",
                                        style={"color": "crimson"}),
                                html.Pre(traceback.format_exc(),
                                         style={"whiteSpace": "pre-wrap", "background": "#fee", "padding": "8px"})])
                return (msg,) + (no_update,) * (n_out - 1)
        return inner
    return deco


@app.callback(Output("sim-status", "children"), Output("sim-graph", "figure"),
              Input("sim-run", "n_clicks"), State("sim-func", "value"), State("sim-pop", "value"),
              State("sim-iters", "value"), State("sim-seed", "value"), *PARAM_STATES)
@guarded(2)
def simulate(_, fname, pop, iters, seed, *pv):
    P = read_params(pv)
    fname = fname if fname in FUNCS else "Rastrigin"
    pop, iters = int(clamp(pop or 20, 4, 200)), int(clamp(iters or 60, 5, 300))
    seed = int(seed or 0)
    prob = Problem(fname, 2)
    res = {a: run_algo(a, prob, pop, iters, np.random.default_rng(seed), P, track=True) for a in ALGOS}
    b, f = res["Bat"][0], res["Firefly"][0]
    verdict = "Firefly found the better solution." if f < b else "Bat found the better solution." if b < f else "Tie."
    status = f"Final best after {pop * (iters + 1)} evaluations each: Bat {b:.3e} | Firefly {f:.3e}. {verdict}"
    return status, sim_figure(prob, res, pop, iters)


def sci(v):
    return f"{v:.3e}"


JOBS = {}  # job_id -> progress/result dict (kept in server memory; run gunicorn with ONE worker)


def build_summary(res, funcs, dim, runs, pop, iters):
    rows, wins = [], {"Bat": 0, "Firefly": 0, "Tie": 0}
    for fname in funcs:
        e = res[fname]
        mb, mf = np.mean(e["Bat"]["final"]), np.mean(e["Firefly"]["final"])
        winner = ("Firefly" if mf < mb else "Bat") if e["p"] < 0.05 else "Tie"
        wins[winner] += 1
        rows.append({"Function": fname, "Type": FUNCS[fname][3],
                     "Bat mean": sci(mb), "Bat std": sci(np.std(e["Bat"]["final"])),
                     "Firefly mean": sci(mf), "Firefly std": sci(np.std(e["Firefly"]["final"])),
                     "p-value": f"{e['p']:.4f}", "Winner": winner})
    tb = np.mean([np.mean(res[f]["Bat"]["time"]) for f in funcs])
    tf = np.mean([np.mean(res[f]["Firefly"]["time"]) for f in funcs])
    overall = (f"Overall ({len(funcs)} functions, p < 0.05, lower mean wins): "
               f"Firefly wins {wins['Firefly']}, Bat wins {wins['Bat']}, ties {wins['Tie']}. "
               f"Average runtime per run: Bat {tb:.3f} s, Firefly {tf:.3f} s "
               f"(Firefly is {tf / tb:.1f}x slower).")
    return html.Div([
        html.P(f"Setting: dimension {dim}, {runs} independent runs, population {pop}, "
               f"{iters} iterations ({pop * (iters + 1)} evaluations per run)."),
        dash_table.DataTable(rows, [{"name": c, "id": c} for c in rows[0]],
                             style_header={"fontWeight": "bold"}, style_cell={"textAlign": "center", "padding": "6px"},
                             style_data_conditional=[
                                 {"if": {"filter_query": '{Winner} = "Firefly"', "column_id": "Winner"},
                                  "backgroundColor": COL["Firefly"], "color": "white"},
                                 {"if": {"filter_query": '{Winner} = "Bat"', "column_id": "Winner"},
                                  "backgroundColor": COL["Bat"], "color": "white"}]),
        html.P(overall, style={"fontWeight": "bold", "marginTop": "8px"}),
    ])


def benchmark_worker(job, funcs, dim, runs, pop, iters, P):
    """Runs in a background thread so the web request returns immediately."""
    try:
        res = {}
        for fname in funcs:
            job["current"] = fname
            prob = Problem(fname, dim)
            entry = {}
            for a in ALGOS:
                H, fin, tt = [], [], []
                for r in range(runs):
                    rng = np.random.default_rng(10_000 + r)
                    t0 = time.perf_counter()
                    b, h, _ = run_algo(a, prob, pop, iters, rng, P)
                    tt.append(time.perf_counter() - t0)
                    H.append(h)
                    fin.append(float(b))
                    job["done"] += 1
                H = np.array(H)
                entry[a] = {"med": np.median(H, 0).tolist(), "q1": np.percentile(H, 25, 0).tolist(),
                            "q3": np.percentile(H, 75, 0).tolist(), "final": fin, "time": tt}
            try:
                p = float(mannwhitneyu(entry["Bat"]["final"], entry["Firefly"]["final"],
                                       alternative="two-sided").pvalue)
            except ValueError:  # all values identical
                p = 1.0
            entry["p"] = p
            res[fname] = entry
        job["result"] = {"res": res, "funcs": funcs, "dim": dim, "runs": runs, "pop": pop, "iters": iters}
    except Exception:
        job["error"] = traceback.format_exc()
    job["finished"] = True


def progress_div(done, total, current):
    pct = int(100 * done / max(total, 1))
    return html.Div([
        html.Div(f"Running... {pct}%  (now: {current or 'starting'})", style={"marginBottom": "4px"}),
        html.Div(html.Div(style={"width": f"{pct}%", "height": "100%", "background": COL["Firefly"]}),
                 style={"width": "100%", "maxWidth": "500px", "height": "14px", "background": "#ddd",
                        "borderRadius": "7px", "overflow": "hidden"}),
    ], style={"margin": "10px 0"})


@app.callback(Output("bench-progress", "children"), Output("bench-summary", "children"),
              Output("bench-store", "data"), Output("bench-func", "options"), Output("bench-func", "value"),
              Output("bench-timer", "disabled"), Output("bench-job", "data"),
              Input("bench-run", "n_clicks"), Input("bench-timer", "n_intervals"),
              State("bench-funcs", "value"), State("bench-dim", "value"), State("bench-runs", "value"),
              State("bench-pop", "value"), State("bench-iters", "value"), State("bench-job", "data"),
              *PARAM_STATES, prevent_initial_call=True)
@guarded(7)
def benchmark_controller(_clicks, _ticks, funcs, dim, runs, pop, iters, job_id, *pv):
    keep = no_update
    if ctx.triggered_id == "bench-run":  # ---- start a new background job
        P = read_params(pv)
        funcs = [f for f in (funcs or []) if f in FUNCS] or list(FUNCS)
        dim, runs = int(clamp(dim or 10, 2, 100)), int(clamp(runs or 20, 3, 100))
        pop, iters = int(clamp(pop or 30, 4, 300)), int(clamp(iters or 200, 5, 1000))
        job = {"done": 0, "total": len(funcs) * len(ALGOS) * runs, "current": "", "finished": False,
               "result": None, "error": None}
        new_id = uuid.uuid4().hex
        JOBS[new_id] = job
        while len(JOBS) > 20:
            JOBS.pop(next(iter(JOBS)))
        threading.Thread(target=benchmark_worker, args=(job, funcs, dim, runs, pop, iters, P),
                         daemon=True).start()
        return progress_div(0, job["total"], ""), "", None, [], None, False, new_id

    # ---- timer tick: report progress, or deliver the finished result
    job = JOBS.get(job_id)
    if job is None:
        return "Job not found (the server may have restarted). Please press Run comparison again.", keep, keep, keep, keep, True, keep
    if job["error"]:
        err = html.Div([html.H4("The benchmark failed. Send a screenshot of this box:", style={"color": "crimson"}),
                        html.Pre(job["error"], style={"whiteSpace": "pre-wrap", "background": "#fee", "padding": "8px"})])
        return err, keep, keep, keep, keep, True, keep
    if not job["finished"]:
        return progress_div(job["done"], job["total"], job["current"]), keep, keep, keep, keep, False, keep
    r = job["result"]
    summary = build_summary(r["res"], r["funcs"], r["dim"], r["runs"], r["pop"], r["iters"])
    data = {"cfg": {"pop": r["pop"], "iters": r["iters"]}, "res": r["res"]}
    opts = [{"label": f, "value": f} for f in r["funcs"]]
    return "", summary, data, opts, r["funcs"][0], True, keep


@app.callback(Output("g-conv", "figure"), Output("g-box", "figure"), Output("g-time", "figure"),
              Input("bench-func", "value"), Input("bench-store", "data"))
def charts(fname, data):
    if not data or fname not in data["res"]:
        return empty_fig(), empty_fig(), empty_fig()
    res = data["res"]
    return (fig_convergence(res[fname], data["cfg"]["pop"], fname), fig_box(res[fname], fname), fig_time(res))


if __name__ == "__main__":
    app.run(debug=True)  # debug=True shows callback errors in the browser; gunicorn ignores this
