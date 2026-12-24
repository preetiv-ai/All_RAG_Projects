"""RAG evaluation dashboard: streamlit run app.py"""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ragdash.metrics import CUTOFFS, METRICS
from ragdash.report import VERDICTS, Report
from ragdash.strategies import NAMES

st.set_page_config("RAG evaluation dashboard", ":material/target:", layout="wide")
DARK = st.context.theme.type == "dark"
INK, SOFT, LINE, SURFACE, MAIN = (("#e9f0ea", "#a3b5ae", "#2b433c", "#0c1a17", "#8fdcb0") if DARK
                                  else ("#10211d", "#52625d", "#d3dbd2", "#ffffff", "#00463c"))
SERIES = dict(zip(NAMES, ("#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b") if DARK
                  else ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac")))
VERDICT = dict(zip(VERDICTS, ("#0aac23", "#fbb315", "#dc3c3d", "#6b7d76" if DARK else "#a9b6b0")))
VERDICT_LABEL = {"correct": "Correct", "partly": "Partly right", "wrong": "Wrong", "no answer": "Said it could not find it"}


@st.cache_resource
def report():
    return Report()


@st.cache_data
def ranges(metric, k, sets):
    return {name: report().interval(name, metric, k, sets) for name in NAMES}


@st.cache_data
def lead(first, second, metric, k, sets):
    return report().lead(first, second, metric, k, sets)


def show(figure, height, key):
    figure.update_layout(height=height, margin=dict(l=0, r=0, t=8, b=0), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                         font=dict(color=INK, size=14, family="'Inter Tight', system-ui, sans-serif"), legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0, title=None, traceorder="normal"),
                         hoverlabel=dict(bgcolor=SURFACE, font_color=INK, bordercolor=LINE))
    figure.update_xaxes(gridcolor=LINE, zeroline=False, tickfont_color=SOFT, title_font_color=SOFT, fixedrange=True, automargin=True)
    figure.update_yaxes(gridcolor=LINE, zeroline=False, fixedrange=True, automargin=True)
    st.plotly_chart(figure, theme=None, key=key, config={"displayModeBar": False})


def number(value, metric):
    return f"{value:.2f}" if metric == "mrr" else f"{value:.0%}"


r = report()
st.title("RAG evaluation dashboard")
st.write(f"Five ways to search, asked the same {len(r.questions)} questions about {len(r.sets)} sets of documents. "
         "Every question has a known answer passage, so each search can be marked right or wrong.")

with st.container(horizontal=True, vertical_alignment="bottom"):
    picked = st.multiselect("Documents", list(r.sets), format_func=lambda s: r.sets[s]["name"], placeholder="All six")
    metric = st.selectbox("Measure", list(METRICS), format_func=METRICS.get, width=340)
    k = st.segmented_control("Results counted", CUTOFFS, default=5, required=True, format_func=lambda n: f"Top {n}")
sets = tuple(s for s in r.sets if not picked or s in picked)

search, answers, explore, method = st.tabs(["Search results", "Answers", "Question by question", "How it was tested"])

with search:
    order = r.ranking(metric, k, sets)
    (best, top), (second, _) = order[:2]
    gap, low, high = lead(best, second, metric, k, sets)
    clear = low > 0
    st.subheader(f"{NAMES[best]} did best, at {number(top, metric)}" if clear else f"{NAMES[best]} and {NAMES[second]} are too close to separate")
    st.caption(f"{METRICS[metric]}, top {k}. Each set of documents counts equally. Lines show the 95% range. "
               + ("" if clear else f"{NAMES[best]} is ahead by {f'{gap:.2f}' if metric == 'mrr' else f'{gap * 100:.1f} points'}, which could be chance with this many questions."))
    spread = ranges(metric, k, sets)
    names = [n for n, _ in reversed(order)]
    figure = go.Figure(go.Scatter(
        x=[dict(order)[n] for n in names], y=[NAMES[n] for n in names], mode="markers+text", marker=dict(size=13, color=MAIN),
        text=[number(dict(order)[n], metric) for n in names], textposition="top center", textfont_color=INK, cliponaxis=False,
        error_x=dict(array=[spread[n][1] - dict(order)[n] for n in names], arrayminus=[dict(order)[n] - spread[n][0] for n in names],
                     color=MAIN, thickness=2, width=0),
        customdata=[[number(v, metric) for v in spread[n]] for n in names],
        hovertemplate="<b>%{y}</b><br>%{text}, 95% range %{customdata[0]} to %{customdata[1]}<extra></extra>"))
    figure.update_xaxes(range=[0, 1.02], tickformat=".1f" if metric == "mrr" else ".0%")
    figure.update_yaxes(showgrid=False, range=[-.5, len(names) - .3])
    show(figure, 320, "main")

    st.subheader("Score by set of documents")
    table = [[r.average(n, metric, k, [s]) for n in NAMES] for s in sets]
    figure = go.Figure(go.Heatmap(
        z=table, x=[n.replace(" + reranker", "<br>reranked") for n in NAMES.values()], y=[r.sets[s]["name"] for s in sets], zmin=0, zmax=1, xgap=2, ygap=2, showscale=False,
        colorscale=[[0, "#142722"], [1, "#2f8f6b"]] if DARK else [[0, "#f2f5ee"], [1, "#00705c"]],
        hovertemplate="<b>%{y}</b><br>%{x}: %{customdata}<extra></extra>", customdata=[[number(v, metric) for v in row] for row in table]))
    for y, row in enumerate(table):
        for x, v in enumerate(row):
            win = v == max(row)
            figure.add_annotation(x=x, y=y, text=f"<b><u>{number(v, metric)}</u></b>" if win else number(v, metric), showarrow=False,
                                  font=dict(size=15, color=INK if DARK or v < .55 else "#ffffff"))
    figure.update_xaxes(side="top", showgrid=False, ticks="", tickangle=0, tickfont_size=12)
    figure.update_yaxes(autorange="reversed", showgrid=False, ticks="")
    show(figure, 70 + 50 * len(sets), "sets")
    st.caption("The best score in each row is bold and underlined.")

    left, right = st.columns(2, gap="large")
    with left:
        st.subheader("Reading more results")
        figure = go.Figure([go.Scatter(x=[str(c) for c in CUTOFFS], y=[r.average(n, metric, c, sets) for c in CUTOFFS], name=NAMES[n],
                                       mode="lines+markers", line=dict(color=SERIES[n], width=2), marker=dict(size=9, line=dict(color=SURFACE, width=2)),
                                       hovertemplate="%{y:.2f}" if metric == "mrr" else "%{y:.0%}") for n in NAMES])
        figure.update_layout(hovermode="x unified")
        figure.update_xaxes(title="Results counted", showgrid=False, type="category")
        figure.update_yaxes(range=[0, 1.02], tickformat=".1f" if metric == "mrr" else ".0%", tickfont_color=SOFT)
        show(figure, 380, "cutoffs")
    with right:
        st.subheader("Score and speed")
        st.dataframe(pd.DataFrame([{
            "Search": NAMES[n], "Score": number(v, metric), "95% range": f"{number(spread[n][0], metric)} to {number(spread[n][1], metric)}",
            "Time per question": f"{ms:,.0f} ms" if (ms := sum(r.sets[s]["ms"][n] for s in sets) / len(sets)) >= 1 else "under 1 ms"} for n, v in order]), hide_index=True)
        st.caption("Time is the middle value per set of documents, averaged, on a 4-core machine with no graphics card. "
                   "Reranking reads 25 results closely for every question, which is why it takes longer.")

with answers:
    judged = r.judged(sets)
    if not judged:
        st.info("No answers have been judged yet. The README shows how to run this step.")
    else:
        counts = {n: r.verdicts(n, sets) for n in r.judged_strategies}
        by_right = sorted(counts, key=lambda n: counts[n]["correct"])
        (a, b), (c, d) = r.correct_by_evidence(sets)
        st.subheader("What a model answered from the results")
        st.caption(f"A small model ({r.model}) answered {len(judged)} of the questions from the top five results of three searches. "
                   f"{r.judge} graded each answer against the known evidence.")
        one, two = st.columns(2)
        one.metric("Correct when all the evidence was found", f"{a / b:.0%}" if b else "–", help=f"{a} of {b} answers")
        two.metric("Correct when some was missing", f"{c / d:.0%}" if d else "–", help=f"{c} of {d} answers")
        figure = go.Figure([go.Bar(
            y=[NAMES[n] for n in by_right], x=[counts[n][v] for n in by_right], name=VERDICT_LABEL[v], orientation="h", width=.45,
            marker=dict(color=VERDICT[v], line=dict(color=SURFACE, width=2)), text=[counts[n][v] or "" for n in by_right],
            textposition="inside", insidetextanchor="middle", textangle=0, textfont_color="#ffffff" if v in ("wrong",) else "#10211d",
            hovertemplate="%{y}<br>%{x} of " + str(len(judged)) + "<extra>" + VERDICT_LABEL[v] + "</extra>") for v in VERDICTS])
        figure.update_layout(barmode="stack")
        figure.update_xaxes(title="Answers", range=[0, len(judged)], showgrid=False)
        show(figure, 340, "verdicts")

with explore:
    rows = [r.questions[i] for i in r.questions if r.questions[i]["set"] in sets]
    with st.container(horizontal=True, vertical_alignment="bottom"):
        which = st.selectbox("Show questions where", ["the searches disagree", "every search failed", "every search worked", "anything happened"], width=320)
        only = st.toggle("Only questions with judged answers", disabled=not r.answers)
    hits = {q["id"]: {n: None not in q["ranks"][n] and max(q["ranks"][n]) <= k for n in NAMES} for q in rows}
    keep = {"the searches disagree": lambda h: 0 < sum(h) < len(h), "every search failed": lambda h: not any(h),
            "every search worked": all, "anything happened": lambda h: True}[which]
    rows = [q for q in rows if keep(list(hits[q["id"]].values())) and (not only or q["id"] in r.answers)]
    if not rows:
        st.info("No questions match. Try another choice above.")
    else:
        st.caption(f"{len(rows)} questions. A tick means all the evidence was in the top {k}. Click a row to look inside.")
        chosen = st.dataframe(pd.DataFrame([{"Question": q["question"], "Documents": r.sets[q["set"]]["name"],
                                             **{NAMES[n]: "✓" if hits[q["id"]][n] else "–" for n in NAMES}} for q in rows]),
                              hide_index=True, height=300, on_select="rerun", selection_mode="single-row",
                              key=f"rows-{which}-{only}-{k}-{'-'.join(sets)}", column_config={"Question": st.column_config.TextColumn(width="large")})
        picks = [n for n in chosen.selection.rows if n < len(rows)]
        q = rows[picks[0] if picks else 0]
        passages = r.sets[q["set"]]["passages"]
        gold = {i for need in q["gold"] for i in need}
        st.subheader(q["question"])
        if q["answer"]:
            st.write(f"**Known answer:** {q['answer']}")
        with st.expander(f"The evidence ({len(q['gold'])} {'passage' if len(q['gold']) == 1 else 'passages'} needed)"):
            for need in q["gold"]:
                st.markdown(f"**{passages[str(need[0])]['title']}**")
                st.text(passages[str(need[0])]["text"])
        name = st.segmented_control("Search used", list(NAMES), default="hybrid_rerank", required=True, format_func=NAMES.get)
        if name in r.answers.get(q["id"], {}):
            a = r.answers[q["id"]][name]
            st.markdown(f"**The model's answer:** {a['answer']}  \n**Grade:** {VERDICT_LABEL[a['verdict']]}{'. ' + a['reason'] if a['reason'] else ''}")
        for n, i in enumerate(q["top"][name], 1):
            right = i in gold or n in q["ranks"][name]
            with st.expander(f"{n}. {passages[str(i)]['title']}", icon=":material/check_circle:" if right else None):
                st.text(passages[str(i)]["text"])
        if not q["top"][name]:
            st.write("This search found nothing.")

with method:
    st.subheader("The documents and questions")
    st.dataframe(pd.DataFrame([{"Documents": s["name"], "What it tests": s["about"], "Questions": len(s["questions"]), "Passages searched": s["size"]}
                               for s in r.sets.values()]), hide_index=True)
    st.subheader("The five searches")
    st.markdown(f"""
- **Keyword** matches words, ignoring endings (BM25).
- **Meaning** compares sentence embeddings from `{r.search['embedder']}`.
- **Hybrid** merges the keyword and meaning lists by rank.
- **Keyword + reranker** and **Hybrid + reranker** take the best {r.search['pool']} results, and a second model (`{r.search['reranker']}`) reads each one next to the question and reorders them.

All five use their usual default settings on every set of documents. None was tuned on these questions.
""")
    st.subheader("The measures")
    st.markdown("""
- **All evidence found:** the question counts only if every passage it needs is in the results. A question that chains three facts needs three passages.
- **Share of evidence found:** gives part marks when some of the passages are there.
- **MRR:** 1 if the first right passage is at the top, 0.5 if it is second, 0.33 if third, and so on.
""")
    st.subheader("What this cannot tell you")
    st.markdown("""
- The question sets are small, so differences of a few points are often chance. The 95% ranges show how much.
- The questions, apart from the Wikipedia ones, were written with AI help for these projects. Real users ask messier questions.
- The answers were graded by an AI model, not by a person, and only for three of the five searches.
- The scores compare these five setups. They are not the scores of the projects the documents came from, which have their own tuning.
""")
