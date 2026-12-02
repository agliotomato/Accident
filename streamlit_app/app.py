"""사고유형별 관련 조건 분석 서비스 (Streamlit).

실행:  streamlit run streamlit_app/app.py
"""
import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import analysis as A

st.set_page_config(page_title="사고유형별 관련 조건 분석", layout="wide")

MAIN, MUTED, REF, WARN = "#147d82", "#7b8794", "#b0bac4", "#b5651d"
FONT = "Malgun Gothic, Apple SD Gothic Neo, Noto Sans KR, sans-serif"


@alt.theme.register("accident", enable=True)
def theme():
    return alt.theme.ThemeConfig({"config": {
        "font": FONT, "view": {"stroke": None},
        "axis": {"labelFontSize": 12, "titleFontSize": 12, "gridColor": "#e6ebef",
                 "domainColor": "#8a96a3", "tickColor": "#8a96a3", "labelColor": "#4a5866",
                 "titleColor": "#203042", "titleFontWeight": "normal"},
        "header": {"labelFontSize": 13, "titleFontSize": 13},
        "title": {"fontSize": 14, "anchor": "start", "color": "#203042", "fontWeight": "normal"},
    }})


pct = lambda v: f"{v:.1%}"


@st.cache_data(show_spinner=False)
def load_types():
    return A.type_counts()


@st.cache_resource(show_spinner=False)
def run(target, include_injury):
    return A.analyze(target, include_injury)


# ── 사이드바: 사고유형 입력 ──
types = load_types()
ok = types[types.분석가능]
with st.sidebar:
    st.header("사고유형 선택")
    target = st.selectbox(
        "분석할 사고유형", ok.사고유형.tolist(),
        index=ok.사고유형.tolist().index("횡단중") if "횡단중" in ok.사고유형.values else 0,
        format_func=lambda t: f"{t} ({int(ok.set_index('사고유형').loc[t, '건수']):,}건)")
    include_injury = st.checkbox(
        "피해 인원(사망·중상·경상·부상자수) 포함", value=True)
    rare = types[~types.분석가능]
    if len(rare):
        st.caption("건수가 50건 미만이라 분석하지 않는 유형: "
                   + ", ".join(f"{r.사고유형}({r.건수})" for r in rare.itertuples()))
    st.divider()
    st.markdown(
        "**분석 방법**\n\n"
        "- 선택 유형 = 1, 나머지 유형 = 0\n"
        "- 로지스틱 회귀, 15개 조건 동시 투입\n"
        "- 같은 지점 사고의 반복은 지점 군집 표준오차로 반영\n"
        "- 유의수준 p < 0.05 (BH 보정 q 함께 표시)\n"
        "- 조정 확률: 다른 조건은 실제 값, 관심 조건만 바꿔 평균")
    st.caption("자료: 서울 TMACS 사고누적지점 327곳, 2023–2025년 사망·중상사고 4,515건")

st.title(f"사고유형 분석: {target}")

with st.spinner(f"{target} 분석 중…"):
    try:
        r = run(target, include_injury)
    except ValueError as e:
        st.error(f"이 유형은 분석할 수 없습니다: {e}")
        st.stop()

base_rate = r.n_pos / r.n
m1, m2, m3, m4 = st.columns(4)
m1.metric(f"{target} (=1) · {pct(base_rate)}", f"{r.n_pos:,}건")
m2.metric("나머지 유형 (=0)", f"{r.n - r.n_pos:,}건")
m3.metric("분석 지점", f"{r.n_sites}곳")
m4.metric("사건 수÷계수 수", f"{r.epv:.1f}")
for w in r.warnings:
    st.warning(w)
for note in r.notes:
    st.info(note)
if r.model_error:
    st.error("회귀 추정 보류 · " + r.model_error)

tabs = st.tabs(["① 레이블링", "② 상관 분석", "③ 회귀 결과", "④ 조정 확률", "⑤ 결론"])

# ── ① 레이블링 ──
with tabs[0]:
    st.subheader(f"{target}을(를) 1, 나머지를 0으로 레이블링")
    t = types.assign(선택=np.where(types.사고유형 == target, target, "나머지"))
    chart = alt.Chart(t).mark_bar(cornerRadiusEnd=3, height=16).encode(
        x=alt.X("건수:Q", title="사고 건수"),
        y=alt.Y("사고유형:N", sort=t.sort_values("건수", ascending=False).사고유형.tolist(), title=None),
        color=alt.Color("선택:N", scale=alt.Scale(domain=[target, "나머지"], range=[MAIN, "#cbd3dc"]), legend=None),
        tooltip=["사고유형", alt.Tooltip("건수:Q", format=","), alt.Tooltip("비율:Q", format=".1%")])
    text = chart.mark_text(align="left", dx=4, fontSize=11, color="#4a5866").encode(text=alt.Text("건수:Q", format=","))
    st.altair_chart((chart + text).properties(height=34 * len(t)), width="stretch")

# ── ② 상관 분석 ──
with tabs[1]:
    st.subheader("각 변수와 선택 유형의 상관 (조정 전)")
    cy = r.corr_y.assign(방향=np.where(r.corr_y.r >= 0, "양(+)", "음(−)"))
    lim = max(0.15, float(cy.r.abs().max()) * 1.15)
    bars = alt.Chart(cy).mark_bar(cornerRadiusEnd=3, height=14).encode(
        x=alt.X("r:Q", title=f"Pearson r ({target} 여부와의 상관)", scale=alt.Scale(domain=[-lim, lim])),
        y=alt.Y("변수:N", sort=cy.변수.tolist()[::-1], title=None),
        color=alt.Color("방향:N", scale=alt.Scale(domain=["양(+)", "음(−)"], range=[MAIN, WARN]), legend=None),
        tooltip=["변수", alt.Tooltip("r:Q", format="+.3f")])
    lbl = bars.mark_text(fontSize=11, color="#203042", dx=alt.expr("datum.r >= 0 ? 22 : -22")).encode(
        text=alt.Text("r:Q", format="+.3f"))
    rule = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color="#8a96a3").encode(x="x:Q")
    st.altair_chart((rule + bars + lbl).properties(height=300), width="stretch")

    st.subheader("변수끼리의 상관 (시설 4종) — 공선성 점검")

    def heat(mat, title):
        m = mat.reset_index(names="행").melt("행", var_name="열", value_name="r")
        order = list(mat.columns)
        base = alt.Chart(m).encode(x=alt.X("열:N", sort=order, title=None),
                                   y=alt.Y("행:N", sort=order, title=None))
        return (base.mark_rect(stroke="white", strokeWidth=2).encode(
                    color=alt.Color("r:Q", scale=alt.Scale(domain=[0, 1], range=["#f2f7f7", MAIN]), legend=None),
                    tooltip=["행", "열", alt.Tooltip("r:Q", format=".2f")])
                + base.mark_text(fontSize=12).encode(
                    text=alt.Text("r:Q", format=".2f"),
                    color=alt.condition("datum.r > 0.6", alt.value("white"), alt.value("#203042")))
                ).properties(title=title, width=380, height=320)
    g = list(r.facility_corr_by_group.items())
    st.altair_chart(heat(r.facility_corr, "지점 327곳 기준"), width="content")
    a, b = g[0][1], g[1][1]
    vmax = r.vif.VIF.max()
    st.caption(f"CCTV–신호등 상관 · {g[0][0]} {a.iloc[0, 1]:.2f} · {g[1][0]} {b.iloc[0, 1]:.2f}")
    st.caption(f"최대 VIF {vmax:.2f} ({r.vif.loc[r.vif.VIF.idxmax(), 'label']})")
    with st.expander("VIF 전체 보기"):
        st.dataframe(r.vif[["label", "VIF"]].rename(columns={"label": "항목"}).round(2),
                     hide_index=True, width="stretch")
    with st.expander("범주별 관측비율 (조정 전)"):
        st.dataframe(r.observed.assign(비율=r.observed.비율.map(pct)).rename(columns={"선택유형": target}),
                     hide_index=True, width="stretch")

if r.model_error:
    for i in (2, 3, 4):
        with tabs[i]:
            st.info("회귀 추정 보류")
    st.stop()

coef = r.coef

# ── ③ 회귀 결과 ──
with tabs[2]:
    st.subheader("로지스틱 회귀와 유의변수 (p < 0.05)")
    fs = r.fit_stats
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("유의 항목 (p<0.05)", f"{fs['p005']} / {fs['n_interest']}")
    c2.metric("BH 보정 후 (q<0.05)", f"{fs['q005']} / {fs['n_interest']}")
    c3.metric("모형 전체 검정 p", f"{fs['joint_p']:.1e}")
    c4.metric("McFadden 의사 R²", f"{fs['mcfadden']:.3f}")

    t = coef[coef.interest & ~coef.term.isin(["hour_sin", "hour_cos"])].copy()
    t["판정"] = np.where(t.p < 0.05, np.where(t.odds_ratio > 1, "↑ 높아짐", "↓ 낮아짐"), "유의하지 않음")
    t["구분"] = np.where(t.post_crash, "사고 후 결과", "사고 조건")
    forest = alt.Chart(t).encode(y=alt.Y("label:N", sort=t.sort_values("odds_ratio").label.tolist()[::-1], title=None,
                                         axis=alt.Axis(labelLimit=320)))
    color = alt.Color("판정:N", scale=alt.Scale(domain=["↑ 높아짐", "↓ 낮아짐", "유의하지 않음"],
                                               range=[MAIN, WARN, REF]), legend=alt.Legend(orient="top", title=None))
    tip = ["label", alt.Tooltip("odds_ratio:Q", title="오즈비", format=".2f"),
           alt.Tooltip("ci_lower:Q", title="95% 하한", format=".2f"),
           alt.Tooltip("ci_upper:Q", title="95% 상한", format=".2f"),
           alt.Tooltip("p:Q", format=".4f"), alt.Tooltip("q:Q", title="BH q", format=".4f"), "구분"]
    xs = alt.Scale(type="log", domain=[max(0.05, t.ci_lower.min() * 0.9), min(20, t.ci_upper.max() * 1.1)])
    chart = (forest.mark_rule(strokeWidth=2).encode(x=alt.X("ci_lower:Q", scale=xs, title="오즈비 (로그 눈금, 1 = 차이 없음)"),
                                                     x2="ci_upper:Q", color=color, tooltip=tip)
             + forest.mark_circle(size=90, opacity=1, stroke="white", strokeWidth=1.5).encode(
                 x="odds_ratio:Q", color=color, tooltip=tip)
             + alt.Chart(pd.DataFrame({"x": [1]})).mark_rule(color="#8a96a3", strokeDash=[4, 3]).encode(x="x:Q"))
    st.altair_chart(chart.properties(height=26 * len(t) + 40), width="stretch")
    st.caption(f"가로선 = 95% 신뢰구간 · 시각 공동검정 p = {r.hour_p:.2e}")

    show = coef[coef.term != "Intercept"][["label", "odds_ratio", "ci_lower", "ci_upper", "p", "q", "post_crash"]].copy()
    show.columns = ["항목", "오즈비", "95% 하한", "95% 상한", "p", "BH q", "사고 후 결과"]
    show.insert(1, "유의(p<0.05)", np.where(show.p < 0.05, "예", ""))
    show["사고 후 결과"] = np.where(show["사고 후 결과"], "예", "")
    with st.expander("전체 계수표"):
        st.dataframe(show.round(4), hide_index=True, width="stretch")
        st.download_button("계수표 CSV 내려받기", coef.to_csv(index=False).encode("utf-8-sig"),
                           f"{target}_로지스틱_계수.csv", "text/csv")

# ── ④ 조정 확률 ──
with tabs[3]:
    st.subheader("조건별 조정 확률")
    st.caption(f"점선 = 전체 비율 {pct(base_rate)} · 구간 = 95% 신뢰구간")
    ref_rule = alt.Chart(pd.DataFrame({"y": [base_rate]})).mark_rule(color=REF, strokeDash=[4, 3]).encode(y="y:Q")
    ymax = float(min(1, max(r.adj_cat.상한.max(), r.adj_hour.상한.max(), base_rate * 2) * 1.15))
    yscale = alt.Scale(domain=[0, ymax])

    def dot_chart(df, xfield, title, sig_field="sig"):
        df = df.assign(강조=np.where(df[sig_field], "유의", "기타"))
        base = alt.Chart(df).encode(x=alt.X(f"{xfield}:N", sort=None, title=None, axis=alt.Axis(labelAngle=0)))
        col = alt.Color("강조:N", scale=alt.Scale(domain=["유의", "기타"], range=[MAIN, MUTED]), legend=None)
        tip = [xfield, alt.Tooltip("확률:Q", format=".1%"), alt.Tooltip("하한:Q", format=".1%"),
               alt.Tooltip("상한:Q", format=".1%")] + (["건수"] if "건수" in df else [])
        return (ref_rule + base.mark_rule(strokeWidth=2.5).encode(y=alt.Y("하한:Q", scale=yscale,
                    axis=alt.Axis(format="%"), title=f"{target}일 확률"), y2="상한:Q", color=col, tooltip=tip)
                + base.mark_circle(size=110, opacity=1, stroke="white", strokeWidth=1.5).encode(
                    y="확률:Q", color=col, tooltip=tip)
                + base.mark_text(dy=-14, fontSize=12, color="#203042").encode(
                    y="상한:Q", text=alt.Text("확률:Q", format=".1%"))
                ).properties(title=title, height=260)

    st.markdown("#### 범주형 조건")
    cats = [k for k in A.CAT_KEYS]
    cols = st.columns(len(cats))
    for c, k in zip(cols, cats):
        sub = r.adj_cat[r.adj_cat.key == k]
        c.altair_chart(dot_chart(sub, "범주", A.NICE[k]), width="stretch")
    st.caption("청록색: 기준범주(첫 번째)와 비교해 p < 0.05인 범주.")

    st.markdown("#### 시각")
    h = r.adj_hour
    band = alt.Chart(h).mark_area(opacity=0.15, color=MAIN).encode(
        x=alt.X("시각:Q", scale=alt.Scale(domain=[0, 23]), axis=alt.Axis(values=list(range(0, 24, 2)), title="시각 (시)")),
        y=alt.Y("하한:Q", scale=yscale, axis=alt.Axis(format="%"), title=f"{target}일 확률"), y2="상한:Q")
    line = alt.Chart(h).mark_line(color=MAIN, strokeWidth=2.5, point=True).encode(
        x="시각:Q", y="확률:Q",
        tooltip=[alt.Tooltip("시각:Q", title="시"), alt.Tooltip("확률:Q", format=".1%"),
                 alt.Tooltip("하한:Q", format=".1%"), alt.Tooltip("상한:Q", format=".1%")])
    st.altair_chart((ref_rule + band + line).properties(height=280), width="stretch")
    hi, lo = h.loc[h.확률.idxmax()], h.loc[h.확률.idxmin()]
    st.caption(f"최고 {int(hi.시각):02d}시 {pct(hi.확률)} · 최저 {int(lo.시각):02d}시 {pct(lo.확률)} · "
               f"시각 공동검정 p = {r.hour_p:.2e} ({'유의' if r.hour_p < 0.05 else '유의하지 않음'})")

    st.markdown("#### 주변 시설 (지점 반경 1km)")
    cols = st.columns(4)
    for c, k in zip(cols, A.FAC):
        sub = r.adj_fac[r.adj_fac.key == k]
        p = coef.set_index("term").loc[k, "p"]
        colr = MAIN if p < 0.05 else MUTED
        ch = (ref_rule
              + alt.Chart(sub).mark_area(opacity=0.15, color=colr).encode(
                  x=alt.X("값:Q", title="시설 수 (개)", scale=alt.Scale(zero=False)),
                  y=alt.Y("하한:Q", scale=yscale, axis=alt.Axis(format="%"), title=None), y2="상한:Q")
              + alt.Chart(sub).mark_line(color=colr, strokeWidth=2.5).encode(
                  x="값:Q", y="확률:Q", tooltip=[alt.Tooltip("값:Q", format=".0f", title="개"),
                                                alt.Tooltip("확률:Q", format=".1%")])
              ).properties(title=f"{A.LABELS[k]} (p={p:.3f})", height=220)
        c.altair_chart(ch, width="stretch")
    st.caption("시설 수는 지점별 5–95백분위 범위 · 청록색은 p < 0.05")

    st.markdown("#### 제1당사자 연령 · 피해 인원")
    c1, c2 = st.columns([1, 2])
    a = r.adj_age
    p_age = coef.set_index("term").loc["age10", "p"]
    colr = MAIN if p_age < 0.05 else MUTED
    c1.altair_chart((ref_rule
                     + alt.Chart(a).mark_area(opacity=0.15, color=colr).encode(
                         x=alt.X("값:Q", title="연령 (세)", scale=alt.Scale(zero=False)),
                         y=alt.Y("하한:Q", scale=yscale, axis=alt.Axis(format="%"), title=None), y2="상한:Q")
                     + alt.Chart(a).mark_line(color=colr, strokeWidth=2.5).encode(
                         x="값:Q", y="확률:Q", tooltip=[alt.Tooltip("값:Q", format=".0f", title="세"),
                                                       alt.Tooltip("확률:Q", format=".1%")])
                     ).properties(title=f"제1당사자 연령 (p={p_age:.3f})", height=240), width="stretch")
    if r.adj_count.empty:
        c2.info("피해 인원 4종을 빼고 추정해 이 그래프는 없습니다.")
    cnt = r.adj_count.copy()
    cnt["값"] = cnt.값.astype(str) + "명"
    cnt["sig"] = cnt.key.map(lambda k: coef.set_index("term").loc[k, "p"] < 0.05)
    cnt_y = alt.Scale(domain=[0, float(min(1, cnt.상한.max() * 1.15))])
    base = alt.Chart(cnt).encode(x=alt.X("값:N", sort=None, title=None, axis=alt.Axis(labelAngle=0)))
    col = alt.condition("datum.sig", alt.value(MAIN), alt.value(MUTED))
    tipc = ["변수", "값", alt.Tooltip("확률:Q", format=".1%"), "건수"]
    cnt_chart = (base.mark_rule(strokeWidth=2.5).encode(y=alt.Y("하한:Q", scale=cnt_y, axis=alt.Axis(format="%"),
                                                                title=None), y2="상한:Q", color=col, tooltip=tipc)
                 + base.mark_circle(size=90, opacity=1).encode(y="확률:Q", color=col, tooltip=tipc)
                 ).properties(width=150, height=220).facet(column=alt.Column("변수:N", title=None,
                                                                             sort=list(A.COUNTS.values())))
    if not cnt.empty:
        c2.altair_chart(cnt_chart.resolve_scale(x="independent"), width="content")
        c2.caption("관측 20건 이상인 값만 표시")

    dl = pd.concat([r.adj_cat.assign(구분="범주형"), r.adj_hour.assign(구분="시각"),
                    r.adj_fac.assign(구분="시설"), r.adj_count.assign(구분="피해 인원"),
                    r.adj_age.assign(구분="연령")], ignore_index=True)
    st.download_button("조정 확률 CSV 내려받기", dl.to_csv(index=False).encode("utf-8-sig"),
                       f"{target}_조정확률.csv", "text/csv")

# ── ⑤ 결론 ──
with tabs[4]:
    st.subheader(f"어떤 사고일수록 {target}일 가능성이 높은가")
    con = A.conclusions(r)
    if con.empty:
        st.info("p < 0.05인 조건 없음")
    else:
        def card(df, title, icon):
            st.markdown(f"##### {icon} {title}")
            if df.empty:
                st.caption("해당 없음")
                return
            view = df.assign(**{f"{target}일 확률": df.확률.map(pct), "p": df.p.map(lambda v: f"{v:.4f}"),
                                "비고": np.where(df.사고후, "사고 후 결과", "")})
            st.dataframe(view[["조건", f"{target}일 확률", "비교", "p", "비고"]].rename(columns={"비교": "비교 대상"}),
                         hide_index=True, width="stretch")
        c1, c2 = st.columns(2)
        with c1:
            card(con[con.방향 == "높음"], f"{target}일 확률이 높은 사고", "▲")
        with c2:
            card(con[con.방향 == "낮음"], f"{target}일 확률이 낮은 사고", "▼")

    st.caption(f"전체 {target} 비율 {pct(base_rate)} · 유의수준 p < 0.05")
