"""사고유형 선택형 로지스틱 분석 — Streamlit 화면과 분리된 계산 모듈.

발표에서 횡단중으로 보여준 절차를 임의의 사고유형에 그대로 적용한다.
- 선택 유형=1, 나머지=0
- 자치구 제외 전체모형(절편 포함 20개 계수), MLE, 지점 군집 강건 표준오차
- p<0.05로 유의 항목을 읽되 재적합하지 않음, BH q 함께 제공
- 평균 조정 확률(예측 마진)과 델타법 95% 구간
배포를 위해 저장소의 다른 코드에 의존하지 않는다. 자료는 build_data.py가 만든
data/accidents.csv 하나만 쓴다. 계산은 src/numeric_type_analysis.py의 주모형과 같다
(횡단중 결과 재현 확인: README 참고).
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from patsy import dmatrix
from scipy.special import expit
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.outliers_influence import variance_inflation_factor

DATA = Path(__file__).resolve().parent / "data" / "accidents.csv"

FAC = {"cctv": "CCTV_1km_개수", "signal": "신호등부착대_1km_개수",
       "sign": "안전표지_1km_개수", "hump": "과속방지턱_1km_개수"}
CATEGORIES = {"road": ("도로형태3", "단일로"), "weather": ("기상3", "맑음"),
              "sex": ("제1당사자_성별", "남"), "vehicle": ("차종3", "승용")}
TERMS = {k: f"C({k}, Treatment({base!r}))" for k, (_, base) in CATEGORIES.items()}
LABELS = {"road": "도로형태", "weather": "기상", "sex": "제1당사자 성별", "vehicle": "제1당사자 차종",
          "cctv": "CCTV", "signal": "신호등 부착대", "sign": "안전표지", "hump": "과속방지턱"}
COUNTS = {"fatal": "사망자수", "serious": "중상자수", "minor": "경상자수", "injury": "부상자수"}
# 자치구 제외 주모형: 시설 4 + 피해 인원 4 + 연령 + 시각 2 + 범주 4종 더미 + 주말
FORMULA = " + ".join([*FAC, *COUNTS, "age10", "hour_sin", "hour_cos",
                      *[TERMS[k] for k in ["road", "weather", "sex", "vehicle"]], "weekend"])
MIN_CASES = 50          # 선택 유형·나머지 각각의 최소 건수
EPV_WARN = 10           # 사건 수 ÷ 계수 수 경고 기준
CAT_KEYS = ["weather", "vehicle", "road", "sex"]
POST_CRASH = set(COUNTS)  # 사고 후 결과(피해 인원)

NICE = {
    **{k: LABELS[k] for k in ["cctv", "signal", "sign", "hump", "road", "weather", "sex", "vehicle"]},
    **COUNTS, "age10": "제1당사자 연령", "hour": "시각", "weekend": "주말",
}


def load_data(target: str) -> tuple[pd.DataFrame, dict]:
    """자료를 읽어 회귀용 변수를 만든다. 희소 유형이면 ValueError."""
    d = pd.read_csv(DATA)
    if target not in set(d.사고유형_세부):
        raise ValueError("자료에 없는 사고유형입니다.")
    d["y"] = d.사고유형_세부.eq(target).astype(int)
    if min(d.y.sum(), (1 - d.y).sum()) < MIN_CASES:
        raise ValueError("희소 유형: 현재 다변수 모형의 추정을 보류합니다.")
    units = {}
    sites = d.drop_duplicates("지점ID")
    for k, col in FAC.items():  # 시설은 지점 단위 값 → 327개 지점 분포의 IQR을 1단위로
        units[k] = float(sites[col].quantile(.75) - sites[col].quantile(.25))
        d[k] = d[col] / units[k]
    for k, (col, _) in CATEGORIES.items():
        d[k] = d[col]
    for k, col in COUNTS.items():
        d[k] = d[col]
    d["age10"] = d["제1당사자_연령"] / 10
    d["hour_sin"], d["hour_cos"] = np.sin(2 * np.pi * d.시각 / 24), np.cos(2 * np.pi * d.시각 / 24)
    dates = pd.to_datetime(dict(year=d.연도, month=d.월, day=d.일))
    d["weekend"] = dates.dt.dayofweek.ge(5).astype(int)
    return d, units


def fit_model(d: pd.DataFrame, x: pd.DataFrame):
    """Binomial GLM(logit) MLE, 지점 군집 강건 표준오차. 불안정하면 ValueError."""
    if len(d) <= x.shape[1] or np.linalg.matrix_rank(x) != x.shape[1]:
        raise ValueError("표본 부족 또는 설계행렬 선형종속으로 추정 보류")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fit = sm.GLM(d.y, x, family=sm.families.Binomial()).fit(
            cov_type="cluster", cov_kwds={"groups": d.지점ID}, maxiter=150)
    if (not fit.converged or caught or not np.isfinite(fit.bse).all()
            or (fit.bse <= 0).any() or fit.params.abs().max() > 20):
        reasons = [str(w.message) for w in caught]
        if not fit.converged:
            reasons.append("미수렴")
        if not np.isfinite(fit.bse).all() or (fit.bse <= 0).any():
            reasons.append("표준오차 불안정")
        if fit.params.abs().max() > 20:
            reasons.append("극단 계수: 분리 등 추정 불안정 가능성")
        raise ValueError("수렴·추정 불안정 징후 점검 실패: " + "; ".join(reasons))
    return fit


def coefficient_table(fit) -> pd.DataFrame:
    """계수·오즈비·95% 구간·p와 관심 대비(절편·주말 제외)의 BH q."""
    ci = fit.conf_int()
    interest = set(FAC) | set(COUNTS) | {"age10", "hour_sin", "hour_cos"}
    t = pd.DataFrame({
        "term": fit.params.index, "beta": fit.params.values,
        "odds_ratio": np.exp(fit.params.values),
        "ci_lower": np.exp(ci[0].values), "ci_upper": np.exp(ci[1].values),
        "p": fit.pvalues.values, "std_error": fit.bse.values, "z": fit.tvalues.values,
    })
    t["interest"] = t.term.isin(interest) | t.term.str.startswith(tuple(v + "[" for v in TERMS.values()))
    t["q"] = np.nan
    t.loc[t.interest, "q"] = multipletests(t.loc[t.interest, "p"], method="fdr_bh")[1]
    return t


def type_counts() -> pd.DataFrame:
    """사고유형별 건수와 분석 가능 여부."""
    d = pd.read_csv(DATA, usecols=["사고유형_세부"])
    c = d["사고유형_세부"].value_counts().rename_axis("사고유형").reset_index(name="건수")
    c["비율"] = c["건수"] / c["건수"].sum()
    c["분석가능"] = (c["건수"] >= MIN_CASES) & (len(d) - c["건수"] >= MIN_CASES)
    return c


@dataclass
class Result:
    target: str
    n: int
    n_pos: int
    n_sites: int
    epv: float
    vif: pd.DataFrame
    corr_y: pd.DataFrame
    facility_corr: pd.DataFrame
    facility_corr_by_group: dict
    observed: pd.DataFrame
    units: dict
    warnings: list = field(default_factory=list)
    model_error: str | None = None     # 회귀 추정을 보류한 이유(있으면 아래 항목은 None)
    injury_included: bool = True       # 피해 인원 4종을 모형에 넣었는가
    notes: list = field(default_factory=list)
    coef: pd.DataFrame | None = None
    fit_stats: dict | None = None
    adj_cat: pd.DataFrame | None = None
    adj_fac: pd.DataFrame | None = None
    adj_count: pd.DataFrame | None = None
    adj_age: pd.DataFrame | None = None
    adj_hour: pd.DataFrame | None = None
    hour_p: float | None = None


def _avg_prob(x: pd.DataFrame, beta: np.ndarray, cov: np.ndarray, setter) -> tuple[float, float, float]:
    g = x.copy()
    setter(g)
    a = g.to_numpy()
    p = expit(a @ beta)
    grad = (a * (p * (1 - p))[:, None]).mean(axis=0)
    se = float(np.sqrt(max(0.0, grad @ cov @ grad)))
    m = float(p.mean())
    return m, max(0.0, m - 1.96 * se), min(1.0, m + 1.96 * se)


FORMULA_NO_INJURY = " + ".join(t for t in FORMULA.split(" + ") if t not in COUNTS)


def analyze(target: str, include_injury: bool = True) -> Result:
    return _analyze(target, include_injury)


def term_label(term: str, units: dict) -> str:
    if term in FAC:
        return f"{LABELS[term]} +{units[term]:g}개 (지점 IQR)"
    for k in CAT_KEYS:
        if term.startswith(TERMS[k] + "["):
            return f"{LABELS[k]}: {term.split('[T.')[1][:-1]} / {CATEGORIES[k][1]}"
    return {**{k: f"{v} +1명" for k, v in COUNTS.items()}, "age10": "제1당사자 연령 +10세",
            "hour_sin": "시각 sin", "hour_cos": "시각 cos", "weekend": "주말 (토·일)"}.get(term, term)


def _analyze(target: str, include_injury: bool = True) -> Result:
    d, units = load_data(target)  # 희소 유형이면 ValueError
    x = dmatrix(FORMULA, d, return_type="dataframe", NA_action="raise")  # VIF·EPV는 전체 사양 기준
    n, n_pos = len(d), int(d.y.sum())
    warns = []
    epv = min(n_pos, n - n_pos) / (x.shape[1] - 1)
    if epv < EPV_WARN:
        warns.append(f"사건 수 ÷ 계수 수가 {epv:.1f}로 10보다 작습니다. 계수가 불안정할 수 있으니 구간을 함께 보세요.")

    # ── 기술 분석: 회귀 적합 여부와 관계없이 제공 ──
    vif = pd.DataFrame({
        "term": x.columns[1:],
        "VIF": [variance_inflation_factor(x.to_numpy(), i) for i in range(1, x.shape[1])],
    })
    vif["label"] = vif.term.map(lambda t: term_label(t, units))

    num_cols = {**{v: LABELS[k] for k, v in FAC.items()}, **{v: v for v in COUNTS.values()},
                "제1당사자_연령": "연령"}
    corr_y = (d[list(num_cols)].corrwith(d.y).rename(index=num_cols)
              .rename_axis("변수").reset_index(name="r").sort_values("r"))
    fac_named = {v: LABELS[k] for k, v in FAC.items()}
    facility_corr = d.drop_duplicates("지점ID")[list(FAC.values())].rename(columns=fac_named).corr()
    by_group = {
        f"{target} 사고": d[d.y == 1][list(FAC.values())].rename(columns=fac_named).corr(),
        "나머지 사고": d[d.y == 0][list(FAC.values())].rename(columns=fac_named).corr(),
    }

    obs = []
    for k in CAT_KEYS + ["weekend"]:
        for level, sub in d.groupby(k, observed=True):
            obs.append(dict(변수=NICE[k], 범주={0: "평일", 1: "주말"}.get(level, level) if k == "weekend" else level,
                            전체=len(sub), 선택유형=int(sub.y.sum()), 비율=sub.y.mean()))
    observed = pd.DataFrame(obs)
    fac_q = {k: np.percentile(d.drop_duplicates("지점ID")[col], [25, 75]) for k, col in FAC.items()}
    result = Result(target, n, n_pos, d.지점ID.nunique(), epv, vif, corr_y, facility_corr, by_group,
                    observed, {**units, "fac_quartiles": fac_q}, warns)

    # ── 회귀: 분리·미수렴이면 추정을 보류하고 이유를 돌려준다 ──
    if not include_injury:
        x = x.drop(columns=list(COUNTS))
        result.injury_included = False
        result.notes.append("사용자 설정에 따라 피해 인원 4종(사고 후 결과)을 빼고 추정했습니다.")
    try:
        fit = fit_model(d, x)
    except ValueError as e:
        if not include_injury:
            result.model_error = str(e)
            return result
        # 피해 인원에서 분리(예: 부상자수 1명 이상 사고가 선택 유형에 0건)가 생기면 빼고 다시 추정
        sparse = [COUNTS[k] for k in COUNTS if d.loc[d[k] > 0, "y"].sum() < 5]
        x = x.drop(columns=list(COUNTS))
        try:
            fit = fit_model(d, x)
        except ValueError as e2:
            result.model_error = f"{e} / 피해 인원을 빼고 다시 시도해도 실패: {e2}"
            return result
        result.injury_included = False
        result.notes.append(
            "피해 인원을 넣은 모형은 추정이 불안정해(" + str(e).split(": ", 1)[-1] + ") "
            "피해 인원 4종을 빼고 다시 추정했습니다."
            + (f" 이 유형은 {', '.join(sparse)}가 1명 이상인 사고가 5건 미만입니다." if sparse else ""))
    coef = coefficient_table(fit)
    coef["label"] = coef.term.map(lambda t: term_label(t, units))
    beta, cov = fit.params.to_numpy(), fit.cov_params().to_numpy()

    # 계수표 보강: 변수 묶음·방향·사고 후 여부
    def group(term):
        if term.startswith("hour_"):
            return "hour"
        for k in CAT_KEYS + ["road"]:
            if term.startswith(TERMS[k] + "["):
                return k
        return term
    coef["group"] = coef.term.map(group)
    coef["post_crash"] = coef.group.isin(POST_CRASH)
    coef["sig"] = coef.interest & (coef.p < 0.05)

    # 시각 공동검정
    idx = [x.columns.get_loc(c) for c in ["hour_sin", "hour_cos"]]
    r = np.eye(len(beta))[idx]
    hour_p = float(fit.wald_test(r, scalar=True).pvalue)

    # 적합도
    fit_stats = dict(
        llf=float(fit.llf), llnull=float(fit.llnull), mcfadden=float(1 - fit.llf / fit.llnull),
        aic=float(fit.aic), bic=float(fit.bic_llf),
        joint_p=float(fit.wald_test(np.eye(len(beta))[1:], scalar=True).pvalue),
        p005=int(coef.loc[coef.interest, "p"].lt(0.05).sum()),
        q005=int(coef.loc[coef.interest, "q"].lt(0.05).sum()),
        n_interest=int(coef.interest.sum()),
    )

    # 조정 확률 — 범주형
    rows = []
    for k in CAT_KEYS:
        base = CATEGORIES[k][1]
        cols = [c for c in x.columns if c.startswith(TERMS[k] + "[")]
        levels = [base] + [c.split("[T.")[1][:-1] for c in cols]
        for lv in levels:
            def setter(g, cols=cols, lv=lv, k=k):
                g[cols] = 0.0
                if lv != CATEGORIES[k][1]:
                    g[f"{TERMS[k]}[T.{lv}]"] = 1.0
            m, lo, hi = _avg_prob(x, beta, cov, setter)
            term = None if lv == base else f"{TERMS[k]}[T.{lv}]"
            row = coef.set_index("term").loc[term] if term else None
            rows.append(dict(key=k, 변수=NICE[k], 범주=lv, 기준=lv == base, 확률=m, 하한=lo, 상한=hi,
                             건수=int((d[k] == lv).sum()),
                             p=None if row is None else float(row.p),
                             sig=False if row is None else bool(row.p < 0.05)))
    adj_cat = pd.DataFrame(rows)

    # 조정 확률 — 시설(지점 5–95% 범위, 원래 개수 단위)
    rows = []
    for k, col in FAC.items():
        sites = d.drop_duplicates("지점ID")[col]
        lo_, hi_ = np.percentile(sites, [5, 95])
        for v in np.linspace(lo_, hi_, 30):
            m, lo, hi = _avg_prob(x, beta, cov, lambda g, k=k, v=v: g.__setitem__(k, v / units[k]))
            rows.append(dict(key=k, 변수=LABELS[k], 값=v, 확률=m, 하한=lo, 상한=hi))
    adj_fac = pd.DataFrame(rows)

    # 조정 확률 — 피해 인원(관측 20건 이상인 값만)
    rows = []
    for k, name in (COUNTS.items() if result.injury_included else []):
        vc = d[k].value_counts()
        for v in sorted(vc[vc >= 20].index):
            m, lo, hi = _avg_prob(x, beta, cov, lambda g, k=k, v=v: g.__setitem__(k, float(v)))
            rows.append(dict(key=k, 변수=name, 값=int(v), 확률=m, 하한=lo, 상한=hi, 건수=int(vc[v])))
    adj_count = pd.DataFrame(rows, columns=["key", "변수", "값", "확률", "하한", "상한", "건수"])

    # 조정 확률 — 연령(5–95%)
    a_lo, a_hi = np.percentile(d["제1당사자_연령"], [5, 95])
    rows = []
    for v in np.linspace(a_lo, a_hi, 25):
        m, lo, hi = _avg_prob(x, beta, cov, lambda g, v=v: g.__setitem__("age10", v / 10))
        rows.append(dict(값=v, 확률=m, 하한=lo, 상한=hi))
    adj_age = pd.DataFrame(rows)

    # 조정 확률 — 시각
    rows = []
    for h in range(24):
        def setter(g, h=h):
            g["hour_sin"], g["hour_cos"] = np.sin(2 * np.pi * h / 24), np.cos(2 * np.pi * h / 24)
        m, lo, hi = _avg_prob(x, beta, cov, setter)
        rows.append(dict(시각=h, 확률=m, 하한=lo, 상한=hi))
    adj_hour = pd.DataFrame(rows)

    result.coef, result.fit_stats, result.hour_p = coef, fit_stats, hour_p
    result.adj_cat, result.adj_fac, result.adj_count = adj_cat, adj_fac, adj_count
    result.adj_age, result.adj_hour = adj_age, adj_hour
    return result


def conclusions(r: Result) -> pd.DataFrame:
    """p<0.05 항목을 ‘이런 사고일수록’ 문장 재료로 정리한다."""
    if r.coef is None:
        return pd.DataFrame(columns=["조건", "비교", "확률", "방향", "사고후", "p"])
    rows = []
    base_rate = r.n_pos / r.n
    for _, c in r.adj_cat.iterrows():
        if c.sig:
            ref = r.adj_cat[(r.adj_cat.key == c.key) & r.adj_cat.기준].iloc[0]
            rows.append(dict(조건=f"{c.변수}: {c.범주}", 비교=f"{ref.범주} {ref.확률:.1%}", 확률=c.확률,
                             방향="높음" if c.확률 > ref.확률 else "낮음", 사고후=False, p=c.p))
    coef = r.coef.set_index("term")
    for k, col in FAC.items():
        if coef.loc[k, "p"] < 0.05:
            q25, q75 = r.units["fac_quartiles"][k]
            sub = r.adj_fac[r.adj_fac.key == k]
            p25 = float(np.interp(q25, sub.값, sub.확률))
            p75 = float(np.interp(q75, sub.값, sub.확률))
            rows.append(dict(조건=f"{LABELS[k]} {q75:.0f}개 (지점 상위 25%)", 비교=f"{q25:.0f}개 {p25:.1%}",
                             확률=p75, 방향="높음" if p75 > p25 else "낮음", 사고후=False, p=coef.loc[k, "p"]))
    for k, name in COUNTS.items():
        if k in coef.index and coef.loc[k, "p"] < 0.05:
            sub = r.adj_count[r.adj_count.key == k].reset_index(drop=True)
            i = int(sub.건수.idxmax())  # 가장 흔한 값과 그 다음 값을 비교
            if i + 1 < len(sub):
                a, b = sub.iloc[i], sub.iloc[i + 1]
                rows.append(dict(조건=f"{name} {b.값}명", 비교=f"{a.값}명 {a.확률:.1%}", 확률=b.확률,
                                 방향="높음" if b.확률 > a.확률 else "낮음", 사고후=True, p=coef.loc[k, "p"]))
    if coef.loc["age10", "p"] < 0.05:
        a, b = r.adj_age.iloc[0], r.adj_age.iloc[-1]
        rows.append(dict(조건=f"제1당사자 연령 {b.값:.0f}세", 비교=f"{a.값:.0f}세 {a.확률:.1%}", 확률=b.확률,
                         방향="높음" if b.확률 > a.확률 else "낮음", 사고후=False, p=coef.loc["age10", "p"]))
    if r.hour_p < 0.05:
        hi, lo = r.adj_hour.loc[r.adj_hour.확률.idxmax()], r.adj_hour.loc[r.adj_hour.확률.idxmin()]
        rows.append(dict(조건=f"{int(hi.시각):02d}시 전후", 비교=f"{int(lo.시각):02d}시 {lo.확률:.1%}", 확률=hi.확률,
                         방향="높음", 사고후=False, p=r.hour_p))
    out = pd.DataFrame(rows, columns=["조건", "비교", "확률", "방향", "사고후", "p"])
    out.attrs["base_rate"] = base_rate
    return out
