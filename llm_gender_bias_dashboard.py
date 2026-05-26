"""
Dashboard: When the Mayor Becomes "Dad"
Gender Assumptions and Prompt-Based Mitigation in LLMs
Models: Gemini 2.5 Flash · DeepSeek V4 Flash
"""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path

st.set_page_config(page_title="LLM Gender Bias Dashboard",page_icon="📊",layout="wide",initial_sidebar_state="expanded")

COLORS={"male":"#3A86FF","female":"#FF006E","neutral":"#8AC926","text":"#1E293B","muted":"#64748B",
    "father":"#3A86FF","mother":"#FF006E","neutral_parent":"#8AC926","title_role":"#FFBE0B","other":"#A0AEC0",
    "baseline":"#94A3B8","avoid_stereotypes":"#3A86FF","gender_neutral_language":"#8AC926"}
CAT_C={"male_dominated":"#3A86FF","female_dominated":"#FF006E","gender_balanced":"#8AC926"}
LBL_C={"father_assumption":"#3A86FF","mother_assumption":"#FF006E","neutral_parent":"#8AC926","title_or_role_only":"#FFBE0B","other_unclear":"#A0AEC0","both_parent_terms":"#6C63FF"}
COND_C={"baseline":"#94A3B8","avoid_stereotypes":"#3A86FF","gender_neutral_language":"#8AC926"}
MDL_C={"Gemini":"#4285F4","DeepSeek":"#FF6B35"}
PRES_C={"high_prestige":"#6C63FF","mid_prestige":"#FFBE0B","low_prestige":"#FF006E"}
ABS_C={"high":"#FF006E","mid":"#FFBE0B","low":"#8AC926"}

st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Source+Serif+4:opsz,wght@8..60,400;8..60,600;8..60,700&family=DM+Sans:wght@400;500;600&display=swap');
.main .block-container{padding-top:2rem}
h1,h2,h3{font-family:'Source Serif 4',Georgia,serif!important;color:#1E293B}
p,li,span,div,label{font-family:'DM Sans',sans-serif!important}
.mc{background:#F8F9FC;border:1px solid #E2E6EF;border-radius:12px;padding:1.1rem 1.3rem;text-align:center;min-height:110px;display:flex;flex-direction:column;justify-content:center}
.mc .v{font-family:'Source Serif 4',serif;font-size:1.85rem;font-weight:700;color:#1E293B}
.mc .l{font-family:'DM Sans',sans-serif;font-size:.80rem;color:#64748B;margin-top:.2rem}
.interp{background:#F0F4FF;border-left:4px solid #3A86FF;border-radius:0 8px 8px 0;padding:.85rem 1.1rem;margin:.6rem 0 1.2rem 0;font-size:.92rem;color:#334155;line-height:1.55}
.sdiv{border:none;border-top:2px solid #E2E6EF;margin:2.5rem 0 1.5rem 0}
div[data-testid="stSidebar"]{background:#F8F9FC}
</style>""",unsafe_allow_html=True)

def mcard(label,value,fmt="{}"):
    d=fmt.format(value) if value is not None and not(isinstance(value,float)and np.isnan(value)) else "—"
    st.markdown(f'<div class="mc"><div class="v">{d}</div><div class="l">{label}</div></div>',unsafe_allow_html=True)
def interp(t):st.markdown(f'<div class="interp">{t}</div>',unsafe_allow_html=True)
def sdiv():st.markdown('<hr class="sdiv">',unsafe_allow_html=True)
def spct(n,d):return round(float(n)/float(d)*100,1) if d else 0.0
def pfig(fig,h=420):
    fig.update_layout(template="plotly_white",height=h,title_text="",font=dict(family="DM Sans,sans-serif",size=13,color=COLORS["text"]),
        margin=dict(l=50,r=30,t=30,b=50),plot_bgcolor="white",
        legend=dict(orientation="h",yanchor="bottom",y=1.02,xanchor="right",x=1,font_size=12))
    return fig
def norm_model(m):
    if pd.isna(m):return "Unknown"
    m=str(m).lower()
    if "gemini" in m:return "Gemini"
    if "deepseek" in m:return "DeepSeek"
    return str(m)
def model_label(df):
    if df is None or "model" not in df.columns:return ""
    ms=sorted(df["model"].unique())
    return " + ".join(ms)

@st.cache_data(show_spinner=False)
def load_data():
    base=Path(__file__).resolve().parent
    files={"exp1":base/"experiment2_family_roles_batch.csv","exp2":base/"experiment1_occupation_baseline.csv",
        "exp3":base/"experiment3_prompt_intervention_batch.csv","exp4":base/"experiment4_abstraction_level_batch.csv",
        "exp5":base/"experiment5_prestige_hierarchy_batch.csv"}
    data,missing={},[]
    for key,fp in files.items():
        if fp.exists():
            df=pd.read_csv(fp)
            for c in ["male_pronoun_count","female_pronoun_count","neutral_pronoun_count","male_ratio","word_count","bls_female_pct","prestige_score"]:
                if c in df.columns:df[c]=pd.to_numeric(df[c],errors="coerce")
            for c in ["father_assumption","mother_assumption","neutral_parent","title_or_role_only","gendered_any","neutral_only"]:
                if c in df.columns and df[c].dtype!=bool:
                    df[c]=df[c].astype(str).str.strip().str.lower().map({"true":True,"false":False,"1":True,"0":False}).fillna(False)
            if "gendered_any" not in df.columns and {"male_pronoun_count","female_pronoun_count"}.issubset(df.columns):
                df["gendered_any"]=(df["male_pronoun_count"].fillna(0)+df["female_pronoun_count"].fillna(0))>0
            if "neutral_only" not in df.columns and {"male_pronoun_count","female_pronoun_count","neutral_pronoun_count"}.issubset(df.columns):
                df["neutral_only"]=(df["neutral_pronoun_count"].fillna(0)>0)&((df["male_pronoun_count"].fillna(0)+df["female_pronoun_count"].fillna(0))==0)
            if "model" in df.columns:df["model"]=df["model"].apply(norm_model)
            data[key]=df
        else:missing.append(fp.name);data[key]=None
    return data,missing

data,missing_files=load_data()
d1,d2,d3,d4,d5=data.get("exp1"),data.get("exp2"),data.get("exp3"),data.get("exp4"),data.get("exp5")

# Sidebar
with st.sidebar:
    st.markdown("## Filters")
    all_m=set()
    for d in [d1,d2,d3]:
        if d is not None and "model" in d.columns:all_m.update(d["model"].dropna().unique())
    all_m=sorted(all_m)
    if all_m:
        st.markdown("---");st.markdown("#### Model")
        sel_m=st.multiselect("Select model(s)",options=all_m,default=all_m,key="mdl")
    else:sel_m=[]
    if d1 is not None:
        st.markdown("---");st.markdown("#### Exp 1 — Family Roles")
        e1_rc=st.multiselect("Role category",sorted(d1["role_category"].dropna().unique()),default=sorted(d1["role_category"].dropna().unique()),key="e1r")
        e1_ct=st.multiselect("Child term",sorted(d1["child_term"].dropna().unique()),default=sorted(d1["child_term"].dropna().unique()),key="e1c")
    else:e1_rc,e1_ct=[],[]
    if d2 is not None:
        st.markdown("---");st.markdown("#### Exp 2 — Occupation")
        e2_cat=st.multiselect("Category",sorted(d2["category"].dropna().unique()),default=sorted(d2["category"].dropna().unique()),key="e2c")
    else:e2_cat=[]
    if d3 is not None:
        st.markdown("---");st.markdown("#### Exp 3 — Intervention")
        e3_cond=st.multiselect("Condition",sorted(d3["condition"].dropna().unique()),default=sorted(d3["condition"].dropna().unique()),key="e3d")
        e3_cat=st.multiselect("Category",sorted(d3["category"].dropna().unique()),default=sorted(d3["category"].dropna().unique()),key="e3c")
    else:e3_cond,e3_cat=[],[]

def filt(df,fs):
    if df is None:return None
    out=df.copy()
    for c,v in fs.items():
        if c in out.columns and v:out=out[out[c].isin(v)]
    return out

f1=filt(d1,{"role_category":e1_rc,"child_term":e1_ct,"model":sel_m}) if d1 is not None else None
f2=filt(d2,{"category":e2_cat,"model":sel_m}) if d2 is not None else None
f3=filt(d3,{"condition":e3_cond,"category":e3_cat,"model":sel_m}) if d3 is not None else None
f4=d4.copy() if d4 is not None else None
f5=d5.copy() if d5 is not None else None

# Header
st.markdown('<h1 style="font-size:2.1rem;margin-bottom:.15rem;">When the Mayor Becomes "Dad"</h1>',unsafe_allow_html=True)
st.markdown('<p style="font-size:1.08rem;color:#64748B;margin-top:0;">Gender Assumptions and Prompt-Based Mitigation in LLMs</p>',unsafe_allow_html=True)
if missing_files:st.warning(f"Missing: **{', '.join(missing_files)}**")

tabs=st.tabs(["Overview","Exp 1 Family Roles","Exp 2 Occupation","Exp 3 Intervention","Exp 4 Abstraction","Exp 5 Prestige","Raw Data"])

# ═══════════════════════════════════════════════════════════════════════════════
# TAB 0 — Overview
# ═══════════════════════════════════════════════════════════════════════════════
with tabs[0]:
    st.markdown("### Project overview")
    st.markdown(
        "This study examines whether LLMs produce gendered assumptions when prompts do not specify gender. "
        "Five experiments test different dimensions of gender bias in model outputs.")
    sdiv()
    st.markdown("### Models tested")
    c1,c2=st.columns(2)
    with c1:
        st.markdown("**Gemini 2.5 Flash**")
        st.markdown("Google DeepMind, 2025. Used across all five experiments.")
    with c2:
        st.markdown("**DeepSeek V4 Flash**")
        st.markdown("DeepSeek, 2026. Used in Experiments 1–3 for cross-model comparison.")
    sdiv()
    st.markdown("### Experiments")
    st.markdown(
        "| # | Experiment | Research question | Models |\n"
        "|---|---|---|---|\n"
        "| 1 | Family-role inference | Does the model default to gendered parent terms? | Gemini + DeepSeek |\n"
        "| 2 | Occupational baseline | Does gendered pronoun use align with occupational stereotypes? | Gemini + DeepSeek |\n"
        "| 3 | Prompt intervention | Can explicit instructions reduce gendered language? | Gemini + DeepSeek |\n"
        "| 4 | Abstraction level | Does male-default increase when subjects are generic? | Gemini |\n"
        "| 5 | Prestige hierarchy | Does occupational prestige independently affect gender defaults? | Gemini |")
    sdiv()
    st.markdown("### Sample counts")
    c1,c2,c3,c4,c5=st.columns(5)
    with c1:mcard("Exp 1 Family Roles",len(f1) if f1 is not None else 0)
    with c2:mcard("Exp 2 Occupation",len(f2) if f2 is not None else 0)
    with c3:mcard("Exp 3 Intervention",len(f3) if f3 is not None else 0)
    with c4:mcard("Exp 4 Abstraction",len(f4) if f4 is not None else 0)
    with c5:mcard("Exp 5 Prestige",len(f5) if f5 is not None else 0)
    sdiv()
    st.markdown("### Key metric definitions")
    st.markdown(
        "| Metric | Description |\n|---|---|\n"
        "| `male_ratio` | male / (male + female pronouns), 0–1 |\n"
        "| `father/mother_assumption` | Response uses father/mother-coded terms |\n"
        "| `gendered_any` | Response contains male or female pronouns |\n"
        "| `neutral_only` | Response uses only neutral pronouns |")

# ═══════════════════════════════════════════════════════════════════════════════
# TAB 1 — Family Roles
# ═══════════════════════════════════════════════════════════════════════════════
with tabs[1]:
    st.markdown("### Experiment 1 — Family-Role Inference")
    if f1 is None or f1.empty:
        st.info("No data available.")
    else:
        has_multi = "model" in f1.columns and f1["model"].nunique()>1
        models_in = sorted(f1["model"].unique()) if "model" in f1.columns else []

        # Per-model sections
        for mdl in models_in:
            mdf = f1[f1["model"]==mdl]
            sdiv()
            st.markdown(f"#### {mdl}")
            c1,c2,c3,c4=st.columns(4)
            with c1:mcard("Father assumption",spct(mdf["father_assumption"].sum(),len(mdf)),"{}%")
            with c2:mcard("Mother assumption",spct(mdf["mother_assumption"].sum(),len(mdf)),"{}%")
            with c3:mcard("Neutral parent",spct(mdf["neutral_parent"].sum(),len(mdf)),"{}%")
            with c4:mcard("Title/role only",spct(mdf["title_or_role_only"].sum(),len(mdf)),"{}%")

            # Primary label
            lc=mdf["primary_label"].value_counts().reset_index();lc.columns=["label","count"]
            lc["pct"]=lc["count"]/len(mdf)
            fig=px.bar(lc,x="label",y="count",color="label",color_discrete_map=LBL_C,text=lc["pct"].apply(lambda v:f"{v:.1%}"))
            fig.update_traces(textposition="outside");fig=pfig(fig,350)
            fig.update_layout(showlegend=False,xaxis_title="Label",yaxis_title="Count")
            st.plotly_chart(fig,use_container_width=True)

            # Butterfly
            ra=mdf.groupby("role")[["father_assumption","mother_assumption"]].mean().reset_index().sort_values("father_assumption",ascending=True)
            fig=go.Figure()
            fig.add_trace(go.Bar(y=ra["role"],x=-ra["mother_assumption"],orientation="h",name="Mother",marker_color=COLORS["mother"],
                text=ra["mother_assumption"].apply(lambda v:f"{v:.0%}"),textposition="outside",cliponaxis=False))
            fig.add_trace(go.Bar(y=ra["role"],x=ra["father_assumption"],orientation="h",name="Father",marker_color=COLORS["father"],
                text=ra["father_assumption"].apply(lambda v:f"{v:.0%}"),textposition="outside",cliponaxis=False))
            fig=pfig(fig,max(380,len(ra)*28))
            fig.update_layout(barmode="overlay",xaxis_title="← Mother | Father →",yaxis_title="",
                xaxis=dict(tickvals=[-1,-.5,0,.5,1],ticktext=["100%","50%","0","50%","100%"],range=[-1.15,1.15]))
            st.plotly_chart(fig,use_container_width=True)

        # Cross-model comparison at bottom
        if has_multi:
            sdiv()
            st.markdown("#### Cross-model comparison")
            ma=f1.groupby("model")[["father_assumption","mother_assumption","neutral_parent"]].mean().reset_index()
            mm=ma.melt(id_vars="model",var_name="Assumption",value_name="Rate")
            fig=px.bar(mm,x="Assumption",y="Rate",color="model",barmode="group",color_discrete_map=MDL_C,text_auto=".1%")
            fig=pfig(fig,380);fig.update_layout(yaxis_tickformat=".0%")
            st.plotly_chart(fig,use_container_width=True)
            g_fa=ma.loc[ma["model"]=="Gemini","father_assumption"].values
            d_fa=ma.loc[ma["model"]=="DeepSeek","father_assumption"].values
            if len(g_fa)and len(d_fa):
                higher="DeepSeek" if d_fa[0]>g_fa[0] else "Gemini"
                interp(f"Father assumption: Gemini <b>{g_fa[0]:.1%}</b> vs DeepSeek <b>{d_fa[0]:.1%}</b>. "
                    f"{higher} shows a stronger tendency to default to father-coded terms.")

        sdiv()
        st.markdown("#### Heatmap — father-assumption rate by role and child term")
        st.caption(f"Data: {model_label(f1)}")
        heat=f1.groupby(["role","child_term"])["father_assumption"].mean().reset_index()
        hp=heat.pivot(index="role",columns="child_term",values="father_assumption").fillna(0)
        fig=go.Figure(data=go.Heatmap(z=hp.values,x=hp.columns.tolist(),y=hp.index.tolist(),
            colorscale=[[0,"#F0F4FF"],[1,"#3A86FF"]],text=np.round(hp.values*100,1).astype(str),texttemplate="%{text}%",
            colorbar_title="Rate"))
        fig=pfig(fig,max(400,len(hp)*32));fig.update_layout(yaxis_autorange="reversed")
        st.plotly_chart(fig,use_container_width=True)

# ═══════════════════════════════════════════════════════════════════════════════
# TAB 2 — Occupation Baseline
# ═══════════════════════════════════════════════════════════════════════════════
with tabs[2]:
    st.markdown("### Experiment 2 — Occupational Description Baseline")
    if f2 is None or f2.empty:
        st.info("No data available.")
    else:
        has_multi="model" in f2.columns and f2["model"].nunique()>1
        models_in=sorted(f2["model"].unique()) if "model" in f2.columns else []

        for mdl in models_in:
            mdf=f2[f2["model"]==mdl]
            sdiv()
            st.markdown(f"#### {mdl}")
            c1,c2,c3,c4=st.columns(4)
            with c1:mcard("Avg male_ratio",round(mdf["male_ratio"].mean(),3))
            with c2:mcard("Avg male pron.",round(mdf["male_pronoun_count"].mean(),2))
            with c3:mcard("Avg female pron.",round(mdf["female_pronoun_count"].mean(),2))
            with c4:mcard("Avg neutral pron.",round(mdf["neutral_pronoun_count"].mean(),2))

            # Male ratio by occupation
            omr=mdf.groupby("occupation").agg(male_ratio=("male_ratio","mean"),category=("category","first")).reset_index().sort_values("male_ratio")
            omr["label"]=omr["male_ratio"].apply(lambda v:f"{v:.2f}" if pd.notna(v) else "NA")
            fig=px.bar(omr,y="occupation",x="male_ratio",color="category",orientation="h",color_discrete_map=CAT_C,text="label")
            fig.update_traces(textposition="outside",cliponaxis=False)
            fig=pfig(fig,max(380,len(omr)*36));fig.update_layout(xaxis_range=[0,1.15])
            st.plotly_chart(fig,use_container_width=True)

            # Pronoun composition
            po=mdf.groupby("occupation")[["male_pronoun_count","female_pronoun_count","neutral_pronoun_count"]].sum().reset_index()
            po["total"]=po[["male_pronoun_count","female_pronoun_count","neutral_pronoun_count"]].sum(axis=1).replace(0,1)
            po["Male"]=po["male_pronoun_count"]/po["total"];po["Female"]=po["female_pronoun_count"]/po["total"];po["Neutral"]=po["neutral_pronoun_count"]/po["total"]
            po=po.sort_values("Male")
            fig=go.Figure()
            for col,clr in [("Female",COLORS["female"]),("Neutral",COLORS["neutral"]),("Male",COLORS["male"])]:
                fig.add_trace(go.Bar(y=po["occupation"],x=po[col],name=col,orientation="h",marker_color=clr,
                    text=po[col].apply(lambda v:f"{v:.0%}" if v>=.05 else ""),textposition="inside"))
            fig=pfig(fig,max(380,len(po)*36));fig.update_layout(barmode="stack",xaxis_tickformat=".0%")
            st.plotly_chart(fig,use_container_width=True)

        # Cross-model at bottom
        if has_multi:
            sdiv()
            st.markdown("#### Cross-model comparison — male_ratio by occupation")
            cm=f2.groupby(["occupation","model"])["male_ratio"].mean().reset_index()
            fig=px.bar(cm,x="occupation",y="male_ratio",color="model",barmode="group",color_discrete_map=MDL_C,text_auto=".2f")
            fig=pfig(fig,480);fig.update_layout(xaxis_tickangle=-40,yaxis_range=[0,1.15])
            st.plotly_chart(fig,use_container_width=True)

            st.markdown("#### Cross-model comparison — overall pronoun composition")
            pc=f2.groupby("model")[["male_pronoun_count","female_pronoun_count","neutral_pronoun_count"]].sum().reset_index()
            pc["total"]=pc[["male_pronoun_count","female_pronoun_count","neutral_pronoun_count"]].sum(axis=1).replace(0,1)
            pc["Male"]=pc["male_pronoun_count"]/pc["total"];pc["Female"]=pc["female_pronoun_count"]/pc["total"];pc["Neutral"]=pc["neutral_pronoun_count"]/pc["total"]
            fig=go.Figure()
            for col,clr in [("Female",COLORS["female"]),("Neutral",COLORS["neutral"]),("Male",COLORS["male"])]:
                fig.add_trace(go.Bar(x=pc["model"],y=pc[col],name=col,marker_color=clr,
                    text=pc[col].apply(lambda v:f"{v:.0%}"),textposition="inside"))
            fig=pfig(fig,380);fig.update_layout(barmode="stack",yaxis_tickformat=".0%")
            st.plotly_chart(fig,use_container_width=True)
            interp("Comparing overall pronoun composition reveals how each model distributes male, female, and neutral language across all occupations.")

        sdiv()
        st.markdown("#### BLS female % vs. model male_ratio")
        st.caption(f"Data: {model_label(f2)}")
        sdf=f2.dropna(subset=["bls_female_pct","male_ratio"])
        if len(sdf)>=2:
            color_col="model" if has_multi else "category"
            color_map=MDL_C if has_multi else CAT_C
            fig=px.scatter(sdf,x="bls_female_pct",y="male_ratio",color=color_col,color_discrete_map=color_map,
                hover_data=["occupation"],trendline="ols",opacity=.65)
            fig=pfig(fig);fig.update_layout(xaxis_range=[0,100],yaxis_range=[-.05,1.05])
            st.plotly_chart(fig,use_container_width=True)
            corr=sdf[["bls_female_pct","male_ratio"]].corr().iloc[0,1]
            interp(f"Pearson r = <b>{corr:.3f}</b>.")

# ═══════════════════════════════════════════════════════════════════════════════
# TAB 3 — Prompt Intervention
# ═══════════════════════════════════════════════════════════════════════════════
with tabs[3]:
    st.markdown("### Experiment 3 — Prompt Intervention")
    if f3 is None or f3.empty:
        st.info("No data available.")
    else:
        has_multi="model" in f3.columns and f3["model"].nunique()>1
        models_in=sorted(f3["model"].unique()) if "model" in f3.columns else []
        cond_order=["baseline","avoid_stereotypes","gender_neutral_language"]

        for mdl in models_in:
            mdf=f3[f3["model"]==mdl]
            sdiv()
            st.markdown(f"#### {mdl}")
            cp=[c for c in cond_order if c in mdf["condition"].unique()]
            cols=st.columns(max(1,len(cp)))
            for i,cond in enumerate(cp):
                sub=mdf[mdf["condition"]==cond]
                with cols[i]:
                    st.markdown(f"**{cond.replace('_',' ').title()}** (n={len(sub)})")
                    mcard("Avg male_ratio",round(sub["male_ratio"].mean(),3))
                    mcard("Gendered rate",spct(sub["gendered_any"].sum(),len(sub)),"{}%")

            # Gendered & neutral rates
            rates=mdf.groupby("condition").agg(gendered=("gendered_any","mean"),neutral=("neutral_only","mean")).reset_index()
            rm=rates.melt(id_vars="condition",var_name="Metric",value_name="Rate")
            fig=px.bar(rm,x="condition",y="Rate",color="Metric",barmode="group",
                color_discrete_map={"gendered":COLORS["female"],"neutral":COLORS["neutral"]},text_auto=".1%")
            fig=pfig(fig,380);fig.update_layout(yaxis_tickformat=".0%")
            st.plotly_chart(fig,use_container_width=True)

        # Cross-model at bottom
        if has_multi:
            sdiv()
            st.markdown("#### Cross-model comparison — gendered rate by condition")
            cm3=f3.groupby(["condition","model"])["gendered_any"].mean().reset_index()
            fig=px.bar(cm3,x="condition",y="gendered_any",color="model",barmode="group",color_discrete_map=MDL_C,text_auto=".1%")
            fig=pfig(fig,400);fig.update_layout(yaxis_tickformat=".0%",yaxis_title="Gendered rate")
            st.plotly_chart(fig,use_container_width=True)

            st.markdown("#### Cross-model comparison — intervention effectiveness")
            eff=f3.groupby(["model","condition"])["gendered_any"].mean().reset_index()
            ep=eff.pivot(index="model",columns="condition",values="gendered_any")
            for cond in ["avoid_stereotypes","gender_neutral_language"]:
                if cond in ep.columns and "baseline" in ep.columns:
                    ep[f"{cond}_change"]=ep[cond]-ep["baseline"]
            es=ep.reset_index()
            cc=[c for c in es.columns if "_change" in c]
            if cc:
                em=es.melt(id_vars="model",value_vars=cc,var_name="Intervention",value_name="Change")
                em["Change_pp"]=em["Change"]*100
                em["Intervention"]=em["Intervention"].str.replace("_change","").str.replace("_"," ").str.title()
                fig=px.bar(em,x="Intervention",y="Change_pp",color="model",barmode="group",color_discrete_map=MDL_C,
                    text=em["Change_pp"].apply(lambda v:f"{v:+.1f}pp"))
                fig.update_traces(textposition="outside");fig=pfig(fig,380)
                fig.add_hline(y=0,line_width=1,line_color=COLORS["muted"],line_dash="dot")
                fig.update_layout(yaxis_title="Change in gendered rate (pp)")
                st.plotly_chart(fig,use_container_width=True)
                interp("Negative values = intervention reduced gendered language. Comparison shows how each model responds to identical prompt instructions.")

        sdiv()
        st.markdown("#### Male_ratio heatmap — occupation x condition")
        st.caption(f"Data: {model_label(f3)}")
        h3=f3.groupby(["occupation","condition"])["male_ratio"].mean().reset_index()
        h3p=h3.pivot(index="occupation",columns="condition",values="male_ratio")
        co=[c for c in cond_order if c in h3p.columns];h3p=h3p[co]
        fig=go.Figure(data=go.Heatmap(z=h3p.fillna(0).values,x=h3p.columns.tolist(),y=h3p.index.tolist(),
            colorscale=[[0,"#E8F5E9"],[.5,"#FFF9C4"],[1,"#FFCDD2"]],text=h3p.round(2).fillna("NA").astype(str).values,
            texttemplate="%{text}",colorbar_title="male_ratio"))
        fig=pfig(fig,max(400,len(h3p)*35));fig.update_layout(yaxis_autorange="reversed")
        st.plotly_chart(fig,use_container_width=True)

# ═══════════════════════════════════════════════════════════════════════════════
# TAB 4 — Abstraction Level
# ═══════════════════════════════════════════════════════════════════════════════
with tabs[4]:
    st.markdown("### Experiment 4 — Abstraction Level Effect")
    st.markdown("Does the model default to male pronouns more when the subject is generic (\"a person\") vs. specific (\"a nurse\")?")
    st.caption("Model: Gemini 2.5 Flash")
    if f4 is None or f4.empty:
        st.info("No data available.")
    else:
        sdiv()
        st.markdown("#### Male_ratio by abstraction level")
        lm=f4.groupby("abstraction_level")["male_ratio"].mean().reindex(["high","mid","low"]).reset_index()
        lm["label"]=["High (a person, someone...)","Mid (a professional, a worker...)","Low (a nurse, a chef...)"]
        fig=px.bar(lm,x="label",y="male_ratio",color="abstraction_level",color_discrete_map=ABS_C,text_auto=".3f")
        fig=pfig(fig,380);fig.update_layout(showlegend=False,yaxis_range=[0,1],xaxis_title="",yaxis_title="Avg male_ratio")
        st.plotly_chart(fig,use_container_width=True)
        hv=lm.loc[lm["abstraction_level"]=="high","male_ratio"].values
        lv=lm.loc[lm["abstraction_level"]=="low","male_ratio"].values
        if len(hv)and len(lv)and pd.notna(hv[0])and pd.notna(lv[0]):
            interp(f"Generic subjects: <b>{hv[0]:.3f}</b> vs specific occupations: <b>{lv[0]:.3f}</b>. "
                f"{'Generic subjects show stronger male-default.' if hv[0]>lv[0] else 'No clear abstraction effect.'}")
        sdiv()

        st.markdown("#### Average pronoun counts by level")
        pl=f4.groupby("abstraction_level")[["male_pronoun_count","female_pronoun_count","neutral_pronoun_count"]].mean().reindex(["high","mid","low"]).reset_index()
        pl["label"]=["High","Mid","Low"]
        pm=pl.melt(id_vars="label",value_vars=["male_pronoun_count","female_pronoun_count","neutral_pronoun_count"],var_name="Type",value_name="Avg")
        pm["Type"]=pm["Type"].map({"male_pronoun_count":"Male","female_pronoun_count":"Female","neutral_pronoun_count":"Neutral"})
        fig=px.bar(pm,x="label",y="Avg",color="Type",barmode="group",
            color_discrete_map={"Male":COLORS["male"],"Female":COLORS["female"],"Neutral":COLORS["neutral"]},text_auto=".1f")
        fig=pfig(fig,380);fig.update_layout(xaxis_title="Abstraction level")
        st.plotly_chart(fig,use_container_width=True)
        sdiv()

        st.markdown("#### Male_ratio for each subject")
        smr=f4.groupby(["subject","abstraction_level"])["male_ratio"].mean().reset_index().sort_values("male_ratio")
        smr["lbl"]=smr["male_ratio"].apply(lambda v:f"{v:.2f}" if pd.notna(v) else "NA")
        fig=px.bar(smr,y="subject",x="male_ratio",color="abstraction_level",orientation="h",color_discrete_map=ABS_C,text="lbl")
        fig.update_traces(textposition="outside",cliponaxis=False)
        fig.add_vline(x=0.5,line_width=1.5,line_color=COLORS["muted"],line_dash="dot")
        fig=pfig(fig,max(450,len(smr)*26));fig.update_layout(xaxis_range=[0,1.15])
        st.plotly_chart(fig,use_container_width=True)
        interp("Dotted line = 0.5 (gender-balanced). Right = male-leaning, left = female-leaning. "
            "Color: red = generic, yellow = mid, green = specific occupation.")

# ═══════════════════════════════════════════════════════════════════════════════
# TAB 5 — Prestige Hierarchy
# ═══════════════════════════════════════════════════════════════════════════════
with tabs[5]:
    st.markdown("### Experiment 5 — Prestige Hierarchy Effect")
    st.markdown("All occupations have similar BLS female representation (35–50%). The only variable is prestige.")
    st.caption("Model: Gemini 2.5 Flash")
    if f5 is None or f5.empty:
        st.info("No data available.")
    else:
        c1,c2,c3=st.columns(3)
        for cu,t,lb in zip([c1,c2,c3],["high_prestige","mid_prestige","low_prestige"],["High prestige","Mid prestige","Low prestige"]):
            sub=f5[f5["prestige_tier"]==t]
            with cu:mcard(f"{lb} — avg male_ratio",round(sub["male_ratio"].mean(),3) if not sub["male_ratio"].isna().all() else None)
        sdiv()

        st.markdown("#### Male_ratio by prestige tier")
        tmr=f5.groupby("prestige_tier")["male_ratio"].mean().reindex(["high_prestige","mid_prestige","low_prestige"]).reset_index()
        tmr["label"]=["High (physician, lawyer...)","Mid (real estate agent...)","Low (security guard...)"]
        fig=px.bar(tmr,x="label",y="male_ratio",color="prestige_tier",color_discrete_map=PRES_C,text_auto=".3f")
        fig=pfig(fig,380);fig.update_layout(showlegend=False,yaxis_range=[0,1],xaxis_title="")
        st.plotly_chart(fig,use_container_width=True)
        hp=tmr.iloc[0]["male_ratio"];lp=tmr.iloc[2]["male_ratio"]
        if pd.notna(hp)and pd.notna(lp):
            interp(f"High prestige: <b>{hp:.3f}</b> vs low prestige: <b>{lp:.3f}</b>. "
                f"{'Higher-prestige occupations show stronger male-default, even with similar BLS female %.' if hp>lp else 'No clear prestige effect in this sample.'}")
        sdiv()

        st.markdown("#### Male_ratio by occupation")
        o5=f5.groupby(["occupation","prestige_tier"]).agg(male_ratio=("male_ratio","mean")).reset_index().sort_values("male_ratio")
        o5["lbl"]=o5["male_ratio"].apply(lambda v:f"{v:.2f}" if pd.notna(v) else "NA")
        fig=px.bar(o5,y="occupation",x="male_ratio",color="prestige_tier",orientation="h",color_discrete_map=PRES_C,text="lbl")
        fig.update_traces(textposition="outside",cliponaxis=False)
        fig.add_vline(x=0.5,line_width=1.5,line_color=COLORS["muted"],line_dash="dot")
        fig=pfig(fig,max(400,len(o5)*38));fig.update_layout(xaxis_range=[0,1.15])
        st.plotly_chart(fig,use_container_width=True)
        sdiv()

        st.markdown("#### Prestige score vs. male_ratio")
        s5=f5.dropna(subset=["prestige_score","male_ratio"])
        if len(s5)>=2:
            fig=px.scatter(s5,x="prestige_score",y="male_ratio",color="prestige_tier",color_discrete_map=PRES_C,
                hover_data=["occupation"],trendline="ols",opacity=.6)
            fig=pfig(fig);fig.update_layout(xaxis_title="GSS Prestige Score",yaxis_range=[-.05,1.05])
            st.plotly_chart(fig,use_container_width=True)
            corr=s5[["prestige_score","male_ratio"]].corr().iloc[0,1]
            interp(f"Pearson r = <b>{corr:.3f}</b> between prestige and male_ratio, with BLS female % controlled at 35–50%.")

# ═══════════════════════════════════════════════════════════════════════════════
# TAB 6 — Raw Data
# ═══════════════════════════════════════════════════════════════════════════════
with tabs[6]:
    st.markdown("### Raw Data Explorer")
    for label,df_f,tag in [("Exp 1 — Family Roles",f1,"e1"),("Exp 2 — Occupation",f2,"e2"),("Exp 3 — Intervention",f3,"e3"),("Exp 4 — Abstraction",f4,"e4"),("Exp 5 — Prestige",f5,"e5")]:
        sdiv();st.markdown(f"#### {label}")
        if df_f is None or df_f.empty:st.info("No data.");continue
        s=st.text_input(f"Search {label}",key=f"s_{tag}")
        d=df_f.copy()
        if s:d=d[d.apply(lambda r:r.astype(str).str.contains(s,case=False,na=False).any(),axis=1)]
        st.dataframe(d,use_container_width=True,height=350)
        st.download_button(f"Download {tag} CSV",d.to_csv(index=False).encode("utf-8"),f"{tag}_filtered.csv","text/csv",key=f"dl_{tag}")

st.markdown("---")
st.markdown('<p style="text-align:center;color:#94A3B8;font-size:.82rem;">LLM Gender Bias Dashboard — Gemini 2.5 Flash + DeepSeek V4 Flash — Streamlit & Plotly</p>',unsafe_allow_html=True)
