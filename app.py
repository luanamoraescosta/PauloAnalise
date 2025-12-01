import streamlit as st
import pandas as pd, numpy as np
import seaborn as sns, matplotlib.pyplot as plt
import gower, hdbscan, umap
from sklearn.preprocessing import StandardScaler
from scipy import stats
import scikit_posthocs as sp

sns.set_style("whitegrid")
st.set_page_config(page_title="Evasão – Análises", layout="wide")

# ─────────────────────────────────────────────────────────────
# 0. Upload
# ──────────────────────────────────────────────────────────────
st.sidebar.title("Upload")
upl = st.sidebar.file_uploader("Arquivo .xlsx", type=["xlsx"])
if upl is None:
    st.stop()

df0 = pd.read_excel(upl)
df0 = df0.rename(columns={'PCTSem_Info_2018': 'PCT_Sem_Info_2018'})
all_cols = df0.columns.tolist()
st.sidebar.success(f"✔️ Dados carregados: {len(df0)} linhas")

# ──────────────────────────────────────────────────────────────
# 1. Tabs
# ──────────────────────────────────────────────────────────────
tab_exp, tab_clust = st.tabs(["🔎 Exploração", "🤖 Clusters"])

# =============================================================
# TAB 1 – EXPLORAÇÃO
# =============================================================
with tab_exp:
    st.header("Exploração de variáveis")

    with st.form("form_explo"):
        st.subheader("Filtros")
        df = df0.copy()

        for col in ['Setor', 'Curso', 'Saida_ate_2024_Categorizada']:
            if col in df.columns:
                opts = sorted(df[col].dropna().unique())
                sel = st.multiselect(col, opts, default=opts)
                if sel:
                    df = df[df[col].isin(sel)]

        st.markdown("---")
        st.subheader("Variáveis para explorar")
        sel_vars = st.multiselect("Colunas", options=all_cols, default=all_cols)

        go = st.form_submit_button("Aplicar")

    if not go:
        st.stop()

    st.success(f"{len(df)} linhas após filtros")

    num_cols = df[sel_vars].select_dtypes('number').columns.tolist()
    cat_cols = [c for c in sel_vars if c not in num_cols]

    if num_cols:
        st.subheader("Resumo numérico")
        st.dataframe(df[num_cols].describe().T.round(2))

    if cat_cols:
        st.subheader("Resumo categórico")
        st.dataframe(df[cat_cols].describe().T)

    for v in num_cols:
        st.markdown(f"**Distribuição – {v}**")
        fig, ax = plt.subplots()
        sns.histplot(df[v].dropna(), kde=True, bins=30, ax=ax, color='steelblue')
        st.pyplot(fig)

    for c in cat_cols:
        st.markdown(f"**Frequência – {c}**")
        fig, ax = plt.subplots()
        (df[c].value_counts(dropna=False)
           .head(25)
           .plot(kind='bar', ax=ax, color='coral'))
        ax.set_ylabel("Contagem"); ax.set_xlabel(c)
        plt.xticks(rotation=45, ha='right')
        st.pyplot(fig)

# =============================================================
# TAB 2 – CLUSTERS
# =============================================================
with tab_clust:
    st.header("Clusters de perfis (todos os cursos)")

    with st.form("form_cluster"):
        st.markdown("Escolha **até 10** variáveis (numéricas ou categóricas) para formar os clusters.")

        # multiselect com limite de 10 (Streamlit ≥1.30)
        clust_vars = st.multiselect("Variáveis para clustering (máx 10)",
                                    options=all_cols,
                                    default=[],
                                    max_selections=10)

        # compatibilidade para versões <1.30
        if len(clust_vars) > 10:
            st.warning("Selecione no máximo 10 variáveis.")
            clust_vars = clust_vars[:10]

        # Filtro opcional por Saida_ate_2024_Categorizada
        if 'Saida_ate_2024_Categorizada' in df0.columns:
            saida_opts = sorted(df0['Saida_ate_2024_Categorizada'].dropna().unique())
            saida_sel = st.multiselect("Saida_ate_2024_Categorizada (opcional)", saida_opts, default=saida_opts)
            df_cl = df0[df0['Saida_ate_2024_Categorizada'].isin(saida_sel)].copy()
        else:
            df_cl = df0.copy()

        min_size = st.slider("min_cluster_size", 10, 200, 50, 10)
        nn_umap  = st.slider("UMAP n_neighbors", 10, 100, 30, 5)

        run = st.form_submit_button("Rodar clustering")

    if not run:
        st.stop()

    if len(clust_vars) == 0:
        st.warning("Selecione pelo menos 1 variável para clusterizar.")
        st.stop()

    data = df_cl[clust_vars].dropna().copy()
    st.write(f"Amostras sem NaNs: {len(data)}")
    if len(data) < min_size:
        st.error("Após remoção de NaNs há menos linhas que min_cluster_size.")
        st.stop()

    # Distância de Gower
    dist = gower.gower_matrix(data).astype(np.float64)

    # HDBSCAN
    clusterer = hdbscan.HDBSCAN(metric='precomputed',
                                min_cluster_size=min_size,
                                cluster_selection_method='eom',
                                random_state=42)
    labels = clusterer.fit_predict(dist)
    data['cluster'] = labels
    st.subheader("Tamanho dos clusters")
    st.dataframe(data['cluster'].value_counts().rename('n_obs'))

    prof = data[data['cluster'] != -1].copy()
    if prof.empty:
        st.warning("HDBSCAN gerou só ruído; aumente min_cluster_size ou mude variáveis.")
        st.stop()

    # --- Perfis numéricos
    num_in = prof.select_dtypes('number').columns.drop('cluster', errors='ignore')
    if len(num_in):
        st.subheader("Médias numéricas por cluster")
        prof_num = prof.groupby('cluster')[num_in].mean().round(2)
        st.dataframe(prof_num)

        z = StandardScaler().fit_transform(prof_num)
        z_df = pd.DataFrame(z, index=prof_num.index, columns=prof_num.columns)
        st.subheader("Heatmap z-score")
        fig, ax = plt.subplots(figsize=(10,5))
        sns.heatmap(z_df, cmap='vlag', center=0, annot=True, fmt='.2f', ax=ax)
        st.pyplot(fig)

        st.subheader("Box/Violin (numéricas)")
        for v in num_in:
            fig, ax = plt.subplots(figsize=(7,4))
            sns.violinplot(x='cluster', y=v, data=prof, inner='quartile', palette='Set2', ax=ax)
            sns.stripplot(x='cluster', y=v, data=prof, color='k', size=2, alpha=.3, ax=ax)
            ax.set_title(f'{v} por cluster')
            st.pyplot(fig)

    # --- Categóricas
    cat_in = [c for c in clust_vars if c not in num_in]
    if cat_in:
        st.subheader("Categóricas por cluster")
        for c in cat_in:
            st.write(f"**{c}**")
            ct = (pd.crosstab(prof['cluster'], prof[c], normalize='index')*100).round(1)
            st.dataframe(ct)

    # --- UMAP
    st.subheader("UMAP 2-D")
    reducer = umap.UMAP(metric='precomputed', n_neighbors=nn_umap,
                        min_dist=0.1, random_state=42)
    emb = reducer.fit_transform(dist)
    emb_df = pd.DataFrame({'x':emb[:,0], 'y':emb[:,1], 'cluster':labels})
    fig, ax = plt.subplots(figsize=(6,5))
    sns.scatterplot(data=emb_df, x='x', y='y', hue='cluster',
                    palette='tab10', s=35, ax=ax)
    ax.set_title('UMAP – clusters'); ax.legend(bbox_to_anchor=(1,1))

    st.pyplot(fig) 
