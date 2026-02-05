
import streamlit as st
import pandas as pd

# ==============================
# IMPORTS MÉTIERS
# ==============================
from FP_GROWTH import build_rules, recommend_products

from Kmeans import (
    build_kmeans_base,
    normalize_base,
    run_kmeans,
    cluster_profiles,
    cluster_sizes,
    plot_cluster_sizes,
    plot_transactions_by_day,
    plot_top5_products,
    plot_clusters_tsne

)

from RFM import (
    build_rfm_base,
    compute_rfm_scores,
    segment_clients,
    segment_summary,
    plot_rfm_segments
)

# ==============================
# CONFIG STREAMLIT
# ==============================
st.set_page_config(
    page_title="Projet Data Mining",
    layout="wide"
)

# ==============================
# TITRE
# ==============================
st.title("Application de Data Mining – E-commerce")

# ==============================
# CACHE DES DONNÉES
# ==============================
@st.cache_data
def load_data(file):
    if file.name.endswith(".csv"):
        return pd.read_csv(file)
    else:
        return pd.read_excel(file)


@st.cache_data
def cached_fp_growth(df, min_support):
    return build_rules(df, min_support)

@st.cache_data
def cached_kmeans(df):
    base = build_kmeans_base(df)
    base_norm, scaler = normalize_base(base)
    base_clustered, model = run_kmeans(base_norm, base)
    return base, base_norm, base_clustered


@st.cache_data
def cached_rfm(df):
    rfm = build_rfm_base(df)
    rfm_scores = compute_rfm_scores(rfm)
    rfm_segmented = segment_clients(rfm_scores)
    return rfm_segmented


@st.cache_data
def cached_plot_transactions(df):
    return plot_transactions_by_day(df)


@st.cache_data
def cached_plot_top5(df):
    return plot_top5_products(df)


# ==============================
# MENU
# ==============================
menu = st.sidebar.radio(
    "Choisir le module",
    [
        "Accueil",
        "Analyse descriptive",
        "FP-GROWTH",
        "K-MEANS",
        "RFM"
    ]
)

# ==============================
# UPLOAD
# ==============================


st.sidebar.markdown("### Charger les données")
uploaded_file = st.sidebar.file_uploader(
    "Charger la base de données",
    type=["csv", "xlsx"]
)

df = None

if uploaded_file is not None:
    df = load_data(uploaded_file)

    # Initialisation UNE SEULE FOIS
    if "df_clean" not in st.session_state:
        st.session_state.df_clean = df.copy()
    

# ======================================================
# Fonction STATISTIQUES GLOBALES
# ======================================================

def compute_global_stats(df):
    stats = {}

    stats["Nombre de variables"] = df.shape[1]
    stats["Nombre d'observations"] = df.shape[0]

    nb_missing = df.isna().sum().sum()
    stats["Nombre de valeurs manquantes"] = nb_missing
    stats["% valeurs manquantes"] = round(nb_missing / df.size * 100, 2)

    nb_dup_rows = df.duplicated().sum()
    stats["Nombre de lignes dupliquées"] = nb_dup_rows
    stats["% lignes dupliquées"] = round(nb_dup_rows / len(df) * 100, 2)

    nb_empty_rows = df.isna().all(axis=1).sum()
    stats["Nombre de lignes vides"] = nb_empty_rows
    stats["% lignes vides"] = round(nb_empty_rows / len(df) * 100, 2)

    nb_empty_cols = df.isna().all().sum()
    stats["Nombre de colonnes vides"] = nb_empty_cols
    stats["% colonnes vides"] = round(nb_empty_cols / df.shape[1] * 100, 2)

    stats["Colonnes avec nom dupliqué"] = df.columns.duplicated().sum()

    # Colonnes totalement identiques
    duplicate_columns = []
    for i in range(df.shape[1]):
        for j in range(i + 1, df.shape[1]):
            if df.iloc[:, i].equals(df.iloc[:, j]):
                duplicate_columns.append(df.columns[j])

    stats["Colonnes dupliquées (contenu)"] = len(set(duplicate_columns))

    return pd.DataFrame(
        stats.items(),
        columns=["Indicateur", "Valeur"]
    )


# ======================================================
# TRAITEMENT DES VALEURS MANQUANTES
# ======================================================

def remove_missing_values(df, method="drop"):
    df_clean = df.copy()

    if method == "drop":
        df_clean = df_clean.dropna()

    elif method == "mean":
        for col in df_clean.select_dtypes(include="number"):
            df_clean[col] = df_clean[col].fillna(df_clean[col].mean())

    return df_clean




# ==============================
# ACCUEIL
# ==============================
if menu == "Accueil":

    st.markdown("""
    ### Objectif de l’application
    Cette application permet d’exploiter des techniques de data mining pour :
    - analyser les ventes,
    - segmenter les clients,
    - scorer les clients (RFM),
    - recommander des produits.
    """)

    if df is not None:
        st.subheader("Aperçu des données")
        st.dataframe(df.head())
        st.write("Dimensions du jeu de données :", df.shape)


        st.subheader("Traitement des valeurs manquantes")

        method = st.radio(
            "Méthode de nettoyage",
            [
                "Supprimer les lignes avec valeurs manquantes",
                "Remplacer par la moyenne (numérique)"
            ]
        )

        if st.button("Appliquer le nettoyage"):

            if method == "Supprimer les lignes avec valeurs manquantes":
                st.session_state.df_clean = remove_missing_values(df, method="drop")

            else:
                st.session_state.df_clean = remove_missing_values(df, method="mean")

            st.success("Nettoyage appliqué à toute l'application ✅")

            # Affichage de dimention apres nettoiyage
            st.write("Dimensions après nettoyage :", st.session_state.df_clean.shape)

# ==============================
# ANALYSE DESCRIPTIVE
# ==============================
elif menu == "Analyse descriptive":

    if df is None:
        st.warning("Veuillez charger une base de données.")
    else:
        st.subheader("Statistiques globales du jeu de données")
        stats_df = compute_global_stats(st.session_state.df_clean)
        st.dataframe(stats_df)

        st.subheader("Transactions par jour de la semaine")
        st.pyplot(cached_plot_transactions(st.session_state.df_clean))

        st.subheader("Top 5 des produits les plus achetés")
        st.pyplot(cached_plot_top5(st.session_state.df_clean))



# ==============================
# FP-GROWTH
# ==============================
elif menu == "FP-GROWTH":

    if df is None:
        st.warning("Veuillez charger une base de données.")
    else:
        st.subheader("Système de recommandation de produits")

        with st.spinner("Extraction des règles d'association..."):
            df_used = st.session_state.df_clean
            rules = cached_fp_growth(df_used, min_support=0.01)


        produits = sorted(df_used["Description"].dropna().unique())

        panier = st.multiselect(
            "Produits déjà présents dans le panier",
            produits
        )




        if st.button("Recommander"):
            recommandations = recommend_products(rules, panier)
            if not panier:
                st.warning("Veuillez sélectionner au moins un produit.")
                st.stop()
            if recommandations.empty:
                st.warning("Aucune recommandation trouvée.")
            else:
                st.success("Produits recommandés")
                st.dataframe(recommandations)

# ==============================
# K-MEANS
# ==============================
elif menu == "K-MEANS":

    if df is None:
        st.warning("Veuillez charger une base de données.")
    else:
        st.subheader("Segmentation client – K-Means")

        df_used = st.session_state.df_clean

        with st.spinner("Clustering des clients en cours..."):
            base, base_norm, base_clustered = cached_kmeans(df_used)

        st.success("Clustering terminé")

        # -------------------------
        # Résultats
        # -------------------------
        st.subheader("Base clients avec clusters")
        st.dataframe(base_clustered.head())

        st.subheader("Taille des clusters")
        st.dataframe(cluster_sizes(base_clustered))
        st.pyplot(plot_cluster_sizes(base_clustered))

        st.subheader("Visualisation t-SNE des clusters")
        st.pyplot(plot_clusters_tsne(base_norm, base_clustered["cluster"]))

# ==============================
# RFM
# ==============================
elif menu == "RFM":

    if df is None:
        st.warning("Veuillez charger une base de données.")
    else:
        st.subheader("Analyse RFM des clients")


        df_used = st.session_state.df_clean

        with st.spinner("Calcul des scores RFM..."):
            rfm_segmented = cached_rfm(df_used)

        st.success("Analyse RFM terminée")

        st.subheader("Recherche du profil d’un client")

        # Champ de recherche
        client_id = st.text_input(
            "Entrer l'identifiant du client (CustomerID)",
            placeholder="Ex : 17850")

        if client_id:
            try:
                client_id = int(client_id)

                client_profile = rfm_segmented[
                    rfm_segmented["CustomerID"] == client_id
                ]

                if client_profile.empty:
                    st.warning("Client non trouvé.")
                else:
                    st.success("Profil du client trouvé")

                    st.dataframe(client_profile)

                    st.markdown("### Interprétation du profil client")
                    st.write(f"""
                    - **Segment** : {client_profile['Segment'].values[0]}
                    - **Récence** : {client_profile['Recence'].values[0]} jours
                    - **Fréquence** : {client_profile['Frequence'].values[0]}
                    - **Montant total** : {round(client_profile['Montant'].values[0], 2)}
                    """)

            except ValueError:
                st.error("Veuillez entrer un identifiant client valide.")


        st.subheader("Résumé par segment")
        st.dataframe(segment_summary(rfm_segmented))

        st.pyplot(plot_rfm_segments(rfm_segmented))

# ==============================
# STYLES CSS
# ==============================
st.markdown("""
    <style>

    
    .stButton button {
        background-color: #4CAF50;
        color: white;
        font-weight: bold;
    }


            
    /* Fond personnalisé de la barre lateral(siderbar) */
        section[data-testid="stSidebar"] {
        background-image: url("https://www.codewithrandom.com/wp-content/uploads/2022/10/Number-Guessing-Game-using-JavaScript-3.png");
      }

    /* Changer la couleur des titres et textes dans la sidebar */
        section[data-testid="stSidebar"] {
        color: bold ! important; 
        font-weight: bold;
    }

    /* Facultatif : pour changer la couleur de fond des selectbox */
        section[data-testid="stSidebar"].stSelectbox {
        background-color: #FFFFFF;
        border-radius: 8px;
    }
            
     /* centrage des bonton et mise en forme */
                 
    .stButton>button {
        font-size: 12px;
        height: 5em;
        width: 25em;
    }
    
    .stApp {
        background-image: url("https://images.unsplash.com/photo-1519389950473-47ba0277781c");
        background-size: cover;
        background-position: center;
    }

    /* Zone centrale */
    .block-container {
        background-color: rgba(255, 255, 255, 0.9);
        padding: 2rem;
        border-radius: 15px;
    }
            
    </style> """, unsafe_allow_html=True)
