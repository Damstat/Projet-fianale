import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn import manifold
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from datetime import timedelta


def build_kmeans_base(df):
    """
    Reproduction exacte de la base construite dans le notebook K-means
    """

    # Ajout du montant
    df = df.copy()
    df["Montant"] = df["Quantity"] * df["UnitPrice"]

    # Date d’analyse = lendemain du dernier achat
    analysis_date = df["InvoiceDate"].max() + timedelta(days=1)

    # Construction de la base client
    base = df.groupby("CustomerID").agg({
        "InvoiceDate": lambda x: (analysis_date - x.max()).days,
        "InvoiceNo": "nunique",
        "Quantity": "sum",
        "Montant": "sum"
    }).rename(columns={
        "InvoiceDate": "Recence",
        "InvoiceNo": "Frequence",
        "Quantity": "Quantite_totale",
        "Montant": "Montant"
    }).reset_index()

    return base


def normalize_base(base):
    """
    Normalisation StandardScaler (comme dans le notebook)
    """

    scaler = StandardScaler()
    cols = ["Recence", "Frequence", "Quantite_totale", "Montant"]

    base_norm = base.copy()
    base_norm[cols] = scaler.fit_transform(base_norm[cols])

    return base_norm, scaler


def run_kmeans(base_norm, base, n_clusters=5):
    """
    Application de K-means (k = 5 comme dans le notebook)
    """

    model = KMeans(
        n_clusters=n_clusters,
        init="k-means++",
        max_iter=300,
        n_init=10,
        random_state=0
    )

    labels = model.fit_predict(base_norm[[
        "Recence", "Frequence", "Quantite_totale", "Montant"
    ]])

    base["cluster"] = labels

    return base, model


def cluster_profiles(base):
    """
    Profils moyens des clusters (même calcul que le notebook)
    """

    profils = base.groupby("cluster").agg({
        "Recence": "mean",
        "Frequence": "mean",
        "Quantite_totale": "mean",
        "Montant": "mean"
    }).round(1)

    return profils


def cluster_sizes(base):
    """
    Taille de chaque cluster
    """
    return base["cluster"].value_counts()

def plot_cluster_sizes(base):
    sizes = base["cluster"].value_counts().sort_index()
    percentages = sizes / sizes.sum() * 100

    fig, ax = plt.subplots(figsize=(8,5))
    bars = ax.bar(sizes.index, sizes.values)

    for bar, pct in zip(bars, percentages):
        ax.text(
            bar.get_x() + bar.get_width()/2,
            bar.get_height(),
            f"{pct:.1f}%",
            ha='center',
            va='bottom'
        )

    ax.set_title("Répartition des clients par cluster", fontsize=16)
    ax.set_xlabel("Cluster")
    ax.set_ylabel("Nombre de clients")

    return fig


def plot_cluster_profiles(profiles):
    profiles_norm = (profiles - profiles.min()) / (profiles.max() - profiles.min())

    fig, ax = plt.subplots(figsize=(10,6))
    profiles_norm.plot(kind="bar", ax=ax)

    ax.set_title("Profils relatifs des clusters", fontsize=16)
    ax.set_ylabel("Valeur normalisée")

    return fig



def plot_clusters_tsne(base_norm, labels):
    tsne = manifold.TSNE(
        n_components=2,
        perplexity=30,
        max_iter=300,
        init='pca',
        random_state=42
    )

    X_tsne = tsne.fit_transform(
        base_norm[["Recence", "Frequence", "Quantite_totale", "Montant"]]
    )

    df_tsne = pd.DataFrame({
        "x": X_tsne[:,0],
        "y": X_tsne[:,1],
        "cluster": labels
    })

    fig, ax = plt.subplots(figsize=(10,7))

    sns.scatterplot(
        data=df_tsne,
        x="x", y="y",
        hue="cluster",
        palette="Set1",
        alpha=0.5,
        s=40,
        ax=ax
    )

    ax.set_title("Projection t-SNE des clusters clients", fontsize=16)
    ax.set_xlabel("t-SNE 1")
    ax.set_ylabel("t-SNE 2")

    return fig



def plot_transactions_by_day(df):

    # Sécurité : conversion en datetime si nécessaire
    df = df.copy()
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])

    # Extraction du jour de la semaine
    df['Num_Jour'] = df['InvoiceDate'].dt.dayofweek

    # Groupement par jour
    order_day = df.groupby('Num_Jour')['InvoiceNo'].nunique()

    # Création du graphique
    fig, ax = plt.subplots(figsize=(8, 5))

    sns.barplot(
        x=order_day.index,
        y=order_day.values,
        palette="Set3",
        ax=ax
    )

    ax.set_title('Nombre de Transactions par Jour', size=18)
    ax.set_xlabel('Jour', size=14)
    ax.set_ylabel('Nombre de Transactions', size=14)

    ax.set_xticklabels(
        ['Lundi', 'Mardi', 'Mercredi', 'Jeudi', 'Vendredi', 'Samedi', 'Dimanche'],
        rotation=0
    )

    return fig


def plot_top5_products(df):
    """
    Graphique Top 5 des produits les plus achetés
    (Analyse descriptive)
    """

    fig, ax = plt.subplots(figsize=(14, 7))

    top5 = df["Description"].value_counts().iloc[:5].index

    sns.countplot(
        y=df["Description"],
        order=top5,
        palette="Set2",
        ax=ax
    )

    ax.set_title("Top 5 des produits les plus achetés", size=20, pad=15)
    ax.set_xlabel("Nombre d'achats", size=15)
    ax.set_ylabel("Produit", size=15)

    ax.tick_params(axis='x', labelsize=11)
    ax.tick_params(axis='y', labelsize=11)

    return fig






