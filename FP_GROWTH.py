import pandas as pd
from mlxtend.frequent_patterns import fpgrowth, association_rules


def build_rules(df, min_support=0.01, min_lift=1.0):
    """
    Génère les règles d'association à partir des données e-commerce
    (démarche IDENTIQUE au notebook FP-Growth)
    """

    # Construction des transactions
    basket = (
        df
        .groupby(["InvoiceNo", "Description"])["Quantity"]
        .sum()
        .unstack()
        .fillna(0)
    )

    # Binarisation
    basket = basket.applymap(lambda x: 1 if x > 0 else 0)

    # FP-Growth
    frequent_itemsets = fpgrowth(
        basket,
        min_support=min_support,
        use_colnames=True
    )

    # Règles d’association
    rules = association_rules(
        frequent_itemsets,
        metric="lift",
        min_threshold=min_lift
    )
    rules['consequents']= rules['consequents'].apply(lambda x : frozenset(x))
    rules['antecedents']= rules['antecedents'].apply(lambda x : frozenset(x))
    rules=rules.sort_values(by= 'confidence', ascending=False)
    rules=rules.drop_duplicates(subset=['antecedents', 'consequents'])

    return rules


def recommend_products(
    rules,
    basket_products,
    top_n=5
):
    """
    Système de recommandation basé sur les règles FP-Growth

    Paramètres
    ----------
    rules : DataFrame
        Règles FP-Growth
    basket_products : list
        Produits déjà achetés par le client
    top_n : int
        Nombre de recommandations

    Retour
    ------
    recommandations : DataFrame
    """

    basket_products = set(basket_products)

    recommendations = []

    for _, row in rules.iterrows():
        antecedents = set(row['antecedents'])
        consequents = set(row['consequents'])

        # Si le panier contient les antécédents
        if antecedents.issubset(basket_products):
            for product in consequents:
                recommendations.append({
                    "Produit recommandé": product,
                    "Confidence": row['confidence'],
                    "Lift": row['lift']
                })

    # Transformation en DataFrame
    rec_df = pd.DataFrame(recommendations)

    if rec_df.empty:
        return rec_df

    # Supprimer doublons et trier
    rec_df = (
        rec_df
        .drop_duplicates(subset="Produit recommandé")
        .sort_values(by="Lift", ascending=False)
        .head(top_n)
    )

    return rec_df
