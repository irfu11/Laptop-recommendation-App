import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.metrics.pairwise import cosine_similarity

# Load data
df = pd.read_csv(
    "Flipkart laptops_info.csv",
    engine="python",
    on_bad_lines="skip",
    encoding="utf-8",
    quoting=3
)

# Preprocess data
df['brand'] = df['ProductName'].str.split().str[0]
df['name'] = df['ProductName']
df['price'] = df['Current_Price']
df['ram'] = df['Ram'].str.extract(r'(\d+)').astype(int)
df['storage'] = df['Storage'].str.extract(r'(\d+)').astype(int)

# Select features
features = df[['ram', 'storage']]
scaler = StandardScaler()
scaled_features = scaler.fit_transform(features)

similarity = cosine_similarity(scaled_features)

def recommend_laptops(selected_name, min_price, max_price, top_n=5):
    if selected_name not in df['name'].values:
        return []

    idx = df[df['name'] == selected_name].index[0]
    selected_brand = df.loc[idx, 'brand']

    scores = list(enumerate(similarity[idx]))
    scores = sorted(scores, key=lambda x: x[1], reverse=True)

    recommendations = []
    for i, score in scores:
        laptop = df.iloc[i]

        if laptop['name'] == selected_name:
            continue

        if (
            laptop['brand'] == selected_brand and
            min_price <= laptop['price'] <= max_price
        ):
            recommendations.append(laptop.to_dict())

        if len(recommendations) == top_n:
            break

    return recommendations
