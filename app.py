from flask import Flask, jsonify, request, render_template
import pandas as pd
from model import recommend_laptops

app = Flask(__name__)

# Load dataset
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


# Serve frontend
@app.route("/")
def home():
    return render_template("index.html")


# API: Get all brands
@app.route("/brands")
def brands():
    return jsonify(sorted(df['brand'].unique().tolist()))


# API: Get laptops based on brand + search
@app.route("/laptops")
def laptops():
    brand = request.args.get("brand")
    search = request.args.get("search", "").lower()

    laptops = df[df['brand'] == brand]
    laptops = laptops[laptops['name'].str.lower().str.contains(search)]

    return jsonify(
        laptops[['name', 'price', 'ram', 'storage']].to_dict(orient="records")
    )


# API: Get recommendations
@app.route("/recommend")
def recommend():
    name = request.args.get("name")
    min_price = int(request.args.get("min_price", 0))
    max_price = int(request.args.get("max_price", 9999999))

    recs = recommend_laptops(name, min_price, max_price)
    return jsonify(recs)


if __name__ == "__main__":
    app.run(debug=True)
