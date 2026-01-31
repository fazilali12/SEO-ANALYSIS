from flask import Flask, render_template, request, send_file
import pandas as pd
import requests
from bs4 import BeautifulSoup
from textstat import flesch_reading_ease
from collections import Counter
import re
import matplotlib.pyplot as plt
import io
import pickle
from sklearn.ensemble import RandomForestRegressor
from urllib.parse import urljoin, urlparse
import base64

app = Flask(__name__)

# ---------------------------
# Load or train model
# ---------------------------
MODEL_PATH = "seo_model.pkl"

def load_model():
    try:
        with open(MODEL_PATH, "rb") as f:
            model = pickle.load(f)
        print("✅ Loaded trained model.")
        return model
    except FileNotFoundError:
        print("⚠️ No trained model found. Using placeholder predictions.")
        return None

model = load_model()

# ---------------------------
# Core Functions
# ---------------------------

def scrape_page(url):
    """Scrape single page and extract SEO features"""
    try:
        res = requests.get(url, timeout=10)
        soup = BeautifulSoup(res.text, 'html.parser')
    except:
        return None

    # Title & meta
    title = soup.title.string if soup.title else ""
    meta_desc_tag = soup.find('meta', attrs={'name':'description'})
    meta_desc = meta_desc_tag['content'] if meta_desc_tag else ""

    # Headings
    h1_count = len(soup.find_all('h1'))
    h2_count = len(soup.find_all('h2'))
    h3_count = len(soup.find_all('h3'))
    headings_count = h1_count + h2_count + h3_count

    # Internal links
    internal_links = [a.get('href') for a in soup.find_all('a', href=True)]
    parsed_url = urlparse(url)
    internal_links = [l for l in internal_links if urlparse(l).netloc in ["", parsed_url.netloc]]
    internal_links_count = len(internal_links)

    # Images missing alt
    images = soup.find_all('img')
    missing_alt_tags = sum([1 for img in images if not img.get('alt')])

    # Text & keyword frequency
    texts = soup.get_text(separator=' ')
    texts = re.sub(r'\s+', ' ', texts).strip()
    words = re.findall(r'\b\w+\b', texts.lower())
    freq = Counter(words)
    sum_keyword_density = sum(freq.values())

    # Readability
    readability = flesch_reading_ease(texts) if texts else 0

    # Placeholder metrics
    backlinks_count = 0
    ctr = 0.05
    bounce_rate = 0.35

    return {
        "url": url,
        "title": title,
        "meta_description": meta_desc,
        "headings_count": headings_count,
        "h1_count": h1_count,
        "h2_count": h2_count,
        "h3_count": h3_count,
        "internal_links_count": internal_links_count,
        "missing_alt_tags": missing_alt_tags,
        "text_length": len(texts),
        "keyword_density": freq,
        "sum_keyword_density": sum_keyword_density,
        "backlinks_count": backlinks_count,
        "ctr": ctr,
        "bounce_rate": bounce_rate,
        "readability": readability
    }

def crawl_website(start_url, max_pages=10):
    """Discover internal pages up to max_pages"""
    visited = set()
    to_visit = [start_url]
    pages = []

    while to_visit and len(pages) < max_pages:
        url = to_visit.pop(0)
        if url in visited:
            continue
        visited.add(url)
        result = scrape_page(url)
        if result:
            pages.append(result)
        try:
            res = requests.get(url, timeout=10)
            soup = BeautifulSoup(res.text, 'html.parser')
            links = [a.get('href') for a in soup.find_all('a', href=True)]
            parsed_start = urlparse(start_url)
            for link in links:
                full_link = urljoin(start_url, link)
                parsed_link = urlparse(full_link)
                if parsed_link.netloc == parsed_start.netloc and full_link not in visited:
                    to_visit.append(full_link)
        except:
            continue
    return pd.DataFrame(pages)

def analyze_urls(url_list, crawl_full=False, max_pages=5):
    """Analyze list of URLs (optionally crawl full site)"""
    all_data = []
    for url in url_list:
        if crawl_full:
            df_pages = crawl_website(url, max_pages)
            all_data.append(df_pages)
        else:
            result = scrape_page(url)
            if result:
                all_data.append(pd.DataFrame([result]))
    df = pd.concat(all_data, ignore_index=True) if all_data else pd.DataFrame()

    # Ensure all features exist
    features = [
        'headings_count','readability','sum_keyword_density','backlinks_count',
        'ctr','bounce_rate','h1_count','h2_count','h3_count','internal_links_count','missing_alt_tags'
    ]
    for col in features:
        if col not in df.columns:
            df[col] = 0

    # Predict
    if model is not None and not df.empty:
        try:
            df['predicted_score'] = model.predict(df[features])
        except:
            df['predicted_score'] = 0.5
    else:
        df['predicted_score'] = 0.5

    return df

def plot_keyword_density(df, url):
    """Generate bar plot for top 10 keywords"""
    freq = df.loc[df['url']==url, 'keyword_density'].values[0]
    top_words = dict(Counter(freq).most_common(10))
    fig, ax = plt.subplots(figsize=(8,4))
    ax.bar(top_words.keys(), top_words.values(), color='skyblue')
    ax.set_xticklabels(top_words.keys(), rotation=45, ha='right')
    ax.set_ylabel("Density")
    ax.set_title(f"Top Keywords for {url}")
    buf = io.BytesIO()
    plt.tight_layout()
    plt.savefig(buf, format="png")
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("utf-8")

# ---------------------------
# Flask Routes
# ---------------------------
@app.route("/", methods=["GET", "POST"])
def index():
    df = pd.DataFrame()
    charts = {}
    scatter_b64 = None

    if request.method == "POST":
        urls_input = request.form.get("urls", "")
        urls_list = [u.strip() for u in urls_input.split(",") if u.strip()]
        crawl_full = request.form.get("crawl_full") == "on"
        max_pages = int(request.form.get("max_pages", 5))

        if urls_list:
            df = analyze_urls(urls_list, crawl_full=crawl_full, max_pages=max_pages)

            # Keyword density charts
            for url in df['url'].unique():
                charts[url] = plot_keyword_density(df, url)

            # Scatter chart: Readability vs Predicted SEO Score
            fig, ax = plt.subplots(figsize=(8,5))
            colors = ['green' if s > 0 else 'red' for s in df['predicted_score']]
            ax.scatter(df['readability'], df['predicted_score'], c=colors)
            for i, txt in enumerate(df['url']):
                ax.annotate(txt, (df['readability'][i], df['predicted_score'][i]))
            ax.set_xlabel("Readability")
            ax.set_ylabel("Predicted SEO Score")
            buf = io.BytesIO()
            plt.tight_layout()
            plt.savefig(buf, format="png")
            plt.close(fig)
            buf.seek(0)
            scatter_b64 = base64.b64encode(buf.read()).decode("utf-8")

    return render_template("index.html", df=df, charts=charts, scatter_b64=scatter_b64)

if __name__ == "__main__":
    app.run(debug=True)
