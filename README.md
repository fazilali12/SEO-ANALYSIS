# 🌐 Advanced SEO Dashboard

A Streamlit-based web application that analyzes and compares SEO performance for one or more URLs.  
It crawls internal pages, extracts SEO-related features, and uses a trained ML model (Random Forest or Gradient Boosting) to predict an SEO health score.

---

## 🚀 Features

✅ **Single Page or Full Site Analysis**  
Analyze a single URL or crawl multiple internal pages from a domain.

✅ **SEO Metrics Extracted**
- Title and meta description
- Heading structure (H1, H2, H3 count)
- Number of internal links
- Image `alt` tag compliance
- Readability score (Flesch Reading Ease)
- Word count and keyword density
- Placeholder metrics for backlinks, CTR, and bounce rate

✅ **SEO Health Prediction**
- Predicts an SEO health score using a trained `seo_model.pkl` (Random Forest or XGBoost).

✅ **Visualization**
- Keyword density bar chart per URL
- Scatter plot: Readability vs Predicted SEO Score
- Comparison mode for multiple URLs

✅ **Full Site Crawling**
- Discovers and analyzes internal pages automatically (via internal links).

---

## 🧰 Tech Stack

- **Frontend**: Streamlit  
- **Backend**: Python  
- **Libraries**: BeautifulSoup, Requests, TextStat, Scikit-learn, Matplotlib, Pandas

