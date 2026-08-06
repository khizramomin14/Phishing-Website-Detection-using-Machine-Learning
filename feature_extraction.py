"""
feature_extraction.py
----------------------
Extracts lexical / structural features from a URL that are commonly used
in phishing-website detection research. Only information derivable from
the URL string itself is used (no live network calls, no WHOIS, no page
content) so the same function can be used both to build the training
dataset and to score a URL typed into the Flask app in real time.
"""

import re
from urllib.parse import urlparse

SUSPICIOUS_WORDS = [
    "login", "verify", "account", "update", "secure", "bank",
    "confirm", "signin", "password", "billing", "webscr", "ebayisapi",
    "paypal", "suspend", "limited", "urgent", "click", "recover"
]

SHORTENING_SERVICES = [
    "bit.ly", "goo.gl", "tinyurl.com", "t.co", "ow.ly", "is.gd",
    "buff.ly", "adf.ly", "shorte.st", "rebrand.ly", "cutt.ly"
]

SUSPICIOUS_TLDS = [
    "tk", "ml", "ga", "cf", "gq", "xyz", "top", "work", "click", "loan"
]


def _get_hostname(url: str) -> str:
    parsed = urlparse(url if "://" in url else "http://" + url)
    return parsed.netloc.lower()


def extract_features(url: str) -> dict:
    """Return a dict of numeric/binary features for a single URL."""
    url = url.strip()
    parsed = urlparse(url if "://" in url else "http://" + url)
    hostname = parsed.netloc.lower()
    path = parsed.path or ""
    full = url.lower()

    features = {}

    # --- Length-based features ---
    features["url_length"] = len(url)
    features["hostname_length"] = len(hostname)
    features["path_length"] = len(path)

    # --- Character / symbol counts ---
    features["count_dots"] = url.count(".")
    features["count_hyphens"] = url.count("-")
    features["count_at"] = url.count("@")
    features["count_question_mark"] = url.count("?")
    features["count_equals"] = url.count("=")
    features["count_underscore"] = url.count("_")
    features["count_ampersand"] = url.count("&")
    features["count_digits"] = sum(c.isdigit() for c in url)
    features["count_slashes"] = url.count("/")

    # --- Structural flags ---
    features["has_ip"] = 1 if re.match(
        r"^(\d{1,3}\.){3}\d{1,3}", hostname) else 0
    features["has_https_token_in_domain"] = 1 if "https" in hostname or "http" in hostname else 0
    features["uses_https"] = 1 if parsed.scheme == "https" else 0
    features["double_slash_redirect"] = 1 if full.rfind("//") > 7 else 0
    features["subdomain_count"] = max(hostname.count(".") - 1, 0)
    features["url_depth"] = len([p for p in path.split("/") if p != ""])

    # --- Suspicious content ---
    features["has_shortener"] = 1 if any(
        s in hostname for s in SHORTENING_SERVICES) else 0
    features["suspicious_word_count"] = sum(
        1 for w in SUSPICIOUS_WORDS if w in full)
    tld = hostname.split(".")[-1] if "." in hostname else ""
    features["suspicious_tld"] = 1 if tld in SUSPICIOUS_TLDS else 0

    # --- Ratios ---
    features["digit_ratio"] = (
        features["count_digits"] / len(url) if len(url) > 0 else 0
    )

    return features


FEATURE_NAMES = list(extract_features("http://example.com/test").keys())
