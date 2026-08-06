"""
generate_dataset.py
--------------------
Builds a labeled dataset of URLs (Legitimate / Phishing) for training.

Note: Public phishing datasets (e.g. PhishTank, UCI Phishing Websites)
normally back this kind of project, but this environment has no internet
access. To keep the pipeline fully runnable end-to-end, this script
programmatically generates realistic legitimate URLs (based on common
domain/path patterns) and realistic phishing-style URLs (based on known
obfuscation tactics: IP hosts, '@' tricks, brand-name subdomains,
suspicious keywords, URL shorteners, long hyphenated hostnames, etc.),
then adds label noise so the classes aren't trivially separable.

If you have a real dataset (e.g. a Kaggle/UCI CSV with a URL + label
column), drop it in data/raw_urls.csv and skip this script.
"""

import random
import pandas as pd

random.seed(42)

LEGIT_DOMAINS = [
    "google.com", "wikipedia.org", "github.com", "amazon.com", "microsoft.com",
    "nytimes.com", "bbc.co.uk", "linkedin.com", "stackoverflow.com", "dropbox.com",
    "apple.com", "python.org", "reddit.com", "spotify.com", "nasa.gov",
    "harvard.edu", "who.int", "cricbuzz.com", "flipkart.com", "irctc.co.in",
]

LEGIT_PATHS = [
    "", "/about", "/products", "/blog/2024/updates", "/help/faq",
    "/user/profile", "/search?q=machine+learning", "/docs/api",
    "/news/world", "/careers", "/contact-us", "/pricing",
]

BRANDS = ["paypal", "amazon", "apple", "microsoft", "netflix", "bankofamerica",
          "chase", "facebook", "google", "instagram", "hdfcbank", "icicibank"]

PHISHY_SUFFIXES = ["-secure-login", "-verify-account", "update-billing",
                    "confirm-identity", "-signin-alert", "security-check"]

RANDOM_TLDS_PHISHY = ["tk", "ml", "ga", "cf", "xyz", "top", "click", "info"]
RANDOM_TLDS_LEGIT_LOOKALIKE = ["com", "net", "co"]

SHORTENERS = ["bit.ly", "tinyurl.com", "goo.gl", "t.co", "cutt.ly"]


def random_ip():
    return ".".join(str(random.randint(1, 254)) for _ in range(4))


def gen_legit_url():
    domain = random.choice(LEGIT_DOMAINS)
    path = random.choice(LEGIT_PATHS)
    scheme = random.choices(["https", "http"], weights=[0.9, 0.1])[0]
    www = random.choice(["", "www."])
    # add light variation so legit URLs aren't all near-duplicates
    extra = ""
    if random.random() < 0.4:
        extra = f"?id={random.randint(1, 99999)}"
    elif random.random() < 0.2:
        extra = f"/item/{random.randint(1000, 99999)}"
    return f"{scheme}://{www}{domain}{path}{extra}"


def gen_phishing_url():
    style = random.choice(["ip_host", "at_symbol", "brand_subdomain",
                            "hyphen_suffix", "shortener", "long_suspicious"])
    brand = random.choice(BRANDS)

    if style == "ip_host":
        return f"http://{random_ip()}/{brand}/login.php"

    if style == "at_symbol":
        real = random.choice(LEGIT_DOMAINS)
        return f"http://{brand}.com@{random_ip()}/{real}"

    if style == "brand_subdomain":
        fake_tld = random.choice(RANDOM_TLDS_PHISHY)
        return f"http://{brand}.account-verify.{fake_tld}/secure/login"

    if style == "hyphen_suffix":
        suffix = random.choice(PHISHY_SUFFIXES)
        tld = random.choice(RANDOM_TLDS_LEGIT_LOOKALIKE)
        return f"http://{brand}{suffix}.{tld}/index.html"

    if style == "shortener":
        shortener = random.choice(SHORTENERS)
        code = "".join(random.choices("abcdefghijklmnopqrstuvwxyz0123456789", k=7))
        return f"http://{shortener}/{code}"

    # long_suspicious
    tld = random.choice(RANDOM_TLDS_PHISHY)
    junk = "".join(random.choices("abcdefghijklmnopqrstuvwxyz-", k=15))
    return f"http://{brand}-{junk}.{tld}/verify?user=confirm&id={random.randint(1000,9999)}"


def build_dataset(n_per_class=1500, noise_rate=0.03):
    rows = []
    for _ in range(n_per_class):
        rows.append((gen_legit_url(), "Legitimate"))
    for _ in range(n_per_class):
        rows.append((gen_phishing_url(), "Phishing"))

    random.shuffle(rows)

    # inject small amount of label noise to avoid a trivially perfect classifier
    noisy_rows = []
    for url, label in rows:
        if random.random() < noise_rate:
            label = "Phishing" if label == "Legitimate" else "Legitimate"
        noisy_rows.append((url, label))

    df = pd.DataFrame(noisy_rows, columns=["url", "label"])
    df = df.drop_duplicates(subset="url").reset_index(drop=True)
    return df


if __name__ == "__main__":
    df = build_dataset()
    df.to_csv("data/urls_labeled.csv", index=False)
    print(f"Saved {len(df)} rows to data/urls_labeled.csv")
    print(df["label"].value_counts())
