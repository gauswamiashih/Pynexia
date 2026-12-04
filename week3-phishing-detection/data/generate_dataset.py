"""
Generate a realistic, balanced labeled URL dataset (`data/phishing_urls.csv`)
with 2,400 samples (1,200 legitimate, 1,200 phishing) for training and testing.
"""

from pathlib import Path
import random
from typing import List, Tuple

import pandas as pd

OUTPUT_PATH = Path(__file__).resolve().parent / "phishing_urls.csv"

LEGIT_DOMAINS = [
    "google.com", "github.com", "microsoft.com", "apple.com", "amazon.com",
    "wikipedia.org", "stackoverflow.com", "python.org", "mozilla.org",
    "linkedin.com", "netflix.com", "openai.com", "kaggle.com", "mit.edu",
    "stanford.edu", "harvard.edu", "bbc.co.uk", "nytimes.com", "cloudflare.com",
    "digitalocean.com", "stripe.com", "paypal.com", "adobe.com", "dropbox.com",
    "coursera.org", "edx.org", "khanacademy.org", "nasa.gov", "nih.gov",
]

LEGIT_SUBDOMAINS = ["", "", "", "www.", "docs.", "blog.", "support.", "developer.", "api."]

LEGIT_PATHS = [
    "",
    "/",
    "/about",
    "/pricing",
    "/docs/getting-started",
    "/blog/2025/machine-learning-guide",
    "/products/cloud-storage",
    "/courses/python-programming",
    "/research/publications",
    "/help/articles/security-overview",
    "/search?q=data+science",
    "/login",
    "/account/settings",
]

PHISH_BRANDS = [
    "paypal", "apple", "microsoft", "amazon", "netflix", "chase", "wellsfargo",
    "bankofamerica", "google", "instagram", "facebook", "linkedin", "dropbox",
    "dhl", "fedex", "irs", "coinbase", "binance",
]

PHISH_TLDS = ["tk", "ml", "ga", "cf", "xyz", "top", "ru", "info", "click", "biz"]

PHISH_ACTIONS = [
    "login", "verify", "update", "secure", "account", "bank", "confirm", "free",
    "signin", "validation", "unlock", "billing",
]

PHISH_HOST_MODIFIERS = [
    "secure-login", "account-verify", "update-billing", "auth-portal",
    "customer-support", "security-alert", "confirm-identity", "webscr-check",
]


def build_legitimate_urls(rng: random.Random, target_count: int) -> List[str]:
    """Generate unique realistic legitimate URLs."""
    urls = set()
    while len(urls) < target_count:
        domain = rng.choice(LEGIT_DOMAINS)
        sub = rng.choice(LEGIT_SUBDOMAINS)
        path = rng.choice(LEGIT_PATHS)
        if path and rng.random() < 0.35:
            path = f"{path}/{rng.randint(10, 999)}"
        url = f"https://{sub}{domain}{path}"
        urls.add(url)
    return sorted(urls)


def build_phishing_urls(rng: random.Random, target_count: int) -> List[str]:
    """Generate unique realistic phishing URLs across multiple attack patterns."""
    urls = set()
    while len(urls) < target_count:
        pattern = rng.randint(1, 5)
        brand = rng.choice(PHISH_BRANDS)
        action = rng.choice(PHISH_ACTIONS)
        action2 = rng.choice(PHISH_ACTIONS)
        tld = rng.choice(PHISH_TLDS)
        modifier = rng.choice(PHISH_HOST_MODIFIERS)
        scheme = "http" if rng.random() < 0.72 else "https"
        token = f"{rng.randint(10000, 999999)}"

        if pattern == 1:
            # Brand impersonation via multi-level subdomains + suspicious keywords
            url = (
                f"{scheme}://{brand}.com.{modifier}-{rng.randint(10, 99)}.{tld}/"
                f"{action}/{action2}?session={token}&ref={brand}"
            )
        elif pattern == 2:
            # Raw IPv4 address in hostname
            ip = f"{rng.randint(11, 223)}.{rng.randint(0, 255)}.{rng.randint(0, 255)}.{rng.randint(1, 254)}"
            url = f"http://{ip}/{brand}/{action}.php?id={token}&{action2}=true"
        elif pattern == 3:
            # '@' symbol redirection trick
            url = (
                f"{scheme}://{brand}.com@{modifier}.{tld}/"
                f"auth/{action}?token={token}%20verify"
            )
        elif pattern == 4:
            # Excessive hyphens & percent-encoding
            url = (
                f"{scheme}://{brand}-{action}-{action2}-center-{rng.randint(1, 99)}.{tld}/"
                f"portal/index.html?user%3D{token}&next={action2}"
            )
        else:
            # Deep nested subdirectories with misleading domain
            url = (
                f"{scheme}://service-{brand}-{modifier}.{tld}/"
                f"v1/{action}/user/{action2}/form/{token}/confirm.php?free=1"
            )

        urls.add(url)
    return sorted(urls)


def generate_dataset(
    output_path: Path = OUTPUT_PATH, samples_per_class: int = 1200, seed: int = 42
) -> pd.DataFrame:
    """Create and save a balanced CSV dataset with `url` and `label` columns."""
    rng = random.Random(seed)
    legit = build_legitimate_urls(rng, samples_per_class)
    phish = build_phishing_urls(rng, samples_per_class)

    rows: List[Tuple[str, int]] = [(u, 0) for u in legit] + [(u, 1) for u in phish]
    rng.shuffle(rows)

    df = pd.DataFrame(rows, columns=["url", "label"])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    return df


if __name__ == "__main__":
    dataset = generate_dataset()
    counts = dataset["label"].value_counts().to_dict()
    print(f"Generated {len(dataset)} URLs -> {OUTPUT_PATH}")
    print(f"Class distribution (0=Legitimate, 1=Phishing): {counts}")
