"""
Lexical, structural, and domain-based URL feature extraction for phishing detection.
"""

from collections import Counter
import math
import re
from typing import Dict, Iterable, List
from urllib.parse import urlparse

import pandas as pd
import tldextract

# Offline Public Suffix List extractor (no network requests during inference)
_EXTRACTOR = tldextract.TLDExtract(suffix_list_urls=None)

SUSPICIOUS_KEYWORDS = (
    "login",
    "verify",
    "update",
    "secure",
    "account",
    "bank",
    "free",
    "confirm",
)

IPV4_PATTERN = re.compile(r"^(?:\d{1,3}\.){3}\d{1,3}$")

FEATURE_NAMES: List[str] = [
    "url_length",
    "hostname_length",
    "path_length",
    "dot_count",
    "hyphen_count",
    "at_count",
    "question_count",
    "percent_count",
    "equal_count",
    "digit_count",
    "subdir_count",
    "has_https",
    "has_ip",
    "subdomain_count",
    "url_entropy",
    "suspicious_keyword_count",
]


def normalize_url(url: str) -> str:
    """Strip whitespace and ensure a scheme is present so `urlparse` works reliably."""
    cleaned = str(url).strip()
    if not cleaned:
        return ""
    if "://" not in cleaned:
        cleaned = f"http://{cleaned}"
    return cleaned


def shannon_entropy(text: str) -> float:
    """Compute Shannon entropy (bits per character) of `text`."""
    if not text:
        return 0.0
    length = len(text)
    counts = Counter(text)
    return -sum((c / length) * math.log2(c / length) for c in counts.values())


def extract_features(url: str) -> Dict[str, float]:
    """Extract lexical, structural, and domain features from a single URL."""
    normalized = normalize_url(url)
    parsed = urlparse(normalized)
    hostname = (parsed.hostname or "").lower()
    path = parsed.path or ""
    lowered_url = normalized.lower()

    ext = _EXTRACTOR(normalized)
    subdomain_parts = [p for p in ext.subdomain.split(".") if p] if ext.subdomain else []
    subdir_parts = [p for p in path.split("/") if p]

    has_ip = 1.0 if IPV4_PATTERN.match(hostname) else 0.0
    keyword_hits = sum(lowered_url.count(kw) for kw in SUSPICIOUS_KEYWORDS)

    return {
        "url_length": float(len(normalized)),
        "hostname_length": float(len(hostname)),
        "path_length": float(len(path)),
        "dot_count": float(normalized.count(".")),
        "hyphen_count": float(normalized.count("-")),
        "at_count": float(normalized.count("@")),
        "question_count": float(normalized.count("?")),
        "percent_count": float(normalized.count("%")),
        "equal_count": float(normalized.count("=")),
        "digit_count": float(sum(ch.isdigit() for ch in normalized)),
        "subdir_count": float(len(subdir_parts)),
        "has_https": 1.0 if parsed.scheme.lower() == "https" else 0.0,
        "has_ip": has_ip,
        "subdomain_count": float(len(subdomain_parts)),
        "url_entropy": round(shannon_entropy(normalized), 4),
        "suspicious_keyword_count": float(keyword_hits),
    }


def extract_features_batch(urls: Iterable[str]) -> pd.DataFrame:
    """Extract feature vectors for an iterable of URLs as an ordered DataFrame."""
    rows = [extract_features(u) for u in urls]
    return pd.DataFrame(rows, columns=FEATURE_NAMES)


def explain_risk_indicators(features: Dict[str, float]) -> List[str]:
    """Return human-readable security risk indicators derived from URL features."""
    indicators: List[str] = []

    if features["has_https"] == 0.0:
        indicators.append("Does not use HTTPS encryption (`http://`).")
    if features["has_ip"] == 1.0:
        indicators.append("Uses a raw IP address instead of a domain name.")
    if features["at_count"] > 0:
        indicators.append("Contains `@` symbol, which can obscure the true destination host.")
    if features["subdomain_count"] >= 2:
        indicators.append(
            f"Has {int(features['subdomain_count'])} subdomains (common in brand impersonation)."
        )
    if features["suspicious_keyword_count"] >= 2:
        indicators.append(
            f"Contains {int(features['suspicious_keyword_count'])} suspicious phishing keywords."
        )
    elif features["suspicious_keyword_count"] == 1:
        indicators.append("Contains a sensitive action keyword (e.g., login/verify/secure).")
    if features["hyphen_count"] >= 3:
        indicators.append(f"Contains {int(features['hyphen_count'])} hyphens in the URL.")
    if features["url_length"] >= 75:
        indicators.append(f"Unusually long URL ({int(features['url_length'])} characters).")
    if features["percent_count"] > 0:
        indicators.append("Contains percent-encoded characters (`%`), often used for obfuscation.")
    if features["url_entropy"] >= 4.4:
        indicators.append(f"High character entropy ({features['url_entropy']:.2f} bits).")

    if not indicators:
        indicators.append("No major lexical or structural phishing indicators detected.")

    return indicators
