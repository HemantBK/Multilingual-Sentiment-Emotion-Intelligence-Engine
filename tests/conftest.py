"""Shared test fixtures for the multilingual sentiment pipeline."""

import pytest


@pytest.fixture
def sample_texts() -> dict[str, list[str]]:
    """Sample texts in each supported language for testing."""
    return {
        "en": [
            "I love this product, it's absolutely amazing!",
            "This is the worst experience I've ever had.",
            "The weather is cloudy today.",
        ],
        "hi": [
            "\u092f\u0939 \u092c\u0939\u0941\u0924 \u0905\u091a\u094d\u091b\u093e \u0939\u0948, \u092e\u0941\u091d\u0947 \u092c\u0939\u0941\u0924 \u092a\u0938\u0902\u0926 \u0939\u0948!",
            "\u092f\u0939 \u092c\u0939\u0941\u0924 \u092c\u0941\u0930\u093e \u0905\u0928\u0941\u092d\u0935 \u0925\u093e\u0964",
            "\u0906\u091c \u092e\u094c\u0938\u092e \u092c\u093e\u0926\u0932 \u0939\u0948\u0964",
        ],
        "es": [
            "Me encanta este producto, es maravilloso!",
            "Esta es la peor experiencia que he tenido.",
            "El clima esta nublado hoy.",
        ],
        "fr": [
            "J'adore ce produit, c'est absolument incroyable!",
            "C'est la pire experience que j'ai jamais eue.",
            "Le temps est nuageux aujourd'hui.",
        ],
        "ja": [
            "\u3053\u306e\u88fd\u54c1\u306f\u7d20\u6674\u3089\u3057\u3044\u3067\u3059\uff01\u5927\u597d\u304d\u3067\u3059\u3002",
            "\u3053\u308c\u306f\u6700\u60aa\u306e\u7d4c\u9a13\u3067\u3057\u305f\u3002",
            "\u4eca\u65e5\u306f\u66c7\u308a\u3067\u3059\u3002",
        ],
        "hi-en": [
            "Yeh movie bahut amazing hai, I really loved it!",
            "This product is bakwas, bilkul kharab hai.",
            "Aaj weather thoda cloudy hai.",
        ],
    }


@pytest.fixture
def sentiment_labels() -> list[str]:
    """Valid sentiment labels."""
    return ["positive", "neutral", "negative"]


@pytest.fixture
def emotion_labels() -> list[str]:
    """6 Ekman emotion labels."""
    return ["anger", "disgust", "fear", "joy", "sadness", "surprise"]
