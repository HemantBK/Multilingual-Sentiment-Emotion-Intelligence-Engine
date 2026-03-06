"""Tests for the dataset registry module."""

from src.config.dataset_registry import (
    ALL_DATASETS,
    CODE_SWITCHING_DATASETS,
    EMOTION_DATASETS,
    EMOTION_TO_SENTIMENT,
    GOEMOTIONS_TO_EKMAN,
    SENTIMENT_DATASETS,
    DatasetSource,
    EkmanEmotion,
    Language,
    SentimentLabel,
    get_datasets_by_language,
    get_datasets_by_priority,
    get_datasets_by_task,
    get_huggingface_datasets,
)


class TestLanguageEnum:
    def test_monolingual_returns_five_languages(self):
        mono = Language.monolingual()
        assert len(mono) == 5
        assert Language.HINGLISH not in mono

    def test_all_codes_returns_six(self):
        codes = Language.all_codes()
        assert len(codes) == 6
        assert "hi-en" in codes

    def test_language_values(self):
        assert Language.ENGLISH.value == "en"
        assert Language.HINDI.value == "hi"
        assert Language.JAPANESE.value == "ja"
        assert Language.HINGLISH.value == "hi-en"


class TestSentimentLabel:
    def test_from_string_positive(self):
        assert SentimentLabel.from_string("positive") == SentimentLabel.POSITIVE
        assert SentimentLabel.from_string("pos") == SentimentLabel.POSITIVE
        assert SentimentLabel.from_string("2") == SentimentLabel.POSITIVE

    def test_from_string_negative(self):
        assert SentimentLabel.from_string("negative") == SentimentLabel.NEGATIVE
        assert SentimentLabel.from_string("neg") == SentimentLabel.NEGATIVE

    def test_from_string_neutral(self):
        assert SentimentLabel.from_string("neutral") == SentimentLabel.NEUTRAL
        assert SentimentLabel.from_string("mixed") == SentimentLabel.NEUTRAL

    def test_from_stars(self):
        assert SentimentLabel.from_stars(1) == SentimentLabel.NEGATIVE
        assert SentimentLabel.from_stars(2) == SentimentLabel.NEGATIVE
        assert SentimentLabel.from_stars(3) == SentimentLabel.NEUTRAL
        assert SentimentLabel.from_stars(4) == SentimentLabel.POSITIVE
        assert SentimentLabel.from_stars(5) == SentimentLabel.POSITIVE

    def test_label_values(self):
        assert SentimentLabel.NEGATIVE.value == 0
        assert SentimentLabel.NEUTRAL.value == 1
        assert SentimentLabel.POSITIVE.value == 2


class TestEkmanEmotion:
    def test_six_emotions(self):
        assert len(EkmanEmotion) == 6

    def test_emotion_values(self):
        assert EkmanEmotion.JOY.value == "joy"
        assert EkmanEmotion.ANGER.value == "anger"


class TestGoEmotionsMapping:
    def test_all_emotions_mapped(self):
        # 27 GoEmotions labels + "neutral" = 28 entries
        assert len(GOEMOTIONS_TO_EKMAN) == 28

    def test_joy_cluster(self):
        joy_emotions = ["joy", "amusement", "love", "gratitude", "excitement"]
        for emo in joy_emotions:
            assert GOEMOTIONS_TO_EKMAN[emo] == EkmanEmotion.JOY

    def test_neutral_maps_to_none(self):
        assert GOEMOTIONS_TO_EKMAN["neutral"] is None


class TestEmotionToSentiment:
    def test_positive_emotions(self):
        assert EMOTION_TO_SENTIMENT[EkmanEmotion.JOY] == SentimentLabel.POSITIVE
        assert EMOTION_TO_SENTIMENT[EkmanEmotion.SURPRISE] == SentimentLabel.POSITIVE

    def test_negative_emotions(self):
        assert EMOTION_TO_SENTIMENT[EkmanEmotion.ANGER] == SentimentLabel.NEGATIVE
        assert EMOTION_TO_SENTIMENT[EkmanEmotion.SADNESS] == SentimentLabel.NEGATIVE
        assert EMOTION_TO_SENTIMENT[EkmanEmotion.FEAR] == SentimentLabel.NEGATIVE
        assert EMOTION_TO_SENTIMENT[EkmanEmotion.DISGUST] == SentimentLabel.NEGATIVE


class TestDatasetRegistry:
    def test_all_datasets_nonempty(self):
        assert len(ALL_DATASETS) > 0
        assert len(SENTIMENT_DATASETS) > 0
        assert len(EMOTION_DATASETS) > 0
        assert len(CODE_SWITCHING_DATASETS) > 0

    def test_all_datasets_have_required_fields(self):
        for ds in ALL_DATASETS:
            assert ds.name, f"Dataset missing name"
            assert ds.source_id, f"{ds.name} missing source_id"
            assert ds.languages, f"{ds.name} missing languages"
            assert ds.task in ("sentiment", "emotion", "code_switching")
            assert ds.label_column, f"{ds.name} missing label_column"
            assert ds.text_column, f"{ds.name} missing text_column"
            assert 1 <= ds.priority <= 4, f"{ds.name} invalid priority"

    def test_unique_names(self):
        names = [ds.name for ds in ALL_DATASETS]
        assert len(names) == len(set(names)), "Duplicate dataset names found"

    def test_get_by_task(self):
        sentiment = get_datasets_by_task("sentiment")
        assert all(d.task == "sentiment" for d in sentiment)
        assert len(sentiment) == len(SENTIMENT_DATASETS)

    def test_get_by_language(self):
        english = get_datasets_by_language("en")
        assert all("en" in d.languages for d in english)
        assert len(english) >= 3  # At least multilingual_sentiments, sentiment140, go_emotions

    def test_get_by_priority(self):
        priority1 = get_datasets_by_priority(1)
        assert all(d.priority <= 1 for d in priority1)

    def test_get_huggingface_datasets(self):
        hf = get_huggingface_datasets()
        assert all(d.source == DatasetSource.HUGGINGFACE for d in hf)
        # GitHub datasets excluded
        assert all(d.source != DatasetSource.GITHUB for d in hf)

    def test_multilingual_sentiments_is_priority_1(self):
        ms = [d for d in ALL_DATASETS if d.name == "multilingual_sentiments"]
        assert len(ms) == 1
        assert ms[0].priority == 1
        assert set(ms[0].languages) == {"en", "hi", "es", "fr", "ja"}
