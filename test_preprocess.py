from src.preprocess import clean_text, get_sentiment

assert clean_text("I can't use it!") == "i can not use it"
assert clean_text("Not GOOD<br />") == "not good"
assert clean_text("12345 !!!") == ""
assert get_sentiment(5) == "Positive"
assert get_sentiment(3) == "Neutral"
assert get_sentiment(1) == "Negative"

print("All tests passed")