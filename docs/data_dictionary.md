# Derived feature dictionary

All numeric features are extracted independently for each message.

| Feature | Definition |
|---|---|
| character_count | Number of characters in the message |
| word_count | Count of alphabetic token matches |
| digit_count | Number of digit characters |
| exclamation_count | Count of exclamation marks |
| uppercase_ratio | Uppercase characters divided by alphabetic characters; denominator at least 1 |
| phone_candidates | Count of heuristic telephone-like strings containing 10–15 digits |
| url_candidates | Count of heuristic URL-like strings with an apparent domain |
| keyword_count | Total occurrences of the six selected terms, case-insensitive with word boundaries |
| keyword_free | Occurrences of free |
| keyword_call | Occurrences of call |
| keyword_claim | Occurrences of claim |
| keyword_winner | Occurrences of winner |
| keyword_urgent | Occurrences of urgent |
| keyword_limited | Occurrences of limited |
| label | Original dataset class, ham or spam |

The raw message, matched number, and matched URL are intentionally absent from the derived feature table. Candidate matches are heuristic and may be incomplete or inaccurate.
