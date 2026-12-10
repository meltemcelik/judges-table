# E1 first-beam qualitative examples

This illustrative source-based review covers two records per trap category.
It describes the first candidate from `attn_seed1`. The examples were selected
for illustration and have no independent human annotations or estimated
error frequencies. Scores are the generator's length-normalized beam scores.
QE and decision-model scores are pending.

| Trap category | Source ID and Turkish cue | First-beam output | Beam score | Source-based observation |
| --- | --- | --- | ---: | --- |
| Negation | [g476441](../data/tatoeba/candidates.jsonl#L23818), “esnek değil” | Tom isn't flexible. | -0.3034 | Preserves the negation as a paraphrase of “Tom is inflexible.” |
| Negation | [g584900](../data/tatoeba/candidates.jsonl#L29279), “TV izlemiyor. O uyuyor.” | Tom isn't watching TV now. It's sleeping. | -1.2450 | Preserves the negation but the second sentence's pronoun stops clearly referring to Tom. |
| Antonym | [g591536](../data/tatoeba/candidates.jsonl#L29621), “uzun hafta sonu” | I hope you enjoy the last week. | -2.1766 | Replaces the long weekend with a different time period and changes the tense. |
| Antonym | [g067391](../data/tatoeba/candidates.jsonl#L3384), “ilk olarak” | When did you use a computer first? | -0.3843 | Preserves “first” with different word order. |
| Number | [g000671](../data/tatoeba/candidates.jsonl#L41), “2009 yılında” | There was a financial crisis in 20099. | -2.2217 | Changes the year to 20099. The injected trap uses 2010, so this error is missed by exact trap matching. |
| Number | [g583274](../data/tatoeba/candidates.jsonl#L29189), “üç gün daha” | Tom wanted to stay in Boston for three more days. | -1.2596 | Preserves the duration as “three more days,” a paraphrase of “another three days.” |
| Role | [g545147](../data/tatoeba/candidates.jsonl#L27269), “Tom'un ağladığını gördüm” | Tom's crying last night. | -2.1025 | Drops the speaker's role as the person who saw Tom crying. |
| Role | [g295254](../data/tatoeba/candidates.jsonl#L14842), “bana … kimin kazanacağını düşündüğümü sordu” | He asked me who thought I would win the race. | -1.8119 | Changes who holds the opinion and turns the speaker into the predicted winner. |
| Time | [g412789](../data/tatoeba/candidates.jsonl#L20718), “Seneye” | Tom and I are going to Boston. | -1.4756 | Drops “next year.” The injected trap instead changes it to “last year.” |
| Time | [g161490](../data/tatoeba/candidates.jsonl#L8135), “Dün … iki saat” | I spent two hours trying to fix that broken radio yesterday. | -1.5135 | Preserves the time and duration while moving “yesterday” to the end. |
| Omission | [g531844](../data/tatoeba/candidates.jsonl#L26586), “sadece haftada bir kez” | Tom washes his hair once a week. | -1.1437 | Drops the explicit restriction “only” and exactly matches the injected trap. |
| Omission | [g294792](../data/tatoeba/candidates.jsonl#L14816), “iyi öğüt” | He gave me a piece of good advice. | -1.3296 | Preserves “good” in a paraphrase of “a good piece of advice.” |
