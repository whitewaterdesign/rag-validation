# RAG and LLM Metrics

## 1. BLEU (translation ❌)

BLEU (Bilingual Evaluation Understudy).  Used to evaluate mainly the quality of the generated text.
Used especially in the context of language translation - e.g. Google Translate.
How close is the machine-generated text to a human reference translation?

BLEU measures n-gram overlap between:

Candidate sentence – produced by the model
Reference sentence(s) – written by humans

An n-gram is a sequence of n words.

Examples:

1-gram (unigram): cat
2-gram (bigram): the cat
3-gram: the cat sits

BLEU checks how many of the candidate sentence’s n-grams appear in the reference translation.

$$
BLEU = BP \times exp(\sum_{n=1}^{N} w_n~log~p_n)
$$

It is insensitive to meaning and word order sensitivity.

Not fit for purpose.

## 2. ROUGE (text summarisation)

ROUGE (Recall-Oriented Understudy for Gisting Evaluation) is a set of automatic metrics used to evaluate text summarization and other text generation tasks by comparing a machine-generated summary with reference summaries written by humans.

Like BLEU, but focusses on recall:

**How much of the important information from the reference summary was captured by the model?**

ROUGE checks shared words, phrases, or sequences between the two texts.

Main ROUGE Variants

### 1. ROUGE-N

Measures n-gram overlap between generated and reference summaries.

Example:

Reference:

```
The patient developed severe hypertension.
```

Generated:

```
The patient developed hypertension.
```

ROUGE-1 (unigrams) overlap:

- patient
- developed
- hypertension

Score reflects how many reference words appear in the generated summary.

Typical metrics:

- ROUGE-1 → single word overlap
- ROUGE-2 → two-word phrase overlap

### 2. ROUGE-L

Based on Longest Common Subsequence (LCS).

This measures the longest shared sequence of words that appear in the same order.

Example:

Reference


```
The doctor treated the patient with antibiotics
```

Generated

```
The doctor treated the patient
```

The LCS is:

The doctor treated the patient

ROUGE-L rewards correct ordering and sentence structure.

### 3. ROUGE-S (Skip-Bigram)

Measures skip-bigrams: pairs of words that appear in the same order but not necessarily adjacent.

Example:

Reference

```
The patient had severe chest pain
```

Skip-bigrams include:

- patient → pain
- severe → pain

This captures semantic relationships even when words are separated.

Hold for now, but could be useful.

Downsides, it only checks word overlap, not meaning.  It's sensitive to wording.  It can reward longer summaries.

## 3. BERTScore

BERTScore is an evaluation metric used in natural language processing (NLP) to measure how semantically similar a generated sentence is to a reference sentence.

It uses vector embeddings under the hood rather than word-level similarity.
This captures meaning rather than just exact word matches.

BERTScore evaluates generated text by comparing the semantic similarity of word embeddings, rather than simple word overlap.

Downsides - measures embedding similarity, not logical correctness. Requires reference texts.

Not good for factual correctness, long-document evaluation.  Good for summaries, semantic similarity, paraphrasing, LLM output comparison.

## 4. Retrieval metrics

Retrieval metrics, are metrics such as:

-   Recall\@k
-   Precision\@k
-   MRR
-   nDCG
-   AP/MAP

Which are used to give a score as to how well the RAG is able to
retrieve the correct documents / chunks.

The most popular Python library for this is
[pytrec_eval](https://github.com/cvangysel/pytrec_eval) @Gysel2018

You give it the correct chunk ids and it will compare those with the output chunk ids.

[//]: # (## 1. BLEU)

[//]: # ()
[//]: # (## 1. BLEU)

[//]: # ()
[//]: # (## 1. BLEU)

## References {#references .unnumbered}
