# How it works (and how to explain it in an interview)

Short answers to the questions an interviewer is most likely to ask about this project.

## What is RAG and why use it here?
Retrieval-augmented generation: first search a document collection for the passages relevant to a question, then give only those passages to the language model and ask it to answer from them. Here it means answers come from the actual regulation, can cite the article, and can be checked. Without retrieval, the model answers from memory and may invent or misremember percentages and deadlines.

## Why split by article?
Legal text is cited by article, and an article is usually one coherent rule. If a chunk mixed the end of Article 18 with the start of Article 19, a retrieved chunk could mix two rules and the citation would be ambiguous. Very long articles are split into overlapping windows, and each window repeats the article heading so it still says where it comes from.

## Why both BM25 and embeddings?
- **BM25** is keyword search with term weighting. It is good at exact terms: "Artikel 19", "60 Minuten", "Fahrrad".
- **Embeddings** turn text into vectors so that texts with similar meaning are close together. They are good at paraphrase: "my train was really late" ↔ "delay".
- **Reciprocal rank fusion** combines the two ranked lists: each document gets 1/(60 + rank) from each list. It needs no weights to tune and is robust when one method fails.

## What is special about German?
German writes compound words together: "Fahrpreisentschädigung" contains "Entschädigung". Plain keyword search would miss that match, so long words are also indexed as overlapping 5-letter pieces. Umlauts are folded (ä → a) so spelling variants still match.

## How do you stop the model from making things up?
1. The prompt says: use only the numbered sources, cite them, and reply `NOT_IN_SOURCES` if they don't answer.
2. The code checks the reply: an answer without a valid citation is treated as unsupported and replaced by a refusal.
3. Temperature is 0, so answers are as repeatable as the model allows.
This reduces hallucination but does not eliminate it; that is why the evaluation exists.

## How do you know it works?
`eval/questions.jsonl` has questions labelled with the article that answers them.
- **hit@k**: the share of questions where the right article is in the top k results.
- **MRR** (mean reciprocal rank): 1 if the right article is first, 0.5 if second, and so on, averaged.
- **Refusal rate on out-of-scope questions**: the system should say "I don't know" for ticket prices or routes.
- **Required figures**: the answer to "75 minutes late?" must contain "25".
An LLM's output is non-deterministic, so these are measured over a question set rather than judged from one demo.

## What would you improve next?
- Grow the question set and have each label checked by a second person.
- Add a faithfulness judge (a second model call that checks each sentence against its cited source) and validate the judge against human labels.
- Add national rules (EVO) and DB's own conditions, and handle conflicts between them.
- Connect to RailIntel so a user can look up the actual delay of their train.
