# Test set guide

This is for the people who write and judge the Hinglish Search test set, and for the person running it.

The test set measures how well search understands the way people really type. A model can only be tested fairly on what real people wrote. That is why your typing matters, slips included.

This guide has no sample queries, on purpose. A sample would become the spelling everyone copies.

## Rules for writers

1. **Think of a real need.** Remember something you actually wanted to find out. The prompt on screen is only a nudge. If it brings nothing to mind, press Esc for another, or write your own need and tick "My own need".
2. **Type as on a phone.** Use your usual mix of Hindi and English, in English letters. A Hindi word in Hindi script is fine now and then, if that is how you type.
3. **Leave your slips in.** Do not fix spelling. Do not tidy it up.
4. **No LLM help.** Do not ask ChatGPT, Claude, Gemini or anything like them. Do not paste.
5. **Do not read the FAQ first.** Do not look anything up. Write before you see any answer.
6. **Do not open `data/train` or `data/pilot` before you finish.** They would shape how you write.
7. **Leave out real personal details.** No phone, account or ID numbers, and no email. Queries get published.
8. **Use one pseudonym, always the same one.** Make up a word. Do not use your real name. One person with two pseudonyms makes the benchmark's writer count false.

## Your grant

Before your first query you grant your work under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). This lets the project publish your queries and judgments, and lets others reuse them, as long as they credit your pseudonym. Without this grant your rows cannot join the set.

## How to write

**At the computer running the app.** Open the address it prints. Pick a pseudonym, tick the grant and start. Narrow the window so it feels like a phone.

1. Type your query and press Enter.
2. Press the numbers for the tags that fit. Short, long and mixed script are set for you.
3. Press Enter to save.

The app runs on that one computer only, so a phone cannot reach it.

**On your own phone.** Use the Google Form the owner sends you. Nothing needs installing.

## Rules for judges

You see one query and its documents, one at a time. The documents are in a fixed mixed order. Nothing shows which search system found them.

**Judge the answer, not the topic.** A page on the same subject is not enough.

| Key | Means | Ask yourself |
|---|---|---|
| 2 | Answers | Could the person who typed this stop reading here? |
| 1 | Partly helps | Does it give a real part of the answer, but they must look further? |
| 0 | Does not answer | Is it only on the same subject, or on something else? |

For example, someone asks how to change the name on a library card. A page with the steps is a 2. A page with some steps that sends them elsewhere for the rest is a 1. A page of library opening hours is a 0, even though it is about the library.

- **Their own case.** If someone asks about their own case, a page that says how to check it counts as an answer.
- **Judge every document.** Zeros count. They show that someone checked.
- **Search if the pool missed one.** Press `/` to search all documents. Open what you find and judge it.
- **No answer at all.** After every document has a 0, and a search finds nothing, press `n` to mark the query as having no answer in the corpus. Undo appears for a few seconds if you slip.
- **You cannot edit a query.** Judge it as written, even if it is odd.

Keys: `0`, `1` and `2` judge. Left and right arrows move between documents. `p` goes back to the last query. `n` marks no answer. `/` searches.

**Second judge.** Choose "Second judge sample" when you sign in. You judge a fixed 10% of the queries without seeing the first judge's work. You cannot second-judge a query you judged yourself.

## For the person running it

Run these from the project folder, in this order. Each step refuses to run out of turn.

```bash
alias annotate=".venv/bin/python -m hinglish_search.annotate"

annotate serve                         # open the app; friends write queries
annotate import-csv form.csv           # add the Google Form rows; safe to repeat
annotate allocate                   # once: give each writer A to E a random 50 situations
annotate forms                      # write the script that creates one Google Form per writer
annotate import-form form_A.csv --writer A   # add one writer's answers; safe to repeat
annotate coverage                      # check progress against the targets
annotate freeze-queries v1.0           # writing ends here
annotate pool                          # needs the models; slow the first time
annotate serve                         # friends judge, then a second judge
annotate agreement                     # Cohen's kappa between the two judges
annotate freeze-judgments              # judging ends here
```

Build the corpus before anyone starts. Pooling records it, and judging stops if it changes afterwards.

**Make the Google Form with these questions.** Turn off email collection.

| Question title | Type | Needed |
|---|---|---|
| `query` | Short answer | Yes |
| `writer` | Short answer: their pseudonym | Yes |
| `grant` | Tick box: "I grant my queries under CC BY 4.0, credited to my pseudonym" | Yes |
| `tags` | Tick boxes, using the labels shown in the app | No |

Download the responses as CSV to import them. If you hold grants in writing some other way, add `--grants-held`.

**Do not show the coverage report to writers.** If someone sees a spelling is under target, they start typing it on purpose, and the check then measures the report. Ask for more queries by need, never by spelling.

**Targets.** At least 3 writers, nobody above 60%. About 500 queries. At least 150 test queries reaching held-out documents. Mixed script near 5%. About 50 queries with no answer.

**Keep a copy.** Copy `data/testset` somewhere safe after each session. There is no undo.

## Writing with one form per writer

This is the plan for the 500 queries. There are five writers, A to E, one of them the owner.

1. **Split the situations.** Run `annotate allocate`. Each writer gets 50 of the 100 situations, chosen at random with a saved seed. Each situation goes to two or three writers.
2. **Make the forms.** Run `annotate forms`. Paste the file it writes into script.google.com and run `createAllForms` once. This creates five forms. Each form shows only that writer's situations, two boxes each, with a pseudonym and the CC BY 4.0 tick box at the top.
3. **Send each writer their form.** Each form's own link goes to one writer. Nobody else gets it.
4. **Download the answers.** In each form, open Responses and download the CSV. Keep the file name clear, for example `form_A.csv`.
5. **Import them.** Run `annotate import-form form_A.csv --writer A`, and do the same for B to E. Each import reports what was added, what was already there, what was blank, and what was rejected, with the reason.

Rules the importer enforces: a form can only add its own writer's situations, a missing grant tick adds nothing, and a person's latest submission is the one that counts. Importing a file again adds nothing new.

Each writer writes two different real needs for each situation, not two rewordings of one need. Blank boxes are fine.

## What the files hold

| File in `data/testset` | Holds |
|---|---|
| `queries.jsonl` | The queries |
| `qrels.jsonl` | The main judgments, including zeros |
| `no_answer.jsonl` | Queries the corpus cannot answer |
| `no_answer_qrels.jsonl` | The zeros those queries were given |
| `qrels_second.jsonl` | The second judge's judgments |
| `pool.jsonl` | The documents to judge, per query, shuffled |
| `pool_meta.json` | How the pool was made, with no link from a system to a document |
| `grants.jsonl` | Each person's CC BY 4.0 grant |
| `MANIFEST.json` | The freezes and their fingerprints |

## How long it takes

About 18 hours for 500 queries plus about 5,000 judgments, split across the writers. That is 500 queries at 1.5 minutes each, about 12.5 hours, plus 5,000 judgments at 4 seconds each, about 5.5 hours. With three people sharing evenly, plan on about 6 hours each. Short sessions work better than one long one.
