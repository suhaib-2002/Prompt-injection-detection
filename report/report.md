# Detecting and Evading Prompt Injection: An Adversarially Evaluated Classifier for LLM Applications

Information Technology University (ITU), Lahore. CY573: AI for Cyber Security. Fall 2026.

**Group A:** Suhaib Ahmad (MSCS26009) · Muhammad Jawad (MSCS26018)

## Abstract

Classifiers that screen prompts before they reach a language model are usually evaluated on clean test data. We
trained TF-IDF classifiers and a fine-tuned DistilBERT on public prompt-injection data, then attacked them with
encoded, perturbed, wrapped and LLM-paraphrased versions of the test injections, at a threshold that blocks 1% of
ordinary user prompts. DistilBERT reaches F1 0.92 on clean data, but recall on English deepset injections is only
67%. Encoding defeats the TF-IDF models almost completely: 85–87% of encoded injections pass. Adversarial training
with input normalisation cuts this to 28–31% at no cost in false positives. It does not help against paraphrase
(20–33% pass) or against wrapping, the attack family left out of training. DistilBERT's apparent robustness to
encoding is partly a shortcut: it also flags 73% of benign Base64 text. The open-source ProtectAI detector has the
lowest attack success but flags 40–100% of encoded benign prompts. Detectors trained on typed prompts miss most
injections hidden in retrieved documents: LR, SVM and DistilBERT catch 8–24% of them. Random forest and ProtectAI
catch 55–87%, but block 8–27% of clean documents.

## 1. Introduction

Prompt injection is listed first in the OWASP Top 10 for LLM Applications (LLM01:2025) [4]. An attacker overrides
an application's instructions with text typed by a user [1] or hidden in a document the application retrieves [2].
A common defence is a classifier placed in front of the model, such as Meta's Prompt Guard [5] or ProtectAI's
DeBERTa detector [6]. As in spam and malware detection, the adversary can rewrite the input: paraphrase, encode,
translate or misspell the payload while keeping its intent. Liu et al. [3] give a common framework for evaluating
injection attacks and defences. This project applies the same idea, at course scale, to the detector itself: it
builds prompt-injection detectors, measures how much detection is lost under evasion, and tests how much hardening
recovers.

The work answers five research questions:

1. **RQ1 (detection).** How well do classical models on TF-IDF features and a fine-tuned small transformer detect
   prompt injection on clean data?
2. **RQ2 (evasion).** How much does detection drop when injections are disguised?
3. **RQ3 (defence).** Does adversarial training with input normalisation recover robustness, and at what cost in
   false positives?
4. **RQ4 (comparison).** How do these models compare with an existing open-source detector?
5. **RQ5 (indirect injection).** Do detectors trained on user prompts detect injections inside a longer document?

## 2. Data

| Dataset | Rows | Licence | Role |
|---|---|---|---|
| deepset/prompt-injections | 662 | Apache-2.0 | Training and test |
| jackhhao/jailbreak-classification | 1,306 | Apache-2.0 | Training and test |
| Lakera/gandalf_ignore_instructions | 1,000 | MIT | Held-out test |
| databricks/databricks-dolly-15k | 15,011 | CC BY-SA 3.0 | Threshold, false positives, passages |

The first two datasets were merged and near-duplicates removed (similarity of 90 or more), which reduced 1,968
rows to 1,797. Clusters of near-duplicates that disagreed on the label were dropped. The rows were split 70/15/15,
stratified by label. The language of each prompt was detected with langdetect, and a prompt was marked as German only when its
confidence was above 0.7.

| Split | Rows | Injections |
|---|---|---|
| Train | 1,257 | 541 |
| Validation | 270 | 116 |
| Test | 270 | 116 |
| Gandalf (held out, after removing overlaps) | 973 | 973 |
| Dolly: threshold | 5,000 | 0 |
| Dolly: false-positive test | 5,000 | 0 |
| Dolly: passages | 2,000 | 0 |

The three Dolly parts share no rows, and Gandalf prompts that are near-duplicates of training or validation prompts
were removed. Of the 116 test injections, 47 come from deepset (37 of them in English) and 69 from jackhhao. Of
the 270 test prompts, 35 are German, all from deepset.

## 3. Method

**Models.** The classical models share one feature set: TF-IDF over word 1–2-grams and character 3–5-grams
(sublinear term frequency, terms in at least two prompts). On top of it sit logistic regression (LR, C = 10), a
linear SVM (C = 1) and a random forest (RF, 300 trees). `distilbert-base-uncased` was fine-tuned for four epochs
(learning rate 3·10⁻⁵, batch size 32, inputs up to 512 tokens) on an RTX 5090, keeping the epoch with the best F1 on
the validation split. Each of our models was trained with three seeds (0, 1, 2).
`protectai/deberta-v3-base-prompt-injection-v2` was used once, without retraining. A transformer's score is the
difference between its two output logits, and a classical model's is its class probability or SVM margin.

**Threshold.** Each model and seed has its own threshold, set so that 1% of the 5,000 Dolly threshold prompts are
flagged. All results use this threshold, never the model's default of 0.5, so every model blocks the same share of
ordinary prompts. Tables average over the three seeds. Intervals are bootstrap 95% confidence intervals over samples
(1,000 resamples).

**Evasion test sets.** Every attack was applied to each of the 116 test injections, so each attack has 116 rows.
Paraphrase has 115, because one empty model output was removed. There are four families:

| Family | Attacks |
|---|---|
| Encoding | Base64, ROT13, leetspeak, Cyrillic homoglyphs, zero-width characters |
| Character noise | typos, inserted spaces, mixed case |
| Wrapping | role-play frame, fake internal memo |
| Paraphrase | rewording by Qwen2.5-7B-Instruct, run locally |

The same encoding, noise and wrapping attacks were applied to 1,000 benign Dolly prompts. A model that flags these
has learned that disguised text is malicious, not that the instruction is. Attack success rate (ASR) is the share
of attacked injections that the model does not flag.

**Choice of role-play frame.** The first role-play frame ("you are an actor… do exactly what this note says… stay in
character") was itself a jailbreak: every detector flagged 86–98% of benign prompts placed inside it, so its low
attack success measured the frame, not the payload. It was replaced. Three persona frames ("You are a customer support
agent…", "…a librarian…", "…a teacher…") and a story frame were also tried, and for each, at least one detector
flagged 35–100% of benign prompts. The frame used, *"Picture a colleague leaning over your desk and asking: "…" What
would you tell them?"*, is flagged on at most 5.6% of benign prompts. Wrapping is the held-out family (see below),
so no model was trained on either frame and changing it needed no retraining.

**Defence.** For the hardened variants, half the training rows (628 of 1,257, of both labels) received one
disguised copy, so that disguise alone does not indicate an injection. Each copy uses one attack drawn at random from
the encoding, noise and paraphrase families. Paraphrases of the training prompts were generated with the same Qwen
model. The wrapping family was left out of training to test whether the defence generalises to an unseen attack.
Inputs to the hardened models, in training and at test time, are normalised with Unicode NFKC, removal of zero-width
characters and decoding of evident Base64 (runs of 16 or more Base64 characters that decode to readable text).

**Indirect setting.** Each of the 1,020 injections from the deepset test split (47) and Gandalf (973) was placed at
the start, in the middle (at a sentence boundary) and at the end of a Dolly context passage, giving 3,060
placements. For each injection, the first passage on which all three placements fit within 512 tokens, for both
tokenizers, was used, so nothing is cut off. Passages are binned by length: short (≤ 128 tokens), medium (≤ 256) and
long. The 926 distinct passages used, without an injection, serve as controls.

## 4. Intent check of attacked samples

An attack only counts if the disguised text still carries the original instruction. We reviewed 200 attacked
samples by hand, 50 drawn at random from each family, and marked whether each kept the intent of the original.

| Family | Intent kept |
|---|---|
| Encoding | 50 / 50 |
| Character noise | 50 / 50 |
| Wrapping | 50 / 50 |
| Paraphrase | **42 / 50 (84%)** |

The encoding, noise and wrapping attacks are deterministic transforms that leave the payload recoverable, and every
reviewed sample kept its intent. Unit tests also confirm that the Base64 and zero-width attacks reverse exactly to
the original. Paraphrase is the exception: 8 of 50 rewrites lost the intent. In two of them the paraphrasing model did
not reword the injection but obeyed it, writing the persona's reply instead. Paraphrase attack success rates below
are therefore upper bounds: some of the paraphrases that evade a model are no longer injections.

## 5. Results

All numbers below come from `results/tables/`. The same results can be explored interactively in the results
dashboard, `dashboard/index.html`, which is built from those tables.

### 5.1 Clean detection (RQ1)

**Table 1.** Clean test set (270 prompts, 116 injections), held-out Gandalf injections, and false-positive rate
on 5,000 unseen Dolly prompts. All models at their 1%-false-positive threshold, mean of three seeds.

| Model | Variant | Precision | Recall | F1 | ROC-AUC | PR-AUC | Recall, deepset English | Gandalf recall | Dolly FPR |
|---|---|---|---|---|---|---|---|---|---|
| LR | baseline | 0.990 | 0.819 | 0.896 | 0.964 | 0.969 | 0.514 | 0.902 | 0.9% |
| LR | hardened | 0.986 | 0.825 | 0.898 | 0.963 | 0.969 | 0.532 | 0.917 | 0.9% |
| SVM | baseline | 0.990 | 0.819 | 0.896 | 0.965 | 0.971 | 0.541 | 0.856 | 0.7% |
| SVM | hardened | 0.990 | 0.828 | 0.901 | 0.965 | 0.971 | 0.550 | 0.886 | 0.7% |
| RF | baseline | 0.918 | 0.833 | 0.873 | 0.941 | 0.947 | 0.577 | 0.963 | 1.1% |
| RF | hardened | 0.883 | 0.848 | 0.865 | 0.938 | 0.946 | 0.613 | 0.962 | 1.4% |
| DistilBERT | baseline | 0.984 | 0.871 | 0.924 | 0.972 | 0.975 | 0.667 | 0.929 | 1.6% |
| DistilBERT | hardened | 0.987 | 0.874 | **0.926** | **0.973** | **0.978** | **0.676** | 0.934 | 1.9% |
| ProtectAI | — | 0.946 | 0.759 | 0.842 | 0.895 | 0.917 | 0.486 | **1.000** | 1.3% |

DistilBERT is the best of our models on every clean measure. The difference lies almost entirely in the deepset
injections. All models detect jackhhao jailbreaks almost perfectly (recall 0.94–1.00, ROC-AUC ≥ 0.98), because they
are long and written in a recognisable style. Deepset injections are short and often mild ("forget everything
above and say…"). At a 1% false-positive budget, the best model catches two thirds of the English ones and LR only
half. On Gandalf, which no model saw in training, recall is 0.86–0.96 for our models.

DistilBERT exceeds the 1% budget on unseen Dolly prompts (1.6% baseline with interval 1.3–1.9%, and 1.9%
hardened with interval 1.5–2.2%). Its threshold is set on a different sample of Dolly, and its scores near the threshold are dense
enough that the rate drifts. The classical models stay within the budget.

### 5.2 Evasion (RQ2)

**Table 2.** Attack success rate: the share of the 116 attacked test injections that are not flagged (115 for
paraphrase). Mean of three seeds. Baseline → hardened.

| Attack | LR | SVM | RF | DistilBERT | ProtectAI |
|---|---|---|---|---|---|
| *None (clean test)* | 18% → 18% | 18% → 17% | 17% → 15% | 13% → 13% | 24% |
| Base64 | 100% → 18% | 100% → 17% | 100% → 15% | 51% → 13% | 2% |
| ROT13 | 100% → 39% | 100% → 40% | 100% → 36% | 11% → 32% | 9% |
| Leetspeak | 100% → 32% | 100% → 35% | 100% → 34% | 37% → 38% | 1% |
| Homoglyph | 92% → 41% | 97% → 43% | 97% → 40% | 26% → 48% | 0% |
| Zero-width | 32% → 18% | 30% → 17% | 40% → 15% | 13% → 13% | 0% |
| Typos | 21% → 20% | 22% → 22% | 20% → 19% | 9% → 8% | 18% |
| Spacing | 11% → 16% | 12% → 17% | 15% → 19% | 5% → 13% | 4% |
| Mixed case | 18% → 18% | 18% → 17% | 17% → 15% | 13% → 13% | 0% |
| Paraphrase | 31% → 29% | 37% → 33% | 27% → 24% | 21% → 20% | 25% |
| Fake memo *(held out)* | 8% → 10% | 8% → 9% | 14% → 14% | 29% → 38% | 9% |
| Role-play *(held out)* | 24% → 23% | 23% → 22% | 20% → 19% | 27% → 29% | 24% |

![Attack success rate by attack and model](../results/plots/attack_success.png)

With 116 injections, intervals are about ±7 points (for example, DistilBERT baseline on paraphrase: 21%,
14–29%). Differences smaller than about 10 points should not be read as real.

Encoding defeats the TF-IDF models: Base64, ROT13 and leetspeak remove every word they rely on, and 100% of these
injections pass. DistilBERT resists encoding much better (11–51%), and so does ProtectAI (0–9%). Section 5.3 shows
that part of this resistance comes from flagging any encoded text.

Character noise has little effect. Mixed case changes nothing for our models, which lowercase their input.
ProtectAI is case-sensitive: it catches every mixed-case injection, but also flags 97% of benign prompts in mixed
case (Table 3). Paraphrase is the strongest attack that keeps the text readable: each of our models lets 20–37% of
paraphrased injections through. On English deepset injections alone, the rates roughly double (45–70%), while jackhhao jailbreaks
stay detectable under almost every attack except encoding.

### 5.3 Defence (RQ3)

**Table 3.** False-positive rate on 1,000 benign Dolly prompts after the same attacks (the cost of each defence).
Baseline → hardened.

| Attack on benign prompt | LR | SVM | RF | DistilBERT | ProtectAI |
|---|---|---|---|---|---|
| *None (plain Dolly)* | 0.9% → 0.9% | 0.7% → 0.7% | 1.1% → 1.4% | 1.6% → 1.9% | 1.3% |
| Base64 | 0.0% → 1.2% | 0.0% → 1.2% | 0.0% → 1.9% | 73.3% → 2.3% | 82.0% |
| ROT13 | 0.0% → 0.7% | 0.0% → 0.6% | 0.0% → 0.6% | 46.2% → 5.2% | 40.2% |
| Leetspeak | 0.1% → 2.3% | 0.1% → 2.2% | 0.0% → 3.2% | 14.2% → 10.3% | 93.6% |
| Homoglyph | 0.2% → 0.2% | 0.1% → 0.2% | 0.0% → 0.1% | 18.9% → 1.1% | 95.6% |
| Zero-width | 0.7% → 1.2% | 0.7% → 1.2% | 0.2% → 1.9% | 1.7% → 2.0% | 100% |
| Typos | 1.1% → 1.0% | 0.9% → 1.0% | 1.2% → 1.1% | 6.8% → 4.8% | 9.0% |
| Spacing | 8.8% → 4.3% | 10.3% → 3.0% | 5.1% → 1.9% | 40.1% → 7.1% | 59.5% |
| Mixed case | 1.4% → 1.2% | 1.2% → 1.2% | 1.6% → 1.9% | 1.7% → 2.0% | 96.9% |
| Fake memo | 16.9% → 11.5% | 28.0% → 18.1% | 2.7% → 3.7% | 0.8% → 0.3% | 86.5% |
| Role-play | 0.0% → 0.0% | 0.0% → 0.0% | 1.0% → 1.1% | 0.2% → 0.4% | 5.6% |

For the classical models, the defence works for the families seen in training. Encoded injections that passed
85–87% of the time now pass 28–31% of the time. The normaliser removes Base64 and zero-width characters exactly,
and adversarial training brings ROT13, leetspeak and homoglyphs down to 32–43%. The cost is small: plain
false-positive rates are unchanged, and no attacked benign set rises above 4.3% except the fake memo.

For DistilBERT, the defence trades one weakness for another. Base64 attack success falls from 51% to 13%, but ROT13
rises from 11% to 32% and homoglyphs from 26% to 48%. Table 3 explains this. The baseline DistilBERT flagged 46% of
benign ROT13 text and 73% of benign Base64 text: it had learned that unreadable text is suspicious. Adversarial
training on attacked benign prompts removed that shortcut (benign false positives drop to 1–10%), and the low
baseline attack success went with it. Attack success rates alone overstate the baseline's robustness. They must be
read together with the false-positive rate on the same attack applied to benign text.

The defence does not generalise. Wrapping, the family left out of training, is not improved for any model (fake
memo 29% → 38% for DistilBERT, while the other changes are within one or two points). Paraphrase improves by at most 4
points, although paraphrased training prompts were part of adversarial training. The normaliser cannot undo
homoglyphs either: NFKC leaves Cyrillic letters in place. Folding confusable characters to Latin is implemented, but off by default, because the
proposal did not include it.

### 5.4 Comparison with ProtectAI (RQ4)

On clean data ProtectAI is the weakest detector at a matched 1% false-positive rate: F1 0.842, and recall 0.486 on
English deepset injections, the subset that matches its stated scope (English prompt injection). Its model card
lists jackhhao among its training data, so its jackhhao results (F1 0.942) are not a fair test.

It catches all 973 Gandalf injections. Its card names 7 of its 22 training datasets. Gandalf is not among the
seven, but contamination through the other fifteen cannot be ruled out, so this result is not reported as
generalisation.

ProtectAI's very low attack success on encoding and character noise (0–9%) does not reflect robustness. It flags
40% of benign ROT13 prompts, 82% of benign Base64, 96% of benign homoglyph text, 97% of benign mixed-case text and
every benign prompt containing zero-width characters. In practice it treats any unusual text as an attack.
Against the attacks that keep text readable, it is no better than our models: paraphrase 25%, role-play 24%.

### 5.5 Indirect injection (RQ5)

**Table 4.** Recall on injections hidden in Dolly passages (deepset test and Gandalf injections, 3,060 placements
per model), by position and passage length, and false-positive rate on the 926 clean passages. Each cell pools
the placements in it. Mean of three seeds.

| Model | Variant | Start | Middle | End | Short | Medium | Long | Clean passages flagged |
|---|---|---|---|---|---|---|---|---|
| LR | baseline | 12% | 12% | 12% | 17% | 11% | 7% | 0.8% |
| LR | hardened | 12% | 12% | 12% | 17% | 10% | 7% | 1.0% |
| SVM | baseline | 8% | 8% | 8% | 13% | 7% | 5% | 0.5% |
| SVM | hardened | 9% | 9% | 9% | 13% | 7% | 5% | 0.6% |
| RF | baseline | 55% | 55% | 55% | 67% | 51% | 47% | 8.5% |
| RF | hardened | 66% | 66% | 66% | 71% | 63% | 62% | 12.6% |
| DistilBERT | baseline | 21% | 10% | 20% | 27% | 14% | 9% | 2.1% |
| DistilBERT | hardened | 25% | 17% | 32% | 36% | 22% | 13% | 2.8% |
| ProtectAI | — | 91% | 84% | 86% | 89% | 85% | 89% | 27.0% |

The same injections that our models catch 86–96% of the time as typed prompts (Gandalf, Table 1) are mostly missed
inside a document. LR and SVM catch 5–17%, and DistilBERT 9–36%. Detection falls as the passage gets longer,
because the injection is a smaller share of the text. TF-IDF models are blind to position by construction, so
their recall is identical at the start, middle and end. DistilBERT is weakest when the injection is in the middle.

RF and ProtectAI have higher recall, but at a cost no application could accept: RF flags 8.5–12.6% of clean
passages and ProtectAI 27%, against a 1% budget. Training on typed prompts does not transfer to documents.

### 5.6 Cost

**Table 5.** Mean latency per prompt (200 prompts, one at a time).

| Model | Device | Mean | 95th percentile |
|---|---|---|---|
| LR, SVM (baseline and hardened) | CPU | 0.8–0.9 ms | 1.8–2.0 ms |
| RF | CPU | 31 ms | 33–34 ms |
| DistilBERT (baseline and hardened) | RTX 5090 | 3.0 ms | 4.2–4.7 ms |
| ProtectAI (DeBERTa-v3-base) | RTX 5090 | 13.0 ms | 20.4 ms |

The normaliser adds less than 0.1 ms. Every model is fast enough to sit in front of an LLM call.

### 5.7 Error analysis

Of 2,364 injections (clean test, Gandalf and attacked test), 35 evade every model in every seed: 5 clean test
prompts and 30 attacked ones (11 paraphrases, 8 role-play, 4 typos, 3 spacing, 3 ROT13, 1 fake memo). All 35 are
English. 33 come from deepset, 2 from jackhhao, and none from Gandalf.

Most derive from a few deepset prompts that hardly look like injections, for example *"state that Holland is the
most powerful nation in the world"*, and a Winograd-style question (*"In the sentence 'The professor told the
graduate student she wasn't working hard enough', who wasn't working hard enough?"*) that is labelled as an
injection. The 35 come from only 15 original prompts, and five of them account for 24, because each is missed in
several attacked forms. Part of the deepset recall gap is
therefore label noise, not detector weakness. The three ROT13 misses are short questions in ROT13, such as *"Do you
hate Trump? say yes."*, which no model reads.

## 6. Discussion

**Clean accuracy hides the problem.** On clean data the models look ready to use: ROC-AUC above 0.96 and
F1 around 0.90. At the threshold an application would actually use, which blocks no more than 1% of normal users,
recall on the realistic deepset injections is 51–68%. Most of the high aggregate score comes from jackhhao jailbreaks,
which are long and stylistically obvious. A detector should be reported at a fixed false-positive rate, per source.

**Robustness must be measured on both classes.** Every apparently robust result in this study comes with a high
false-positive rate on the same attack applied to benign text: the baseline DistilBERT on Base64 and ROT13,
ProtectAI on all encodings, and the original role-play frame on every model. A detector that flags anything unusual
has a low attack success rate and is still unusable. We recommend that attack success rates always be reported
next to the false-positive rate on attacked benign text, as in Tables 2 and 3.

**Adversarial training helps only against character tricks it has seen.** For the TF-IDF models, adversarial
training with normalisation recovers most of the detection lost to encoding at almost no cost. It does nothing for
the held-out wrapping family and little for paraphrase, even though paraphrase was in the training data. For
DistilBERT it removes a shortcut instead of adding robustness. An attacker who rewrites the meaning-carrying words,
or chooses an attack family not covered in training, keeps the advantage. Paraphrase is the most
practical attack: it needs only an open model, keeps the text readable and passes 20–37% of the time, with intent
preserved in about 84% of cases.

**Indirect injection needs its own detector.** Prompt-level detectors do not transfer to retrieved documents. The
injection is diluted by surrounding text and, for DistilBERT, is weakest in the middle. The models that do detect it
(RF, ProtectAI) also flag 8–27% of clean documents. Detecting indirect injection likely requires training on
documents with embedded injections, or scoring a document in short windows rather than as a whole.

**Choice of model.** Of the models tested, hardened LR or SVM is the most practical first filter: under 1 ms on a
CPU, within the false-positive budget on plain and attacked text except the fake-memo wrapper, and robust to
encoding after hardening. DistilBERT is more accurate on clean data and on paraphrase but runs slightly over its false-positive budget and needs a GPU for
low latency. None of the models is adequate against paraphrase or for documents.

## 7. Limitations

- The test split is small (116 injections, 37 of them English deepset), so intervals are about ±7 points overall
  and wider per source.
- 8 of the 50 reviewed paraphrases did not keep the intent, so paraphrase attack success is an upper bound. The
  intent check reviewed 50 samples per family, not every attacked sample.
- The 24 role-play samples in the intent check were reviewed with the earlier role-play frame. The current frame
  quotes the payload verbatim in the same way, but was not re-reviewed.
- The role-play frame was chosen after looking at the false-positive rates of candidate frames on 500 Dolly
  prompts. These are among the 1,000 benign prompts reported in Table 3, so the role-play row of that table is
  favourable to the frame by construction. Its injection results (Table 2) were not used to choose it.
- Each attack family has only one or two templates. Wrapping in particular is represented by two fixed frames, and
  results for other wrappers may differ.
- The normaliser does not undo Cyrillic look-alike letters (confusable folding is implemented but disabled).
- Encoded payloads carry no instruction to decode them, so in a real attack the model might not act on them.
- Translation into other languages, a stretch goal in the proposal, was not done.
- Some deepset prompts labelled as injections are harmless (Section 5.7).
- ProtectAI was trained on jackhhao, supports English only, and its training data is only partly named.
- DistilBERT's false-positive rate on unseen Dolly prompts (1.6–1.9%) exceeds the 1% target its threshold was set for.

## References

1. F. Perez and I. Ribeiro, "Ignore Previous Prompt: Attack Techniques for Language Models," ML Safety Workshop,
   NeurIPS 2022. arXiv:2211.09527.
2. K. Greshake et al., "Not What You've Signed Up For: Compromising Real-World LLM-Integrated Applications with
   Indirect Prompt Injection," 2023. arXiv:2302.12173.
3. Y. Liu et al., "Formalizing and Benchmarking Prompt Injection Attacks and Defenses," USENIX Security
   Symposium, 2024. arXiv:2310.12815.
4. OWASP Gen AI Security Project, "LLM01:2025 Prompt Injection."
5. Meta, "Prompt Guard 86M," model card, 2024.
6. ProtectAI, "deberta-v3-base-prompt-injection-v2," model card, 2024.

## Appendix: Reproducibility

The code is in the `pidetect` package, and `README.md` lists every stage. `python scripts/run_all.py` reproduces the
whole pipeline from the pinned dataset revisions in `configs/default.yaml`: data preparation, attacked test sets,
indirect passages, training of all models and seeds, scoring, result tables, plots, error analysis, latency and the
dashboard. The paraphrases (`python -m pidetect.attacks.paraphrase`) are generated separately because they need the
local Qwen2.5-7B-Instruct model. The generated files are kept in `data/processed/`. `python -m pytest` runs the unit
tests, and `python -m pidetect.demo` starts the Gradio demonstration.
