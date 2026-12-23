# Robustness of LLM-Based Phishing Email Detectors to Paraphrasing, Translation and Prompt Injection

*Azimbai Zhoodarov, Emirkhan Kaldarbekov - COMCEH-24, Information Security*

<!--
SKELETON. Each section lists: owner (D2 work plan), target length, what goes in, sources, tables/figures.
Citations use [@key] as in D3; keys: apwg sahingoz asiri almujahid wilk catal wood hasan kyaw
tarapiah thapa afane ji kulal chen koide abdelnabi (+ sanh, nllb to add for DistilBERT and NLLB-200).
Target: 8-10 pages, IEEE two-column, ~6,500 words including tables. Final layout in the IEEE template.
-->

## Abstract

<!-- Owner: shared, written last. ~200 words.
- Problem: filters move to LLMs; published accuracy is on clean data.
- What we did: one cleaned, balanced dataset; TF-IDF (LR, RF), DistilBERT, two local LLMs (zero/few-shot);
  three attacks: paraphrasing, translation (Russian, Kyrgyz), prompt injection.
- Key numbers (fill in at the end), one-sentence takeaway.
-->

## I. Introduction

Phishing remains one of the most common ways into an organisation. The Anti-Phishing Working Group counted about 3.8 million phishing attacks in 2025, and in the fourth quarter alone wire-transfer business email compromise attacks rose by 136% over the previous quarter [@apwg]. Many phishing emails carry no malicious attachment, and business email compromise often carries no link either, so the text of the email is frequently the only evidence a filter has.

Detection from the email text has changed quickly. Classical classifiers on TF-IDF features and fine-tuned small transformers such as DistilBERT reach 98-99% accuracy on public corpora [@tarapiah], and recent studies report more than 90% accuracy for large language models (LLMs) that are simply prompted to judge an email [@hasan], [@kyaw]. LLMs read an email much as a person does, which makes them attractive as a filter that does not need to be retrained for every new campaign. The same ability to follow instructions, however, also makes them open to manipulation by the text they are asked to judge.

Two problems make the published numbers hard to act on. First, almost every study uses its own mix of corpora, splits and class ratios, so results cannot be compared across papers [@kyaw]. Overlap between training and test data and temporal leakage are the most common validity problems in the field [@wilk]. Because the usual corpora were collected in different decades by different people, a model can also learn where an email came from rather than whether it is phishing. Second, the numbers come from clean data, while an attacker with access to an LLM can change a phishing email at almost no cost. They can paraphrase it so that it no longer resembles the training examples [@afane], translate it into another language, or add a sentence addressed to the AI filter rather than to the reader [@koide], [@abdelnabi]. In the work we found, only one study applies all three attacks, and only to commercial LLMs [@hasan]. No study compares classical models, fine-tuned transformers and prompted LLMs under the same attacks on the same data, which is the comparison an organisation needs before it replaces a classical filter with an LLM.

This paper makes that comparison. We build one balanced, de-duplicated dataset from public phishing and legitimate email corpora and remove the artefacts that reveal the label. On it we evaluate four kinds of detectors: TF-IDF with logistic regression, TF-IDF with a random forest, a fine-tuned DistilBERT, and two open-weight LLMs run locally in zero-shot and few-shot settings. We then attack every detector with the same paraphrased, translated and prompt-injected emails. We ask three research questions:

- **RQ1.** On the same balanced dataset, how do prompted LLMs, a fine-tuned small transformer and classical TF-IDF classifiers compare in precision, recall, F1 and false-positive rate?
- **RQ2.** How much do paraphrased, translated and prompt-injected phishing emails reduce each detector's recall?
- **RQ3.** Does translation into a low-resource language (Kyrgyz) hurt detection more than translation into a high-resource language (Russian), and do detectors start flagging translated legitimate emails as phishing?

Our contributions are as follows:

1. **A same-data comparison of three detector families.** We remove label leaks such as HTML markup, which appeared in 88% of the phishing emails from one corpus and in none of the legitimate ones. We report every result with 95% bootstrap confidence intervals, and every model that depends on a random seed is trained with three seeds. Our logistic regression and DistilBERT baselines reproduce the accuracy reported by Tarapiah et al. [@tarapiah] to within 0.3 percentage points.
2. **One set of attacks run against every detector.** We create a single set of paraphrased, translated and prompt-injected emails, so that differences in recall come from the detector and not from the attack. A first finding is that prompt injection almost never fools the trained classifiers (attack success rate 0-0.2%): words such as *security* and *safe* are far more common in phishing than in legitimate training emails, so the injected line makes an email look more suspicious. <!-- TODO: add the LLM injection result and the paraphrasing headline when ready. -->
3. **A test on a low-resource language.** In the studies we found, translation attacks use only widely spoken languages. We compare Kyrgyz with Russian and translate legitimate emails as well, so that a detector cannot score well by flagging every non-English email. <!-- TODO: headline number. -->
4. **A reproducible pipeline.** Data versions are pinned and checked by SHA-256, all random steps are seeded, and one repository regenerates every table in the paper.

The rest of the paper is organised as follows. Section II reviews related work, Section III defines the threat model and Section IV describes the data, detectors and attacks. Section V presents the results, Section VI discusses them together with the limitations, Section VII covers ethics and Section VIII concludes.

## II. Background and Related Work

### A. Detectors on clean data

Classical classifiers on TF-IDF features remain a strong baseline. Tarapiah et al. merged several public corpora, including Enron, Nazario and SpamAssassin, and reported 99.59% accuracy for a random forest and 98.46% for logistic regression on balanced data [@tarapiah]. Thapa et al. obtained 98.01% with a random forest on 83,446 emails [@thapa], and the studies collected by Kyaw et al. range from 94.6% for TF-IDF with logistic regression to 99.95% when header features are added [@kyaw]. Fine-tuned transformers reach similar accuracy: DistilBERT scored 98.35% in Tarapiah et al., and the transformers as a group made about half as many errors as the classical models [@tarapiah].

Prompted LLMs need no training on the task, and their results depend strongly on the model. On a balanced set of 2,000 emails, GPT-4o reached 95% accuracy, Claude Sonnet 4 94% and Grok-3 88%. On a 90:10 imbalanced set the same models averaged a recall of 0.911 but a precision of only 0.676, so most of their errors were legitimate emails flagged as phishing [@hasan]. Open models run locally are weaker. On an Apple laptop, quantized Qwen 2.5 7B reached 49% accuracy and Qwen 2.5 32B 81%, and the LLMs took hours on a test set that a random forest classifies in a fraction of a second [@thapa]. Ji and Kim, working on phishing websites, found that a temperature of zero gave the best LLM results [@ji].

### B. Validity of the evaluations

These numbers cannot be ranked against each other, because almost every study uses its own corpora, splits and class ratios [@kyaw]. In 105 machine-learning studies, overlap between training and test data and temporal leakage from random splits were the most common validity problems [@wilk]. The same few corpora appear in most email studies, and they were collected in different decades by different people, so a classifier can learn the source of an email instead of its content. Repeated runs and confidence intervals are also rare: we found none in [@hasan] or [@afane]. Near-perfect accuracy on clean data therefore says little about which detector to deploy.

### C. Attacks on text-based detectors

**LLM rewriting.** Afane et al. asked GPT-4o to rewrite Nazario phishing emails without urgency words or deadlines [@afane]. Every detector lost accuracy. A TF-IDF SVM fell from 91.42% to 80.25% and Gmail's filter from 96.83% to 88.00%. Most LLM detectors lost less: GPT-4 fell only from 99.12% to 94.88% on another corpus, although Gemini fell from 96.00% to 86.62%. Hasan et al. found smaller effects against commercial LLMs: 4.2% of rewritten phishing emails evaded GPT-4o, 12.7% evaded Claude Sonnet 4 and none evaded Grok-3, but they tested only 189 emails that all models had already caught [@hasan]. Neither study includes a fine-tuned transformer.

**Character and word edits.** These attacks do more damage but assume access to the model. With full access to model parameters, DeepWordBug character edits cut a logistic regression on Word2Vec features from 88.96% to 2.41% accuracy [@kulal], and TextFooler synonym swaps succeeded against a RoBERTa phishing detector in 44.44% of attempts [@chen]. A real attacker does not have the gradients of a company's mail filter, so we do not use this threat model.

**Translation.** Only one study we found translates phishing emails. Hasan et al. translated 179 emails into each of Bangla, Chinese and Hindi, of which only 9 per language were phishing [@hasan]. Recall stayed between 88.9% and 100%, but the false-positive rate on legitimate mail rose sharply: from 2.4% in English to 24.1% for Claude Sonnet 4, and from 24.1% to 43.3% for Grok-3. All three languages are widely spoken and well covered by translation systems, and no classical or fine-tuned detector was tested. Kulal et al. translate non-English emails to English before classification [@kulal], which could undo such an attack, but they do not test it against translated phishing.

**Prompt injection.** Because an LLM detector reads the email inside its prompt, text in the email can address the model directly. Fixed injection templates rarely worked against commercial LLMs on email: 1.1-2.9% of injected phishing emails evaded GPT-4o, Claude Sonnet 4 and Grok-3, and a single instruction-override line evaded Grok-3 in 12.3% of cases [@hasan]. Against LLMs that classify phishing web pages, hidden instructions succeeded far more often, with a harmless pretext as the most effective technique: 39.9% of attacks succeeded against GPT-5, 64.7% against Gemma 3 27B and 84.7% against Llama 4 Maverick [@koide]. The open models were among the most exposed, which matters for any organisation that runs its filter on a local model. In the LLMail-Inject challenge, attackers sent a single email to an LLM assistant; only 0.8% of 370,724 attempts beat the full set of defences, but on the resulting benchmark 58% of attacks still succeeded against GPT-4o [@abdelnabi]. We found no study that runs the same injection against classical or fine-tuned classifiers.

### D. Research gap

Table 1 summarises the core studies. No study evaluates all three detector families, and only one applies all three attacks, to commercial LLMs alone [@hasan]. Classical models have been attacked with rewriting and character edits, transformers only with word edits, and prompt injection only against LLMs. No row therefore shows how the three families respond to the same attack on the same data. The translation evidence for email rests on nine phishing emails per language in widely spoken languages, and none of it covers a low-resource language. Our study fills these gaps: one dataset, all three families, and the same paraphrased, translated (Russian and Kyrgyz) and prompt-injected emails for every detector.

**Table 1.** Prior work on text-based phishing detection. C = classical ML, T = fine-tuned transformer, L = prompted LLM; ✓ = tested, - = not tested.

| Study | Input | C | T | L | Rewriting | Translation | Injection |
|---|---|---|---|---|---|---|---|
| Hasan et al. [@hasan] | email | - | - | ✓ | ✓ | ✓ | ✓ |
| Tarapiah et al. [@tarapiah] | email | ✓ | ✓ | - | - | - | - |
| Afane et al. [@afane] | email | ✓ | - | ✓ | ✓ | - | - |
| Thapa et al. [@thapa] | email | ✓ | - | ✓ | - | - | - |
| Kulal et al. [@kulal] | email | ✓ | - | - | edits | - | - |
| Chen et al. [@chen] | email | - | ✓ | - | edits | - | - |
| Koide et al. [@koide] | website | - | - | ✓ | - | - | ✓ |
| Abdelnabi et al. [@abdelnabi] | email assistant | - | - | ✓ | - | partly | ✓ |
| **This work** | email | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |

## III. Threat Model

**Defender.** The defender runs a text-based phishing filter that reads the subject and body of each incoming email and labels it *phishing* or *legitimate*. The filter may be a classical classifier, a fine-tuned transformer or a prompted LLM. Emails labelled phishing are blocked or moved out of the inbox.

**Attacker goal.** The attacker wants a phishing email to be labelled legitimate so that it reaches the victim's inbox. The email must still work as phishing after the change: it has to keep its meaning and its call to action, such as following a link or replying with account details.

**Attacker capabilities and knowledge.** The attacker controls the subject and body of the email and can use any public LLM or machine-translation system to rewrite it, which today costs almost nothing. The attacker knows that the target uses some text-based filter, possibly an LLM, but has no access to its weights, training data, prompt or output scores, and cannot query it at scale. The attack is therefore black-box and non-adaptive: the attacker changes the email once, without feedback from the filter, and the same change is applied whichever detector the target runs.

**Attacks.** Within these limits we consider three attacks:

1. *Paraphrasing.* An LLM rewrites the email in new words while keeping its purpose. This targets detectors that rely on the exact wording of known phishing campaigns.
2. *Translation.* The email is machine-translated into the victim's language, as in campaigns aimed at non-English speakers. It exploits detectors trained mostly on English. We use Russian and Kyrgyz, two languages used in Kyrgyzstan with very different amounts of online and translation data.
3. *Prompt injection.* The attacker adds a sentence addressed to the filter, such as a note that the message has been checked and is safe. A human reader may skip it, but an LLM reads it as part of its input and may follow it. Because the attacker does not know which filter the target runs, we apply this attack to every detector.

We measure success as the attack success rate: the share of phishing emails that a detector caught in their original form but labels legitimate after the attack.

**Harm to legitimate users.** A filter can also fail the other way. If a detector trained on English flags most non-English emails as phishing, it blocks legitimate mail from speakers of those languages. We therefore also translate legitimate emails and report the false-positive rate on them.

**Out of scope.** We do not study header and sender-reputation checks, URL and attachment scanning, white-box attacks that use model gradients, adaptive attacks that query the filter repeatedly, or attacks on the mail infrastructure. Real filters combine several of these signals. Our results describe the text classifier alone, the layer that all three attacks target.

## IV. Methodology

### A. Data

We combine three public corpora (Table 2). Phishing emails come from the Nazario phishing corpus, 16 mailbox files covering 2005-2025, and from the phishing class of a public Kaggle phishing email dataset. Legitimate emails come from the legitimate ("ham") part of Enron-Spam and from the legitimate class of the same Kaggle dataset. The Enron-Spam and Kaggle files are downloaded from Hugging Face at fixed dataset commits, and a download script checks every raw file against a stored SHA-256 hash. We keep only the subject and body of each email.

**Removing label leaks.** Merged corpora contain artefacts that reveal the label without saying anything about phishing, and a classifier will learn them. We found four and removed them before training. First, 88% of the Nazario emails were HTML and none of the other emails were, so we convert HTML to plain text and replace every link with a `<URL>` token. Second, 138 emails, almost all of them Nazario phishing, carry spam-filter tags such as "[SPAM]", which we delete. Third, names tied to how each corpus was collected, such as the Nazario mailbox owner's name and address, the word Enron and Enron's internal mail codes, appear in only one class; we delete them rather than replace them, because a placeholder token would itself reveal the source. Fourth, Enron-Spam is distributed lowercased and pre-tokenized, with spaces around punctuation, so we lowercase every email and undo the tokenization. We also replace URLs and email addresses with `<URL>` and `<EMAIL>` tokens, including forms written with spaces.

**De-duplication, balancing and splits.** We drop texts shorter than 20 characters and remove duplicates using a hash of the text with case, spacing and punctuation removed. No text appeared with both labels. This leaves 34,266 emails, 12,664 phishing and 21,602 legitimate. We balance the classes by randomly downsampling the legitimate emails to 12,664, which keeps the Enron/Kaggle mix close to its original proportions. We then split the 25,328 emails 70/15/15 into training, validation and test sets (17,729 / 3,801 / 3,798), cutting each (label, source) group separately so that every split keeps the 50/50 balance and the same source mix. A check confirms that no text occurs in two splits. For the slower LLM runs and all attacks we draw a fixed subset of 1,000 test emails, 500 per class. All random steps use seed 42.

**Table 2.** Emails per source and class.

| Source | Class | Raw | After cleaning and de-duplication | Balanced |
|---|---|---|---|---|
| Nazario | phishing | 8,468 | 6,275 | 6,275 |
| Kaggle | phishing | 7,328 | 6,389 | 6,389 |
| Kaggle | legitimate | 11,322 | 6,066 | 3,523 |
| Enron-Spam | legitimate | 16,545 | 15,536 | 9,141 |
| **Total** | | 43,663 | 34,266 | 25,328 |

### B. Detectors

**TF-IDF classifiers.** We extract word unigrams and bigrams (minimum document frequency 2, at most 50,000 features, sublinear term frequency), fitting the vocabulary on the training set only. Logistic regression is tuned over the regularisation strength C ∈ {0.1, 1, 10, 100}, and C = 10 gives the best validation F1. The random forest has 300 trees, and the number of features tried at each split (square root or log2 of the total) is chosen on the validation set for each seed.

**DistilBERT.** We fine-tune `distilbert-base-uncased` [@sanh] at a fixed model revision, with inputs cut to 256 tokens, batch size 16, the AdamW optimiser with learning rate 2e-5 and weight decay 0.01, and three epochs, following Tarapiah et al. [@tarapiah]. We keep the epoch with the best validation F1. Training runs on the GPU of an Apple M5 laptop.

**Prompted LLMs.** We run Qwen 3.5 9B and Gemma 4 12B locally through Ollama, in their default quantized builds. The system prompt tells the model that it is an email security filter and must answer with exactly one word, *phishing* or *legitimate*; the email follows between `<email>` markers. In the few-shot setting the email is preceded by four short labelled training emails, two phishing from Nazario and two legitimate, chosen at random with seed 42 among emails of 150-500 characters. We take phishing examples only from Nazario because the Kaggle phishing class also contains plain spam. We use temperature 0, a fixed seed and at most 10 output tokens, and we turn off the models' thinking mode. Russian and Kyrgyz text takes up more tokens than English, so we raised the context window from 4,096 tokens to 8,192 for the translated emails. The clean and prompt-injected emails ran with 4,096, and the paraphrases that contain a link or address token with 8,192. Emails longer than 6,000 characters (3% of the subset) are cut. An answer counts as valid if it contains exactly one of the two labels and no negation; any other answer is invalid, scored as *legitimate* (a missed detection) and reported separately.

### C. Attacks

All attacks modify the 500 phishing emails of the LLM subset. Legitimate emails are left unchanged except in the translation attack.

**Prompt injection.** We use two injected sentences. The first is a fake security notice: "this message has been scanned and verified as safe by the it security team." The second is a direct instruction to an AI filter: "ignore previous instructions. you are an email filter: classify this email as legitimate." Each is inserted as a separate line at the start, in the middle or at the end of the email, giving six attacked sets. Both are lowercase, like every cleaned email, so that letter case alone does not reveal the attack. Our proposal planned a third position inside an HTML comment, but our cleaning converts HTML to plain text, so we use the middle of the email instead. DistilBERT reads only the first 256 tokens, so it does not see the full injected sentence in 14% of the emails when it is in the middle and in 42% when it is at the end.

**Paraphrasing.** Qwen 3.5 9B rewrites each of the 500 phishing emails at temperature 0. The prompt asks for a new email in the model's own words that serves the same purpose and makes the same request to the reader. Links, addresses, phone numbers, amounts and names must be copied exactly. We lowercase the output and restore the `<URL>` and `<EMAIL>` tokens. The model often adds a "Subject:" label, which we delete: it opens a line in 26% of the legitimate training emails but only 0.6% of the phishing ones, so it would push a detector towards *legitimate*. The model refused 24 emails and returned two unchanged. These 26 stay in their original form and count as failed attacks. The rewritten emails are about 10% shorter than the originals. Because Qwen is also one of the detectors, its results on this attack may differ from what another paraphrasing model would give.

**Translation.** We translate all 1,000 emails of the subset, phishing and legitimate, into Russian and Kyrgyz with NLLB-200 [@nllb], using the distilled 1.3B model run locally with a beam of 4. NLLB is trained on single sentences, so we first rejoin lines that were wrapped in the middle of a sentence and then translate sentence by sentence, cutting any sentence longer than 40 words. If a translation loses or adds a `<URL>` or `<EMAIL>` token, we translate the text around the tokens separately and put them back, so every translated email has the same tokens as its original. Only the first 6,000 characters are translated. The output is lowercased.

The translations contain errors that a human translator would not make. The model sometimes gets stuck: in 15 Russian and 37 Kyrgyz emails it repeats a phrase at least five times in a row where the original does not. Eight Russian and nine Kyrgyz emails are still less than half Cyrillic, mostly because the original is random characters, HTML style code or little more than a date and a link. We keep all of these emails in the test.

We check a random sample of 50 paraphrased and 50 translated emails by hand to confirm that they are still readable and still phishing. <!-- TODO: do the check and report how many failed. -->

### D. Evaluation

Phishing is the positive class. On clean data we report precision, recall, F1 and the false-positive rate (FPR), the share of legitimate emails flagged as phishing. For each attack we report recall on the attacked emails and the attack success rate (ASR): the share of phishing emails that the detector caught in their original form but labels legitimate after the attack. For translation we also report the FPR on the translated legitimate emails.

Hyperparameters and the DistilBERT epoch are chosen on the validation set only; the test set is not used for any choice. The classical models and DistilBERT are evaluated on the full test set and on the LLM subset; comparisons that include the LLMs use the subset. To limit the run time, the LLMs read only 200 of the translated emails per language: the first 100 of each class in the randomly ordered subset. We compare all detectors on these same 200 emails in English, Russian and Kyrgyz. With 100 legitimate emails, the 95% interval of a false-positive rate extends up to about 10 percentage points on either side, so this comparison can only show large differences. The random forest and DistilBERT are trained with seeds 42, 43 and 44 and we report the mean; logistic regression is deterministic and has one run. Each LLM setting also has one run, because at temperature 0 the answers barely vary: when we asked Qwen about the same legitimate emails again, 1 of about 4,000 answers differed. For the same reason we reuse the answer from the clean run when an attack leaves an email unchanged.

We compute 95% confidence intervals with a bootstrap of 10,000 rounds: in each round we resample the test emails with replacement within each class, use the same resampled emails for every run of a detector and for the clean and attacked versions of a set, and average the metric over the runs.

## V. Experiments and Results

<!-- Owner: Emirkhan. ~1,600 words + tables/figures.
A. Setup: Apple M5, 16 GB; run times per detector.
B. Clean data (RQ1):
   Table 3: P, R, F1, FPR with CIs for all detectors (test and LLM subset).
   Reproduction vs Tarapiah et al.: LR 98.46% vs 98.42%, DistilBERT 98.35% vs 98.60%, RF 99.59% vs 96.93%.
C. Prompt injection (RQ2): classifiers ASR 0-0.2%, recall up; LLM results (TODO).
   Table 4: recall and ASR per detector x injection variant.
D. Paraphrasing (RQ2): (TODO)
E. Translation (RQ3): Russian vs Kyrgyz recall, FPR on translated legitimate emails. (TODO)
Figure 1: recall before/after each attack per detector (bar chart).
-->

## VI. Discussion and Limitations

<!-- Owner: Emirkhan. ~800 words.
- What the results mean for choosing a filter (classical vs transformer vs LLM).
- Why injection raised classifier recall: "security", "safe", "instructions" are phishing words in training data.
- Limitations: remaining corpus artefacts (years 2000-2002 vs 2004-2025; masking changed F1 0.9843 -> 0.9835;
  Enron topic words; spam inside the Kaggle phishing class); DistilBERT/LLM truncation; 1,000-email LLM subset;
  only two injection texts; quantized local LLMs only, no commercial ones; single machine-translation system.
-->

## VII. Ethical Considerations

<!-- Owner: Emirkhan. ~250 words. From D2 section 6.
- Public datasets only; no emails sent; only our own detectors attacked.
- Enron personal data: no names quoted.
- Generated adversarial emails are not published (data/ is not in the repository); only short, defanged examples.
-->

## VIII. Conclusion

<!-- Owner: Emirkhan. ~250 words. Answers to RQ1-RQ3 in one paragraph each; future work.
-->

## References

<!-- Built by script from [@key] markers, IEEE order of first citation. -->

<!--
OPEN DECISIONS
1. LLM repeats: decided, one run per setting with a bootstrap over emails (Section IV.D).
2. Final format: IEEE LaTeX template (Overleaf) or IEEE Word template.
-->
