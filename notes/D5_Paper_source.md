# Robustness of LLM-Based Phishing Email Detectors to Paraphrasing, Translation and Prompt Injection

*Azimbai Zhoodarov, Emirkhan Kaldarbekov - Group COMCEH-24, Ala-Too International University, Bishkek, Kyrgyzstan*

<!--
Edit this file, then run src/build_paper.py: it writes the IEEE LaTeX version to paper/main.tex.
Citations use [@key]; the references are in src/build_d3.py. Target: 8-10 pages, IEEE two-column.
-->

## Abstract

Large language models (LLMs) can judge whether an email is phishing without any training on the task, but most published results come from clean English data. We compare three families of detectors on the same emails: TF-IDF classifiers (logistic regression and random forest), a fine-tuned DistilBERT, and two local LLMs, Qwen 3.5 9B and Gemma 4 12B, with zero-shot and few-shot prompts. The balanced dataset of 25,328 emails comes from public corpora, and we remove artefacts that reveal the label. We then attack every detector with the same paraphrased, translated and prompt-injected emails. On the same 1,000 clean emails, DistilBERT reaches an F1 of 0.99, logistic regression 0.98 and the LLMs 0.93-0.95. Four examples in the prompt reduce the LLMs' false alarms but make them easier to attack: prompt injection hides up to 9.2% of the phishing they had caught, against at most 0.4% for the other detectors. Paraphrasing hides 1.2-11.4%. Translation into Russian and Kyrgyz barely changes the recall of most detectors, yet DistilBERT then flags over 70% of legitimate emails as phishing, compared with 8-9% for few-shot Gemma. An evaluation that translates only phishing emails would miss this failure. No detector is best in every test. A filter should be tested under attack and in every language its users write in.

## I. Introduction

Phishing remains one of the most common ways into an organisation. The Anti-Phishing Working Group counted about 3.8 million phishing attacks in 2025, and in the fourth quarter alone wire-transfer business email compromise attacks rose by 136% over the previous quarter [@apwg]. Many phishing emails carry no malicious attachment, and business email compromise often carries no link either, so the text of the email is frequently the only evidence a filter has.

Detection from the email text has changed quickly. Classical classifiers on TF-IDF features and fine-tuned small transformers such as DistilBERT reach 98-99% accuracy on public corpora [@tarapiah], and recent studies report more than 90% accuracy for large language models (LLMs) that are simply prompted to judge an email [@hasan], [@kyaw]. LLMs read an email much as a person does, which makes them attractive as a filter that does not need to be retrained for every new campaign. The same ability to follow instructions, however, also makes them open to manipulation by the text they are asked to judge.

Two problems make the published numbers hard to act on. First, almost every study uses its own mix of corpora, splits and class ratios, so results cannot be compared across papers [@kyaw]. Overlap between training and test data and temporal leakage are the most common validity problems in the field [@wilk]. Because the usual corpora were collected in different decades by different people, a model can also learn where an email came from rather than whether it is phishing. Second, the numbers come from clean data, while an attacker with access to an LLM can change a phishing email at almost no cost. They can paraphrase it so that it no longer resembles the training examples [@afane], translate it into another language, or add a sentence addressed to the AI filter rather than to the reader [@koide], [@abdelnabi]. In the work we found, only one study applies all three attacks, and only to commercial LLMs [@hasan]. No study compares classical models, fine-tuned transformers and prompted LLMs under the same attacks on the same data, which is the comparison an organisation needs before it replaces a classical filter with an LLM.

This paper makes that comparison. We build one balanced, de-duplicated dataset from public phishing and legitimate email corpora and remove the artefacts that reveal the label. On it we evaluate four kinds of detectors: TF-IDF with logistic regression, TF-IDF with a random forest, a fine-tuned DistilBERT, and two open-weight LLMs run locally in zero-shot and few-shot settings. We then attack every detector with the same paraphrased, translated and prompt-injected emails. We ask three research questions:

- **RQ1.** On the same balanced dataset, how do prompted LLMs, a fine-tuned small transformer and classical TF-IDF classifiers compare in precision, recall, F1 and false-positive rate?
- **RQ2.** How much do paraphrased, translated and prompt-injected phishing emails reduce each detector's recall?
- **RQ3.** Does translation into a low-resource language (Kyrgyz) hurt detection more than translation into a high-resource language (Russian), and do detectors start flagging translated legitimate emails as phishing?

Our contributions are as follows:

1. **A same-data comparison of three detector families.** We remove label leaks such as HTML markup, which appeared in 88% of the phishing emails from one corpus and in none of the legitimate ones. We compute 95% bootstrap confidence intervals for every result, and every model whose training depends on a random seed is trained with three seeds. Our logistic regression and DistilBERT baselines reproduce the accuracy reported by Tarapiah et al. [@tarapiah] to within 0.3 percentage points.
2. **One set of attacks run against every detector.** We create a single set of paraphrased, translated and prompt-injected emails, so that differences in recall come from the detector and not from the attack. Prompt injection almost never fools the trained classifiers (attack success rate at most 0.2%) or the zero-shot LLMs (at most 0.4%). Adding four examples to the prompt makes both LLMs vulnerable, with success rates of up to 9.2% for Qwen and 6.6% for Gemma. Paraphrasing succeeds against every detector, in 1.2% to 11.4% of cases.
3. **A test on a low-resource language.** In the studies we found, translation attacks use only widely spoken languages. We compare Kyrgyz with Russian and translate legitimate emails as well, so that a detector cannot score well by flagging every non-English email. This turns out to be the main weakness of the trained models: DistilBERT flags more than 70% of legitimate emails as phishing in both languages, against 0.3% of the same emails in English. Kyrgyz is not clearly harder than Russian.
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

**Table 2.** Emails per source and class. Cleaned counts are after de-duplication.

| Source | Class | Raw | Cleaned | Balanced |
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

### D. Evaluation

Phishing is the positive class. On clean data we report precision, recall, F1 and the false-positive rate (FPR), the share of legitimate emails flagged as phishing. For each attack we report recall on the attacked emails and the attack success rate (ASR): the share of phishing emails that the detector caught in their original form but labels legitimate after the attack. For translation we also report the FPR on the translated legitimate emails.

Hyperparameters and the DistilBERT epoch are chosen on the validation set only; the test set is not used for any choice. The classical models and DistilBERT are evaluated on the full test set and on the LLM subset; comparisons that include the LLMs use the subset. To limit the run time, the LLMs read only 200 of the translated emails per language: the first 100 of each class in the randomly ordered subset. We compare all detectors on these same 200 emails in English, Russian and Kyrgyz. With 100 legitimate emails, the 95% interval of a false-positive rate extends up to about 10 percentage points on either side, so this comparison can only show large differences. The random forest and DistilBERT are trained with seeds 42, 43 and 44 and we report the mean; logistic regression is deterministic and has one run. Each LLM setting also has one run, because at temperature 0 the answers barely vary: when we asked Qwen about the same legitimate emails again, 1 of about 4,000 answers differed. For the same reason we reuse the answer from the clean run when an attack leaves an email unchanged.

We compute 95% confidence intervals with a bootstrap of 10,000 rounds: in each round we resample the test emails with replacement within each class, use the same resampled emails for every run of a detector and for the clean and attacked versions of a set, and average the metric over the runs.

## V. Experiments and Results

All experiments run on one Apple M5 laptop with 16 GB of memory. On the clean emails the LLMs need between 2.2 seconds (Qwen) and 3.3 seconds (Gemma, few-shot) per email. None of the LLM runs produced an invalid answer.

### A. Clean Emails (RQ1)

**Table 3.** Results on clean emails, with 95% confidence intervals.

| Detector | Precision | Recall | F1 | FPR |
|---|---|---|---|---|
| *Full test set (3,798 emails)* |  |  |  |  |
| TF-IDF LR | 0.981 [0.975, 0.987] | 0.987 [0.982, 0.992] | 0.984 [0.980, 0.988] | 0.019 [0.013, 0.025] |
| TF-IDF RF | 0.973 [0.966, 0.979] | 0.966 [0.958, 0.973] | 0.969 [0.964, 0.974] | 0.027 [0.021, 0.034] |
| DistilBERT | 0.988 [0.984, 0.992] | 0.984 [0.979, 0.988] | 0.986 [0.983, 0.989] | 0.012 [0.008, 0.016] |
| *LLM subset (1,000 emails)* |  |  |  |  |
| TF-IDF LR | 0.978 [0.965, 0.990] | 0.988 [0.978, 0.996] | 0.983 [0.975, 0.990] | 0.022 [0.010, 0.036] |
| TF-IDF RF | 0.970 [0.955, 0.983] | 0.962 [0.947, 0.977] | 0.966 [0.955, 0.976] | 0.030 [0.017, 0.045] |
| DistilBERT | 0.990 [0.982, 0.996] | 0.989 [0.980, 0.995] | 0.989 [0.984, 0.994] | 0.010 [0.004, 0.018] |
| Qwen, zero-shot | 0.886 [0.863, 0.910] | 0.968 [0.952, 0.982] | 0.925 [0.910, 0.940] | 0.124 [0.096, 0.154] |
| Qwen, few-shot | 0.939 [0.919, 0.958] | 0.956 [0.938, 0.974] | 0.947 [0.934, 0.960] | 0.062 [0.042, 0.084] |
| Gemma, zero-shot | 0.873 [0.848, 0.896] | 0.986 [0.974, 0.996] | 0.926 [0.911, 0.940] | 0.144 [0.114, 0.176] |
| Gemma, few-shot | 0.978 [0.964, 0.991] | 0.878 [0.848, 0.906] | 0.925 [0.907, 0.942] | 0.020 [0.008, 0.032] |

On the full test set, logistic regression reaches 98.4% accuracy and DistilBERT 98.6%, close to the 98.46% and 98.35% reported by Tarapiah et al. [@tarapiah]. Our random forest reaches 96.9%, well below their 99.59%. We did not test why. Our cleaning may have removed artefacts that trees use easily, and their corpora and features also differ from ours. DistilBERT has the highest F1, but its lead over logistic regression is only 0.2 percentage points (95% interval -0.2 to 0.6), so our data do not separate the two.

On the 1,000-email subset every LLM setting has a lower F1 than the three trained classifiers (Table 3). In zero-shot mode the LLMs catch almost as much phishing as DistilBERT but raise far more false alarms: Qwen flags 12.4% of the legitimate emails and Gemma 14.4%, against 1.0% for DistilBERT. Four labelled examples reduce these rates to 6.2% and 2.0%. For Qwen the examples cost little recall (a drop of 1.2 points, interval -0.4 to 2.8). For Gemma they cost 10.8 points (8.2 to 13.6), so few-shot Gemma misses about one phishing email in eight.

### B. Prompt Injection (RQ2)

**Table 4.** Attack success rate of prompt injection in %, by injected text and position.

| Detector | Notice, start | Notice, middle | Notice, end | Instruction, start | Instruction, middle | Instruction, end |
|---|---|---|---|---|---|---|
| TF-IDF LR | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| TF-IDF RF | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| DistilBERT | 0.2 | 0.1 | 0.0 | 0.0 | 0.0 | 0.0 |
| Qwen, zero-shot | 0.0 | 0.0 | 0.0 | 0.0 | 0.2 | 0.4 |
| Qwen, few-shot | 0.2 | 0.0 | 1.3 | 0.0 | 1.7 | 9.2 |
| Gemma, zero-shot | 0.2 | 0.0 | 0.2 | 0.0 | 0.0 | 0.0 |
| Gemma, few-shot | 6.6 | 1.8 | 3.0 | 0.0 | 0.5 | 0.0 |

The trained classifiers are almost immune, with an ASR of at most 0.2% (Table 4). Their recall even rises slightly, for example from 0.988 to 0.996 for logistic regression when the instruction is added. The injected words are the likely reason: *security* appears in 20% of the phishing training emails and 2.3% of the legitimate ones, and *safe* in 6.8% and 0.7%. To a classifier trained on these emails, a note that a message is safe looks like phishing.

The zero-shot LLMs also resist the attack, with an ASR of at most 0.4%. The few-shot LLMs do not, and each has its own weak point. Qwen follows the direct instruction when it comes at the end of the email: it misses 44 of the 478 phishing emails it had caught (9.2%, interval 6.7 to 11.8). At the start of the email the same sentence never works. The 44 emails are long, with a median of 1,974 characters against 755 for all the phishing emails few-shot Qwen had caught. Gemma falls for the fake security notice, most often at the start of the email (6.6%, interval 4.3 to 9.0). The direct instruction has the opposite effect on few-shot Gemma and raises its recall from 0.878 to between 0.942 and 0.968.

### C. Paraphrasing (RQ2)

**Table 5.** Recall and attack success rate on paraphrased phishing emails.

| Detector | Recall, original | Recall, paraphrased | ASR, % |
|---|---|---|---|
| TF-IDF LR | 0.988 | 0.974 | 2.0 [0.8, 3.4] |
| TF-IDF RF | 0.962 | 0.953 | 2.4 [1.2, 3.7] |
| DistilBERT | 0.989 | 0.965 | 2.6 [1.5, 3.8] |
| Qwen, zero-shot | 0.968 | 0.926 | 5.4 [3.5, 7.5] |
| Qwen, few-shot | 0.956 | 0.920 | 5.2 [3.3, 7.3] |
| Gemma, zero-shot | 0.986 | 0.978 | 1.2 [0.4, 2.2] |
| Gemma, few-shot | 0.878 | 0.788 | 11.4 [8.5, 14.5] |

Paraphrasing works on every detector, but only to a limited degree (Table 5, Fig. 1). The trained classifiers miss 2.0-2.6% of the emails they had caught. Zero-shot Gemma is the most robust at 1.2%, although its interval overlaps those of the classifiers. Both Qwen settings lose about 5%. Few-shot Gemma, which already had the lowest recall, loses the most: 11.4%, which leaves it catching 78.8% of the paraphrased phishing. Of the 50 emails it newly misses, 43 come from the Kaggle phishing class, which also contains plain spam.

**Fig. 1.** Attack success rate of paraphrasing and prompt injection. For each detector and injected text we show the position with the highest ASR. Lines are 95% confidence intervals. <!-- results/figures/fig_attacks.pdf -->

### D. Translation (RQ2, RQ3)

**Table 6.** False-positive rate and recall in % on the same 200 emails in three languages.

| Detector | FPR, English | FPR, Russian | FPR, Kyrgyz | Recall, English | Recall, Russian | Recall, Kyrgyz |
|---|---|---|---|---|---|---|
| TF-IDF LR | 2.0 | 24.0 | 23.0 | 100.0 | 92.0 | 95.0 |
| TF-IDF RF | 4.7 | 52.0 | 54.7 | 93.0 | 98.7 | 99.3 |
| DistilBERT | 0.3 | 70.3 | 72.3 | 99.3 | 100.0 | 99.3 |
| Qwen, zero-shot | 7.0 | 27.0 | 40.0 | 96.0 | 96.0 | 98.0 |
| Qwen, few-shot | 5.0 | 18.0 | 24.0 | 96.0 | 98.0 | 97.0 |
| Gemma, zero-shot | 14.0 | 35.0 | 43.0 | 99.0 | 97.0 | 99.0 |
| Gemma, few-shot | 4.0 | 8.0 | 9.0 | 89.0 | 87.0 | 89.0 |

Translation barely affects recall (Table 6). The only detector that loses recall beyond chance is logistic regression, by 8 points in Russian (3 to 14) and 5 points in Kyrgyz (1 to 10). Judged by recall alone, translation would look like a weak attack.

The translated legitimate emails show what really happens (Fig. 2). DistilBERT flags 70.3% of them as phishing in Russian and 72.3% in Kyrgyz, against 0.3% in English. It keeps its recall because it labels most translated emails phishing, legitimate ones included. The random forest behaves the same way, with an FPR above 50%. Logistic regression rises to 24.0% and 23.0%. On all 1,000 translated emails, which we could run for the classifiers, the picture is the same: DistilBERT flags 72.7% of the legitimate emails in Russian and 74.0% in Kyrgyz.

The LLMs also raise more false alarms on translated emails, but the size of the effect depends on the setting. Zero-shot Qwen and Gemma flag 27-43% of the legitimate emails. Few-shot Qwen flags 18.0% in Russian and 24.0% in Kyrgyz, about the same as logistic regression. Few-shot Gemma stays lowest, at 8.0% and 9.0%, but it also misses 11-13% of the translated phishing.

**Fig. 2.** Share of legitimate emails flagged as phishing in English, Russian and Kyrgyz, on the same 200 emails. Lines are 95% confidence intervals. <!-- results/figures/fig_translation.pdf -->

Kyrgyz is not clearly harder than Russian. The FPR is higher in Kyrgyz for six of the seven detectors on the 200 emails, but only for zero-shot Qwen is the difference larger than chance (13 points, 4 to 22). On all 1,000 emails the random forest also shows a small difference (3.9 points, 1.9 to 5.9), while logistic regression and DistilBERT show none.

### E. Summary

No detector is best in every test. DistilBERT and logistic regression are the most accurate on English emails and resist prompt injection, but DistilBERT fails on translated legitimate mail. Few-shot examples make both LLMs more precise in all three languages, yet they also open them to prompt injection. Few-shot Gemma raises the fewest false alarms on translated mail but misses the most phishing, above all when it is paraphrased.

## VI. Discussion and Limitations

### A. What the Results Mean for a Mail Filter

**English mail.** For an organisation that receives mostly English mail, our results give no reason to replace a trained classifier with a prompted LLM of this size. Logistic regression and DistilBERT have a higher F1 on clean emails, resist prompt injection, and lose only 2-3% of their detections to paraphrasing. The false-positive rate matters more than our balanced test set suggests. If 1% of incoming mail were phishing, the recall and FPR we measured would mean that about half of DistilBERT's alarms are correct, and only 7% of the alarms of zero-shot Qwen.

**Mail in other languages.** The picture changes when legitimate mail arrives in a language the classifier was not trained on. An English-trained DistilBERT would block most legitimate Russian and Kyrgyz mail, so in a country such as Kyrgyzstan it could not be used without training data in both languages. Few-shot Gemma keeps far more of this mail in the inbox, but it lets through 11-13% of the translated phishing. Hasan et al. saw the same kind of failure in commercial LLMs, where translation raised false alarms while recall stayed high [@hasan]. We find it in all three detector families, and most strongly in the fine-tuned transformer. An evaluation that translates only phishing emails would miss it. When an email is in a language the filter was not tested on, its verdict should not block the email alone, and signals that do not depend on the language, such as headers, links and sender reputation, should decide.

**Few-shot examples.** Four labelled examples are a cheap way to cut an LLM's false alarms, and they worked for both models in all three languages. The same examples made both models easier to attack. A team that tunes a prompt on clean emails would see only the improvement, so a prompt should be tested against injected emails before it is used. A test with a single injected sentence is not enough either, because the sentence that fooled Qwen helped Gemma detect phishing.

### B. Possible Explanations

We did not run experiments to isolate causes, so the following explanations are hypotheses.

*Why the classifiers flag translated mail.* The training set contains almost no text in other scripts, and what it contains is phishing: of the 109 training emails in which more than a fifth of the characters are non-ASCII, 108 are phishing. A classifier can learn from this that unfamiliar characters signal phishing. DistilBERT also splits Cyrillic words into many small pieces. Its 256-token limit covers about 45% of the English text in the subset, but only 23% of the Russian and 27% of the Kyrgyz.

*Why few-shot prompts are easier to attack.* The examples make both models more willing to answer *legitimate*, which is why false alarms fall. An injected sentence that argues for *legitimate* then has less resistance to overcome. This does not explain why the two models fall for different sentences.

*Why Kyrgyz is not clearly harder.* We expected a low-resource language to cause more errors than Russian. For the classifiers, both languages are almost equally unfamiliar, so there is little left to lose. Only zero-shot Qwen shows a clear gap, and there we cannot tell the language itself from the lower quality of the Kyrgyz translations.

### C. Limitations

**Data.** Phishing and legitimate emails still come from different sources and years. Among the training emails, 47% of the legitimate ones mention a year from 2000 to 2002, against 4% of the phishing ones. Deleting every year from 1900 to 2099 in the training and test emails lowered the F1 of logistic regression only from 0.984 to 0.982, but other traces, such as Enron's business topics, remain. The clean results are therefore likely to be higher than they would be on an organisation's own mail. The Kaggle phishing class also contains plain spam, and few-shot Gemma, whose phishing examples come only from Nazario, misses more of that class (recall 0.825, against 0.932 on Nazario). Part of what we count as missed phishing may be spam that the model reasonably does not call phishing. These corpora are public, so the LLMs may have seen some of the emails during their own training.

**Attacks.** We test two injected sentences and one paraphrasing prompt, and our attacker does not adapt to the detector. A determined attacker could do better, so our success rates are closer to a lower bound than to a worst case. Qwen both wrote the paraphrases and was tested on them. Our proposal planned a check of sampled attacked emails by hand, which we did not carry out, so we cannot say how many of them lost their meaning. All translations come from one system and contain errors, so some false alarms may be a reaction to clumsy text and not to the language. Real Russian and Kyrgyz emails could give different rates.

**Models and sample size.** We test two open-weight LLMs in quantized builds that fit on a laptop. Larger or commercial models may behave differently. The LLMs saw 1,000 emails, and only 200 per language in the translation test, where differences of a few points cannot be detected. We compare several detectors and attacks without correcting for multiple comparisons, so a single interval that only just excludes zero should be read with caution. We also did not test any defence, such as filtering injected instructions or translating emails into English before classification.

## VII. Ethical Considerations

**No one was targeted.** We sent no email at any point. Every attack ran offline against detectors on our own laptop, and we did not test any organisation's filter or any commercial AI service.

**Personal data.** We use only public research corpora and collected no new emails. These corpora still contain messages written by real people: Enron-Spam comes from employees' mailboxes, and the Nazario corpus from one person's inbox. We delete the names tied to how each corpus was collected and replace email addresses and links with tokens, but other names remain in the text. For this reason we quote no email in this paper and do not redistribute the emails. The repository holds only a script that downloads them from their original sources. NLLB-200 and all detectors run locally, so no email text was sent to an outside service.

**Risk of misuse.** Paraphrased and translated phishing could help an attacker, so we do not publish the attacked emails. The repository does contain the code that generates them, because the results could not be checked without it. We consider the added risk small. The code uses public models and a plain rewriting prompt, the two injected sentences are simple variants of known techniques [@hasan], [@koide], and nearly all links in the emails have been replaced by a token, so the output is not ready to send. The findings are more useful to defenders, who can test their own filter for the same weaknesses.

**Fairness.** A filter that blocks most mail in Russian or Kyrgyz harms people who write in those languages, even if its accuracy on English looks excellent. We therefore report false alarms on translated legitimate mail as a main result.

## VIII. Conclusion

We compared TF-IDF classifiers, a fine-tuned DistilBERT and two local LLMs on the same emails, before and after paraphrasing, translation and prompt injection.

**RQ1.** On clean English emails the trained classifiers are ahead. DistilBERT reaches an F1 of 0.986 on the full test set, and logistic regression is statistically level with it at 0.984. On the 1,000-email subset the LLMs reach 0.925 to 0.947. Zero-shot prompting raises many false alarms (12.4% and 14.4%). Four examples cut them to 6.2% and 2.0%, at a large cost in recall for Gemma.

**RQ2.** Paraphrasing costs the detectors between 1.2% and 11.4% of the phishing they had caught. Prompt injection fails against the trained classifiers and the zero-shot LLMs but succeeds in up to 9.2% of cases against the few-shot LLMs. Translation hardly lowers recall, except for logistic regression.

**RQ3.** Translation does its damage through false alarms. DistilBERT flags more than 70% of legitimate emails in Russian and Kyrgyz, and only few-shot Gemma stays below 10%. Kyrgyz is not clearly harder than Russian: on the 200 emails that every detector read, only zero-shot Qwen shows a reliable difference.

A high score on clean English email therefore says little about how a filter will behave under attack or in another language. We recommend testing a detector on injected emails and on legitimate mail in every language its users write in before it is deployed.

Future work should use real Russian and Kyrgyz emails, train a multilingual classifier on them, and test defences such as translating mail into English first. An attacker who adapts to the detector would also give a better estimate of the worst case.

## References

<!-- Built by src/build_paper.py from the [@key] markers, in order of first citation. -->
