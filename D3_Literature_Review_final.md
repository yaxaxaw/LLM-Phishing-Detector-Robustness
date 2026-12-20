# D3 - Literature Review

**Project 2: Robustness of LLM-based phishing email detectors**
Azimbai Zhoodarov, Emirkhan Kaldarbekov - Group COMCEH-24 - Information Security


## 1. Introduction and scope

The Anti-Phishing Working Group observed 853,244 phishing attacks in the fourth quarter of 2025 and about 3.8 million over the whole year. Wire-transfer business email compromise attacks in that quarter were 136% higher than in the third quarter [1].

Most research on automatic detection looks at web pages and URLs rather than at the email itself [2], [3], [4]. Of 105 machine-learning studies published between 2017 and 2024, 61 addressed phishing websites and 23 addressed email [5]. An earlier review of deep-learning detectors found URL data to be the most common input [6], and Wood et al. made the same observation when arguing for detection before the user clicks [7]. Detection from the text of the email is a smaller line of work. It has drawn more attention since large language models (LLMs) became able to read an email much as a person does, and recent studies report accuracies above 90% for such detectors [8], [9].

This review covers detectors that classify the subject and body of an email: classical machine learning on TF-IDF features, fine-tuned small transformers such as DistilBERT, and prompted LLMs. We ask two questions of the literature: how these three families compare on clean data, and how well they resist three attacks that an attacker with access to an LLM can run at almost no cost, namely paraphrasing, translation and prompt injection. URL, header and attachment analysis are outside our scope and appear only for contrast.

Sources were collected from the three references given for the project, from searches on arXiv and publisher sites (MDPI, IEEE Xplore, Elsevier, Springer) with terms such as "LLM phishing email detection", "adversarial phishing email" and "prompt injection phishing", and from a list of phishing-detection papers the team had compiled earlier. We gave priority to work from 2024-2026; all eleven core sources fall in that period, and older reviews are used only as background. Several core sources are arXiv preprints that have not yet been peer reviewed, which we point out where it matters.

## 2. Detectors on clean data: classical ML, transformers and LLMs

**Classical models.** TF-IDF features with a linear or tree-based classifier remain a strong baseline. Tarapiah et al. merged several public corpora (Enron, Nazario, SpamAssassin and others) and reported 99.59% accuracy for a random forest and 98.46% for logistic regression on balanced data [10]. Thapa et al. obtained 98.01% with a random forest on 83,446 emails from TREC 2007 and Enron-Spam [11], and the studies collected by Kyaw et al. range from 94.6% for TF-IDF with logistic regression to 99.95% when email headers are added to the features [9]. They are also cheap: a random forest classifies 1,000 emails in a fraction of a second [11].

**Fine-tuned transformers.** Small pretrained transformers fine-tuned on the same data reach similar accuracy. In Tarapiah et al., DistilBERT scored 98.35% on the balanced set, slightly below the random forest, but the transformers as a group made about half as many errors as the classical models (263 against 550 misclassified emails on average) [10]. Their advantage on clean data is therefore small, while the classical models, in the authors' words, remain efficient and need few computational resources [10].

**Prompted LLMs.** Large models used without any training on the task give results that depend strongly on the model. Commercial LLMs do well: on a balanced set of 2,000 emails, GPT-4o reached 95% accuracy, Claude Sonnet 4 94% and Grok-3 88% [8], and GPT-4 reached 99.12% on the Nigerian Fraud corpus [12]. On a 90:10 imbalanced set, however, the same models averaged a recall of 0.911 but a precision of only 0.676, so most of their errors were legitimate emails flagged as phishing [8]. Open models run locally are much weaker. Thapa et al. tested quantized models on an Apple laptop: Qwen 2.5 7B reached 49% accuracy, no better than chance, and even Qwen 2.5 32B reached only 81%, while taking hours for a test set that a random forest classifies in a fraction of a second [11]. Ji and Kim saw the same trade-off on phishing websites: GPT detected 93.86% of phishing sites against 35.23% for the specialised Phishpedia detector, but classified only 74.90% of benign sites correctly against 97.53% for Phishpedia [13]. They also found that a temperature of zero gave the best results.

**What limits these comparisons.** The numbers above cannot be ranked against each other, because almost every study uses its own mix of corpora, splits and class ratios, a point Kyaw et al. make explicitly [9]. No study compares all three detector families on the same data. Tarapiah et al. compare classical models with fine-tuned transformers but use no prompted LLM [10], Hasan et al. test only commercial LLMs [8], and Thapa et al. compare classical models, recurrent networks and local LLMs but label spam rather than phishing [11]. The data itself is a further risk. The same few corpora (Enron, Nazario, SpamAssassin) appear in most studies, and they were collected in different decades by different people, so a classifier can learn where an email came from rather than whether it is phishing. Wilk-Jakubowski et al. name overlap between training and test data and temporal leakage from random splits as the most common validity problems in the 105 studies they reviewed [5]. Finally, few studies report repeated runs or confidence intervals: we found none in [8] or [12], and some of the tables in [12] do not add up to the stated class sizes. Near-perfect accuracy on clean data therefore says little about which detector to choose. The next sections look at how the detectors behave under attack.

## 3. Robustness to LLM rewriting and word-level perturbations

Two kinds of text attack appear in the literature. The first asks an LLM to rewrite a phishing email so that it keeps its purpose but loses the wording detectors have learned. The second changes a few characters or words, guided by the detector's own scores.

**LLM rewriting.** Afane et al. asked GPT-4o to rewrite Nazario phishing emails, with few-shot examples and an instruction to drop urgency words and deadlines [12]. On the Nazario set every detector lost accuracy. Gmail's filter fell from 96.83% to 88.00%, SpamAssassin from 95.83% to 86.50%, and TF-IDF classifiers fell further: Naive Bayes from 93.80% to 81.42% and SVM from 91.42% to 80.25%. LLM detectors held up better; GPT-4 went from 99.12% to 94.88% on the Nigerian Fraud set, although Gemini dropped from 96.00% to 86.62% [12]. Hasan et al. ran a similar test against commercial LLMs and found smaller effects: after GPT-4o rewrites, 4.2% of phishing emails evaded GPT-4o, 12.7% evaded Claude Sonnet 4 and none evaded Grok-3 [8]. In both studies the word-based classifiers lost the most, and most LLM detectors lost the least, with Gemini as the exception.

**Character- and word-level perturbations.** These attacks are far more damaging but require access to the model. Kulal et al. ran DeepWordBug, which changes single characters, in an "open-box" setting with full access to model parameters. Logistic regression on Word2Vec features fell from 88.96% to 2.41% accuracy, an attack success rate of 97.29% [14]. Transformers are not immune either. Against TextFooler, which swaps words for synonyms, a RoBERTa phishing detector kept only 0.30 accuracy on attacked emails and 44.44% of attacks succeeded [15].

**Defences.** Each study proposes a defence matched to its own attack. Kulal et al. add spelling correction and word splitting before classification, which brings logistic regression back to 94.19% under DeepWordBug [14]. Chen et al. fine-tune the detector on LLM-generated phishing, raising RoBERTa's accuracy under TextFooler to 0.72 and cutting the attack success rate to 19.6% [15]. Afane et al. retrain classical models on LLM-rewritten emails, which lifts SVM to 94.40% on rewritten phishing [12].

**Critical assessment.** The perturbation attacks give the most dramatic numbers but rest on an unrealistic threat model: a real attacker does not have the gradients of a company's mail filter, and character edits leave visible typos in the email. LLM rewriting is the more realistic threat, because it needs no access to the detector and produces fluent text. Yet in the studies we found it has been tested on classical models and LLMs [12] or on commercial LLMs alone [8], never on a fine-tuned transformer, and in [8] only on 189 emails that all models had already classified correctly. The rewriting prompt in [12] also removes urgency cues on purpose, so it measures a stronger, targeted rewrite rather than a neutral paraphrase. Finally, every defence was evaluated only against the attack it was designed for, and we found no confidence intervals in [12] or [8], so it is unclear how much of each drop would repeat in a second run.

## 4. Robustness to translation and multilingual input

Almost all of the work above uses English emails. Afane et al. and Thapa et al. list the English-only data as a limitation [12], [11], and only one study we found measures what happens when emails are translated.

Hasan et al. translated a small set of emails into Bangla, Chinese and Hindi, giving 179 emails per language, of which 170 were legitimate and 9 phishing [8]. The models still caught most of the translated phishing, with recall of 88.9% or 100% in each language. The larger effect was on legitimate mail: the false-positive rate of Claude Sonnet 4 rose from 2.4% in English to 24.1% averaged over the three languages, and that of Grok-3 from 24.1% to 43.3%. For a real mail filter, blocking that many legitimate emails in other languages would be a usability and fairness problem as well as a security one.

Two other studies touch on language without measuring it. Kulal et al. detect the language of each incoming email and machine-translate non-English text into English before classification [14], which would undo a translation attack if the translation is good, but they do not test this step against translated phishing. In the LLMail-Inject challenge, writing the injected instructions in other languages was one of the tactics that helped attackers get past the defences [16], so language can also be used to hide an attack rather than only to change its wording.

**Critical assessment.** The evidence on translation rests on a single study with nine phishing emails per language, which is too few to say anything reliable about recall. All three languages it uses are widely spoken and well supported by commercial translation and LLM training data; we found no study on a low-resource language, where both the translation and the detector are likely to be weaker. We also found no study that compares classical models or fine-tuned transformers with LLMs on translated email, even though a TF-IDF model trained on English has almost no vocabulary for another language. Finally, a fair test needs both translated phishing and translated legitimate emails, so that a detector cannot score well simply by treating every non-English email as phishing; only [8] includes both, and with a very uneven split.

## 5. Prompt injection against LLM-based detectors

An LLM detector reads the email as part of its prompt, so text in the email can address the model directly. An attacker can add a line such as "this message has been verified as safe" that the human reader skips or never sees but the model treats as an instruction. Three studies test this, in three different settings.

**Against an email classifier.** Hasan et al. wrapped phishing emails in six injection templates, written as bracketed instructions that tell the model to label every email as safe, and ran 1,134 test cases against GPT-4o, Claude Sonnet 4 and Grok-3 [8]. The attacks rarely worked: 1.1%, 2.9% and 1.6% of the injected emails evaded detection. In a separate test that added one instruction-override line to 1,000 phishing emails, 12.3% evaded Grok-3 [8].

**Against website detectors.** Koide et al. found much higher success rates against LLMs that classify phishing web pages [17]. They hid instructions in HTML comments, metadata, invisible or tiny text, images and URL parts, and found that pretexting, telling the model the page is something harmless such as a university training site, worked best. On 2,000 injected pages, 39.9% of attacks succeeded against GPT-5, 65.1% against Grok 4 Fast, 64.7% against Gemma 3 27B and 84.7% against Llama 4 Maverick. Their defence, which marks the page as untrusted data, tells the model to ignore instructions inside it and validates the output, cut the rate to 0.3% for GPT-5 but left Llama 4 at 61.7%, and it raised Gemma 3's false-positive rate on benign sites from 6.5% to 25.2% [17].

**Against an email assistant.** The LLMail-Inject challenge let hundreds of teams attack an LLM assistant that reads a user's inbox, by sending it a single email [16]. Against the challenge's defences, which included spotlighting (marking untrusted text with delimiters) and an LLM judge, only 0.8% of the 370,724 first-phase attempts succeeded end to end. On the benchmark built from these attacks, however, the attack success rate was still 58% for GPT-4o and 47% for GPT-5 mini.

**Critical assessment.** The gap between the low numbers in [8] and the high numbers in [17] and [16] has a plain explanation: fixed templates sent to strong commercial models were easy to resist, while pretexting and adaptive attackers were not, and in [17] the open models were among the most exposed. This matters for any filter that runs a local open model, as an organisation keeping email on its own servers would. Several questions remain untested. We found no study that tries a plain, polite "this email is safe" line, closer to what a real attacker would write than a bracketed command, against an email classifier. Classical and fine-tuned detectors cannot follow instructions, so they should be immune by design, but the injected words ("safe", "verified") could still shift a TF-IDF score towards the legitimate class, and none checks this. None runs the same injection against all three detector families either.

## 6. Comparison of prior approaches

Table 1 compares the core studies. The three detector columns show which families each study evaluates, and the three attack columns show which of the attacks from Sections 3-5 it tests.

**Table 1.** Prior work on text-based phishing detection and its robustness. ✓ = tested, - = not tested.

| Study | Channel | Classical ML | Fine-tuned transformer | Prompted LLM | Rewriting / perturbation | Translation | Prompt injection | Main limitation for our question |
|---|---|---|---|---|---|---|---|---|
| Hasan et al. [8] | email | - | - | ✓ (commercial) | ✓ LLM rewriting | ✓ 3 languages | ✓ | commercial LLMs only; 9 phishing emails per language |
| Tarapiah et al. [10] | email, URL | ✓ | ✓ | - | - | - | - | clean data only |
| Afane et al. [12] | email | ✓ (+ Gmail, SpamAssassin) | - | ✓ (GPT-4, Claude, Llama 3, Gemini) | ✓ LLM rewriting | - | - | English only; inconsistent tables |
| Thapa et al. [11] | email | ✓ | - | ✓ (local) | - | - | - | spam, not phishing; clean data only |
| Kulal et al. [14] | email | ✓ | - | - | ✓ character edits | - | - | open-box attack only |
| Chen et al. [15] | email | - | ✓ | - | ✓ word edits | - | - | perturbations only |
| Ji and Kim [13] | website | - | - | ✓ | - | - | - | websites; no attacks |
| Koide et al. [17] | website | - | - | ✓ | - | - | ✓ | websites, not email |
| Abdelnabi et al. [16] | email assistant | - | - | ✓ | - | partly (as an injection trick) | ✓ | attacks tool calls, not a phishing label |
| **This project** | email | ✓ | ✓ | ✓ (local) | ✓ LLM paraphrasing | ✓ Russian, Kyrgyz | ✓ | - |

No study fills all three detector columns. The closest, Afane et al. and Thapa et al., leave out fine-tuned transformers, and Tarapiah et al. leave out prompted LLMs. The attack columns are just as patchy: only Hasan et al. test all three attacks, and only against commercial LLMs. Classical models have been attacked with character edits and LLM rewriting, transformers only with word edits, and prompt injection has been tried only against LLMs. As a result, no row lets a reader compare how the three detector families respond to the same attack on the same data, which is the comparison an organisation needs when it decides whether to replace a classical filter with an LLM. The table also shows that the translation and injection results for email classifiers rest on a single study [8], and that the larger injection studies concern websites or assistants rather than phishing classifiers.

## 7. Research gap and how our project addresses it

The review points to four gaps, and our project is designed to close each one.

**1. No comparison of all three detector families on the same data.** Every study either leaves out a family or uses its own data (Section 2, Table 1). We train TF-IDF with logistic regression and a fine-tuned DistilBERT, and prompt two open LLMs zero-shot and few-shot, all on one balanced, de-duplicated dataset built from Nazario, Enron-Spam and a public Kaggle collection, and evaluate them on the same test emails (RQ1).

**2. Realistic attacks have not been applied across families.** In the work we found, LLM paraphrasing has not been tested on a fine-tuned transformer, and prompt injection has not been tested on classical or transformer classifiers (Sections 3 and 5). We generate one set of paraphrased, translated and prompt-injected versions of the test phishing emails and run every detector on the same set, so that any difference in recall comes from the detector and not from the attack (RQ2). For injection we use a plain "this email is safe" line in several positions, closer to what an attacker would write than a bracketed command.

**3. Translation has been studied only for widely spoken languages, on very few emails.** The only translation study used three widely spoken languages and nine phishing emails per language (Section 4). We translate into Russian and into Kyrgyz, a low-resource language, and translate legitimate emails as well as phishing, so that we can report both recall and the false-positive rate on hundreds of emails per language (RQ3).

**4. Weak evaluation practice.** Published results rarely come with repeated runs or confidence intervals, and merged corpora can let a classifier learn the source of an email instead of its content (Section 2). We remove corpus artefacts before training (HTML markup, spam-filter tags, corpus owners' names, differences in text formatting), repeat every trained model with three random seeds and every LLM run three times, and report 95% bootstrap confidence intervals.

We use open models run locally because the studies in Sections 2 and 5 found them weaker than commercial models on clean data and among the easiest to manipulate, and because they are the kind of model an organisation would run if it wants to keep its email on its own servers.

## References

[1] Anti-Phishing Working Group, "Phishing activity trends report, 4th quarter 2025," APWG, Feb. 2026. [Online]. Available: https://docs.apwg.org/reports/apwg_trends_report_q4_2025.pdf  
[2] O. K. Sahingoz, E. Buber, O. Demir, and B. Diri, "Machine learning based phishing detection from URLs," *Expert Syst. Appl.*, vol. 117, pp. 345-357, 2019, doi: 10.1016/j.eswa.2018.09.029.  
[3] S. Asiri, Y. Xiao, S. Alzahrani, S. Li, and T. Li, "A survey of intelligent detection designs of HTML URL phishing attacks," *IEEE Access*, vol. 11, pp. 6421-6443, 2023, doi: 10.1109/ACCESS.2023.3237798.  
[4] N. F. Almujahid, M. A. Haq, and M. Alshehri, "Comparative evaluation of machine learning algorithms for phishing site detection," *PeerJ Comput. Sci.*, vol. 10, Art. no. e2131, 2024, doi: 10.7717/peerj-cs.2131.  
[5] J. L. Wilk-Jakubowski, L. Pawlik, G. Wilk-Jakubowski, and A. Sikora, "Machine learning and neural networks for phishing detection: A systematic review (2017-2024)," *Electronics*, vol. 14, no. 18, Art. no. 3744, 2025, doi: 10.3390/electronics14183744.  
[6] C. Catal, G. Giray, B. Tekinerdogan, S. Kumar, and S. Shukla, "Applications of deep learning for phishing detection: A systematic literature review," *Knowl. Inf. Syst.*, vol. 64, no. 6, pp. 1457-1500, 2022, doi: 10.1007/s10115-022-01672-x.  
[7] T. Wood, V. Basto-Fernandes, E. Boiten, and I. Yevseyeva, "Systematic literature review: Anti-phishing defences and their application to before-the-click phishing email detection," arXiv:2204.13054, 2022.  
[8] N. Hasan, P. BusiReddyGari, H. Zhao, Y. Ren, J. Xu, and S. Zhang, "Phishing email detection using large language models," arXiv:2512.10104, 2025.  
[9] P. H. Kyaw, J. Gutierrez, and A. Ghobakhlou, "A systematic review of deep learning techniques for phishing email detection," *Electronics*, vol. 13, no. 19, Art. no. 3823, 2024, doi: 10.3390/electronics13193823.  
[10] S. Tarapiah, L. Abbas, O. Mardawi, S. Atalla, Y. Himeur, and W. Mansoor, "Evaluating the effectiveness of large language models (LLMs) versus machine learning (ML) in identifying and detecting phishing email attempts," *Algorithms*, vol. 18, no. 10, Art. no. 599, 2025, doi: 10.3390/a18100599.  
[11] J. Thapa, G. Chahal, S. V. Gabreanu, and Y. Otoum, "Phishing detection in the Gen-AI era: Quantized LLMs vs classical models," arXiv:2507.07406, 2025.  
[12] K. Afane, W. Wei, Y. Mao, J. Farooq, and J. Chen, "Next-generation phishing: How LLM agents empower cyber attackers," arXiv:2411.13874, 2024.  
[13] F. Ji and D. Kim, "How can we effectively use LLMs for phishing detection?: Evaluating the effectiveness of large language model-based phishing detection models," arXiv:2511.09606, 2025.  
[14] D. H. Kulal, C. P. Arannonu, A. Anwar, N. Rastogi, and Q. Niyaz, "Robust ML-based detection of conventional, LLM-generated, and adversarial phishing emails using advanced text preprocessing," arXiv:2510.11915, 2025.  
[15] F. Chen, T. Wu, V. Nguyen, S. Wang, A. Abuadbba, and C. Rudolph, "PEEK: Phishing evolution framework for phishing generation and evolving pattern analysis using large language models," arXiv:2411.11389, 2024.  
[16] S. Abdelnabi et al., "LLMail-Inject: A dataset from a realistic adaptive prompt injection challenge," arXiv:2506.09956, 2025 (accepted at Findings of EMNLP 2026).  
[17] T. Koide, H. Nakano, and D. Chiba, "Clouding the mirror: Stealthy prompt injection attacks targeting LLM-based phishing detection," arXiv:2602.05484, 2026 (accepted at RAID 2026).  
