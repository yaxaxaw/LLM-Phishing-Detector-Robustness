"""Turn notes/D3_Literature_Review_source.md (citation keys like [@hasan]) into the submission file.

Numbers the sources in order of first citation (IEEE style), replaces every key
with its number, drops the drafting comments and appends the reference list.
Writes deliverables/D3_Literature_Review.md. Edit the source file, then rerun.

Run:  python3 src/build_d3.py
"""
import re
from pathlib import Path

SRC = Path("notes/D3_Literature_Review_source.md")
OUT = Path("deliverables/D3_Literature_Review.md")

REFS = {
    "apwg": 'Anti-Phishing Working Group, "Phishing activity trends report, 4th quarter 2025," APWG, Feb. 2026. [Online]. Available: https://docs.apwg.org/reports/apwg_trends_report_q4_2025.pdf',
    "sahingoz": 'O. K. Sahingoz, E. Buber, O. Demir, and B. Diri, "Machine learning based phishing detection from URLs," *Expert Syst. Appl.*, vol. 117, pp. 345-357, 2019, doi: 10.1016/j.eswa.2018.09.029.',
    "asiri": 'S. Asiri, Y. Xiao, S. Alzahrani, S. Li, and T. Li, "A survey of intelligent detection designs of HTML URL phishing attacks," *IEEE Access*, vol. 11, pp. 6421-6443, 2023, doi: 10.1109/ACCESS.2023.3237798.',
    "almujahid": 'N. F. Almujahid, M. A. Haq, and M. Alshehri, "Comparative evaluation of machine learning algorithms for phishing site detection," *PeerJ Comput. Sci.*, vol. 10, Art. no. e2131, 2024, doi: 10.7717/peerj-cs.2131.',
    "wilk": 'J. L. Wilk-Jakubowski, L. Pawlik, G. Wilk-Jakubowski, and A. Sikora, "Machine learning and neural networks for phishing detection: A systematic review (2017-2024)," *Electronics*, vol. 14, no. 18, Art. no. 3744, 2025, doi: 10.3390/electronics14183744.',
    "catal": 'C. Catal, G. Giray, B. Tekinerdogan, S. Kumar, and S. Shukla, "Applications of deep learning for phishing detection: A systematic literature review," *Knowl. Inf. Syst.*, vol. 64, no. 6, pp. 1457-1500, 2022, doi: 10.1007/s10115-022-01672-x.',
    "wood": 'T. Wood, V. Basto-Fernandes, E. Boiten, and I. Yevseyeva, "Systematic literature review: Anti-phishing defences and their application to before-the-click phishing email detection," arXiv:2204.13054, 2022.',
    "hasan": 'N. Hasan, P. BusiReddyGari, H. Zhao, Y. Ren, J. Xu, and S. Zhang, "Phishing email detection using large language models," arXiv:2512.10104, 2025.',
    "kyaw": 'P. H. Kyaw, J. Gutierrez, and A. Ghobakhlou, "A systematic review of deep learning techniques for phishing email detection," *Electronics*, vol. 13, no. 19, Art. no. 3823, 2024, doi: 10.3390/electronics13193823.',
    "tarapiah": 'S. Tarapiah, L. Abbas, O. Mardawi, S. Atalla, Y. Himeur, and W. Mansoor, "Evaluating the effectiveness of large language models (LLMs) versus machine learning (ML) in identifying and detecting phishing email attempts," *Algorithms*, vol. 18, no. 10, Art. no. 599, 2025, doi: 10.3390/a18100599.',
    "thapa": 'J. Thapa, G. Chahal, S. V. Gabreanu, and Y. Otoum, "Phishing detection in the Gen-AI era: Quantized LLMs vs classical models," arXiv:2507.07406, 2025.',
    "afane": 'K. Afane, W. Wei, Y. Mao, J. Farooq, and J. Chen, "Next-generation phishing: How LLM agents empower cyber attackers," in *Proc. IEEE Int. Conf. Big Data (BigData)*, 2024, pp. 2558-2567, doi: 10.1109/BigData62323.2024.10825018.',
    "ji": 'F. Ji and D. Kim, "How can we effectively use LLMs for phishing detection?: Evaluating the effectiveness of large language model-based phishing detection models," arXiv:2511.09606, 2025.',
    "kulal": 'D. H. Kulal, C. P. Arannonu, A. Anwar, N. Rastogi, and Q. Niyaz, "Robust ML-based detection of conventional, LLM-generated, and adversarial phishing emails using advanced text preprocessing," arXiv:2510.11915, 2025.',
    "chen": 'F. Chen, T. Wu, V. Nguyen, S. Wang, A. Abuadbba, and C. Rudolph, "PEEK: Phishing evolution framework for phishing generation and evolving pattern analysis using large language models," arXiv:2411.11389, 2024.',
    "koide": 'T. Koide, H. Nakano, and D. Chiba, "Clouding the mirror: Stealthy prompt injection attacks targeting LLM-based phishing detection," arXiv:2602.05484, 2026 (accepted at RAID 2026).',
    "abdelnabi": 'S. Abdelnabi et al., "LLMail-Inject: A dataset from a realistic adaptive prompt injection challenge," arXiv:2506.09956, 2025 (accepted at Findings of EMNLP 2026).',
    # cited only in the final paper (src/build_paper.py)
    "sanh": 'V. Sanh, L. Debut, J. Chaumond, and T. Wolf, "DistilBERT, a distilled version of BERT: Smaller, faster, cheaper and lighter," arXiv:1910.01108, 2019.',
    "nllb": 'NLLB Team, "Scaling neural machine translation to 200 languages," *Nature*, vol. 630, pp. 841-846, 2024, doi: 10.1038/s41586-024-07335-x.',
}
KEY = re.compile(r"\[@([a-z]+)\]")


def build(text):
    text = re.sub(r"<!--.*?-->\n?", "", text, flags=re.S)  # drafting notes
    body, _, _ = text.partition("## References")
    order = list(dict.fromkeys(KEY.findall(body)))  # first-citation order
    unknown = [k for k in order if k not in REFS]
    assert not unknown, f"no reference entry for {unknown}"
    num = {k: i for i, k in enumerate(order, 1)}
    body = KEY.sub(lambda m: f"[{num[m.group(1)]}]", body)
    refs = "\n".join(f"[{i}] {REFS[k]}  " for k, i in num.items())
    return body.rstrip() + "\n\n## References\n\n" + refs + "\n", order


def main():
    text, order = build(SRC.read_text())
    OUT.write_text(text)
    unused = sorted(set(REFS) - set(order))
    print(f"{len(order)} sources cited, written to {OUT}")
    if unused:
        print("Defined but not cited:", unused)


if __name__ == "__main__":
    out, order = build("A [@wood] B [@hasan], [@wood].\n<!-- x [@kyaw] -->\n## References\n")
    assert order == ["wood", "hasan"] and "A [1] B [2], [1]." in out and "[@" not in out, out
    main()
