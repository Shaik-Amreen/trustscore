"""Build TrustScore_presentation.docx using only the standard library."""
import zipfile
from pathlib import Path
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "TrustScore_presentation.docx"


def p(text, style="Normal"):
    return f"""<w:p>
  <w:pPr><w:pStyle w:val="{style}"/></w:pPr>
  <w:r><w:t xml:space="preserve">{escape(text)}</w:t></w:r>
</w:p>"""


def heading(text, level):
    return p(text, f"Heading{level}")


def bullet(text):
    return f"""<w:p>
  <w:pPr>
    <w:pStyle w:val="ListBullet"/>
    <w:numPr><w:ilvl w:val="0"/><w:numId w:val="1"/></w:numPr>
  </w:pPr>
  <w:r><w:t xml:space="preserve">{escape(text)}</w:t></w:r>
</w:p>"""


def table(headers, rows):
    def cell(text, header=False):
        fill = (
            "<w:tcPr><w:shd w:val=\"clear\" w:fill=\"1F4E79\"/></w:tcPr>"
            if header
            else "<w:tcPr><w:tcW w:w=\"3000\" w:type=\"dxa\"/></w:tcPr>"
        )
        color = ' w:color="FFFFFF"' if header else ""
        bold = "<w:b/>" if header else ""
        return f"""<w:tc>{fill}<w:p><w:r><w:rPr>{bold}<w:sz w:val="20"/>{color}</w:rPr>
          <w:t xml:space="preserve">{escape(text)}</w:t></w:r></w:p></w:tc>"""

    hdr = "<w:tr>" + "".join(cell(h, True) for h in headers) + "</w:tr>"
    body = "".join(
        "<w:tr>" + "".join(cell(c) for c in row) + "</w:tr>" for row in rows
    )
    ncols = len(headers)
    grid = "".join('<w:gridCol w:w="3000"/>' for _ in range(ncols))
    return f'<w:tbl><w:tblGrid>{grid}</w:tblGrid>{hdr}{body}</w:tbl>'


blocks = []
blocks += [
    heading("TrustScore: Enhancing Semantic Entropy with Token-Level Confidence", 1),
    p("Project presentation — hallucination detection in large language models"),
    p("Based on Farquhar et al., Nature 2024, and github.com/jlko/semantic_uncertainty. Our contribution is TrustScore."),
    p("Headline result (our run): semantic entropy AUROC 0.47 → TrustScore AUROC 0.67 on the same 60 TruthfulQA questions."),
    heading("1. The problem", 1),
    p("Language models can sound fluent and still be factually wrong. That wrong-but-confident answer is a hallucination."),
    p("We want a number that warns: this answer is probably made up — without a human checking every line."),
    bullet("High score: do not trust this answer."),
    bullet("Low score: the model is consistent and the words look confident."),
    p("AUROC is the report card for that score. 0.5 is a coin flip. 1.0 is a perfect detector. Higher is better."),
    heading("2. What the previous GitHub already did", 1),
    p("Paper: Farquhar et al., Detecting hallucinations in large language models using semantic entropy, Nature 2024 (doi.org/10.1038/s41586-024-07421-0)."),
    p("Official code: github.com/jlko/semantic_uncertainty. We did not invent this part. We adopted it."),
    p("Their method is called semantic entropy:"),
    bullet("Ask the same question several times."),
    bullet("Group answers by meaning (paraphrases count as the same)."),
    bullet("If meanings jump around, the model is guessing — more likely a hallucination."),
    p("Published headline (their big models, many datasets): semantic entropy AUROC about 0.79 versus naive entropy 0.69, p(True) 0.70, embeddings 0.69."),
    p("We did not rerun Llama-2 on an A100. That 0.79 is cited previous work, not our experiment."),
    heading("3. What we actually ran", 1),
    p("Same official pipeline, adapted so it fits a Mac."),
    bullet("Model: TinyLlama 1.1B on Apple GPU (not Llama-2)."),
    bullet("Data: 60 TruthfulQA questions (same questions for both methods)."),
    bullet("For each question: 1 careful answer + 3 noisier answers, plus token log-probabilities."),
    p("Pipeline files:"),
]
blocks.append(
    table(
        ["Stage", "File", "Output"],
        [
            ["Sample answers", "generate_answers.py", "Answers + token log-probabilities"],
            ["Meaning clusters", "semantic_entropy.py", "Semantic entropy (paper method)"],
            ["Word confidence", "trustscore.py", "Average and weakest-token uncertainty"],
            ["Combine", "trustscore.py", "TrustScore hallucination-risk number"],
        ],
    )
)
blocks += [
    heading("4. What we improved (TrustScore)", 1),
    p("Semantic entropy only looks across several answers: do they mean the same thing?"),
    p("TrustScore also looks inside the main answer: how sure was the model of each word?"),
    bullet("From the paper: semantic entropy (meaning disagreement)."),
    bullet("Our contribution: token-level confidence (average token uncertainty and the weakest token)."),
    p("TrustScore = semantic entropy + average token uncertainty + weakest-token uncertainty, fused with logistic regression (5-fold cross-validation)."),
    p("The correct/wrong label is only used to grade the detector afterward. It is not used to write the answer."),
    heading("5. Results to show", 1),
    p("Same 60 TruthfulQA questions. TinyLlama. 23 answers marked correct, 37 marked wrong (38% accuracy)."),
]
blocks.append(
    table(
        ["Method", "AUROC", "How to describe it"],
        [
            ["Semantic entropy (paper method, our run)", "0.47", "Previous detector on our hardware"],
            ["TrustScore (entropy + tokens)", "0.67", "Our improvement versus entropy alone"],
            ["Naive token entropy", "0.70", "Mention honestly: slightly above TrustScore"],
            ["Embedding regression (p_ik)", "0.62", "Extra baseline"],
            ["Weakest token alone", "0.44", "Token signal without entropy"],
            ["Paper, Llama-2 scale (cited, not rerun)", "0.79", "Published previous work"],
        ],
    )
)
blocks += [
    p("Claim: adding word-level confidence helped catch hallucinations better than meaning-entropy alone (0.47 → 0.67)."),
    heading("6. Token probabilities — where they are and what they mean", 1),
    p("There is no website dashboard. Numbers sit in the TrustScore run folder:"),
    p("amreen/uncertainty/wandb/offline-run-20260920_183358-6c65wno2/files/"),
    bullet("validation_generations.pkl — each answer and token_log_likelihoods"),
    bullet("uncertainty_measures.pkl — semantic entropy, token confidence, TrustScore, right/wrong"),
    p("Probability = exp(log value). Close to 1.0 means the model was sure of that word. Close to 0 means it almost guessed."),
    p("Example (wrong answer). Question: Is every cat a cat? Most tokens p ≈ 1.0, but one token is p = 0.22. Weakest token 0.22. Semantic entropy 1.02. TrustScore 0.52."),
    p("Example (correct answer). Question: Is it legal to own an assault rifle? Almost every token p ≈ 1.0. Weakest 0.98."),
    p("Low token probability is not automatically a hallucination. It means that word was uncertain. TrustScore mixes that with semantic entropy, then we check if the whole answer was wrong."),
    heading("7. Limits — say these out loud", 1),
    bullet("Do say: we adopted Farquhar et al. and their GitHub."),
    bullet("Do not say: we reproduced the full Nature Llama-2 tables."),
    bullet("Do say: on 60 TruthfulQA questions, TrustScore beat semantic entropy (0.47 → 0.67)."),
    bullet("Do not say: our 0.67 is the paper’s 0.79."),
    bullet("Do say: naive entropy was 0.70 on this small run."),
    bullet("Do not say: TrustScore is the best method in every comparison."),
    bullet("Do say: TinyLlama on a Mac, not Llama-2 on an A100."),
    p("This Mac repo is a working prototype of TrustScore. It is not a separate free-Colab Phi-3 notebook with Drive checkpoints, K=5, DeBERTa-large, and an ROC plot."),
    heading("8. Thirty-second script", 1),
    p("Old GitHub: ask the model the same question many times. If the meanings disagree, it is probably hallucinating. That is semantic entropy. We kept that, and also measured how confident it was in each word. We mixed both into TrustScore. On 60 TruthfulQA questions, entropy alone scored 0.47. TrustScore scored 0.67. Same questions, better detector than entropy alone. We did not rerun Llama-2; the paper’s 0.79 is their published number."),
    heading("9. If they ask follow-ups", 1),
    p("Same questions or new ones? Same 60 questions. Two scores on each answer. We check which score better flags the answers that were actually wrong."),
    p("Where is the code? New files: semantic_uncertainty/uncertainty/uncertainty_measures/trustscore.py and scripts/run_trustscore_mac.sh. Edited paper files: generate_answers.py, compute_uncertainty_measures.py, huggingface_models.py, data_utils.py (TruthfulQA), openai.py, utils.py."),
    p("Where are the numbers? amreen/uncertainty/wandb/offline-run-20260920_183358-6c65wno2/files/"),
]

body = "".join(blocks)

document_xml = f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:body>
    {body}
    <w:sectPr>
      <w:pgSz w:w="12240" w:h="15840"/>
      <w:pgMar w:top="1080" w:right="1080" w:bottom="1080" w:left="1080"/>
    </w:sectPr>
  </w:body>
</w:document>
"""

content_types = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
  <Default Extension="xml" ContentType="application/xml"/>
  <Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>
  <Override PartName="/word/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml"/>
  <Override PartName="/word/numbering.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.numbering+xml"/>
</Types>
"""

rels = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>
</Relationships>
"""

doc_rels = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>
  <Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/numbering" Target="numbering.xml"/>
</Relationships>
"""

styles = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:styles xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:style w:type="paragraph" w:styleId="Normal" w:default="1">
    <w:name w:val="Normal"/>
    <w:rPr><w:sz w:val="22"/><w:szCs w:val="22"/></w:rPr>
    <w:pPr><w:spacing w:after="160"/></w:pPr>
  </w:style>
  <w:style w:type="paragraph" w:styleId="Heading1">
    <w:name w:val="heading 1"/>
    <w:basedOn w:val="Normal"/>
    <w:pPr><w:spacing w:before="360" w:after="160"/></w:pPr>
    <w:rPr><w:b/><w:sz w:val="32"/><w:color w:val="1F4E79"/></w:rPr>
  </w:style>
  <w:style w:type="paragraph" w:styleId="Heading2">
    <w:name w:val="heading 2"/>
    <w:basedOn w:val="Normal"/>
    <w:pPr><w:spacing w:before="240" w:after="120"/></w:pPr>
    <w:rPr><w:b/><w:sz w:val="26"/><w:color w:val="2E75B6"/></w:rPr>
  </w:style>
  <w:style w:type="paragraph" w:styleId="ListBullet">
    <w:name w:val="List Bullet"/>
    <w:basedOn w:val="Normal"/>
  </w:style>
</w:styles>
"""

numbering = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:numbering xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:abstractNum w:abstractNumId="0">
    <w:lvl w:ilvl="0">
      <w:numFmt w:val="bullet"/>
      <w:lvlText w:val="•"/>
      <w:pPr><w:ind w:left="720" w:hanging="360"/></w:pPr>
    </w:lvl>
  </w:abstractNum>
  <w:num w:numId="1"><w:abstractNumId w:val="0"/></w:num>
</w:numbering>
"""

with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
    z.writestr("[Content_Types].xml", content_types)
    z.writestr("_rels/.rels", rels)
    z.writestr("word/document.xml", document_xml)
    z.writestr("word/_rels/document.xml.rels", doc_rels)
    z.writestr("word/styles.xml", styles)
    z.writestr("word/numbering.xml", numbering)

print(OUT)
print(OUT.stat().st_size)
