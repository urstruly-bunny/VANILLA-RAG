from pathlib import Path
import re
import json
import pandas as pd
import numpy as np
from rag import retrieve, generate_answer, get_gemini_client, GEMINI_MODEL, get_embedder

SEPARATOR = re.compile(r"^-{5,}\s*$", re.MULTILINE)

def load_questions(path):
    raw = Path(path).read_text(encoding="utf-8")
    blocks = [b.strip() for b in SEPARATOR.split(raw) if b.strip()]
    questions = []
    for block in blocks:
        fields = {}
        current_key = None
        for line in block.splitlines():
            match = re.match(r"^\s*(Q|REFERENCE ANSWER|DIFFICULTY|ANSWERABILITY|SOURCE)\s*:\s*(.*)$", line, re.I)
            if match:
                current_key = match.group(1).upper()
                fields[current_key] = match.group(2).strip()
            elif current_key:
                fields[current_key] += "\n" + line.strip()
        if fields.get("Q"):
            questions.append({
                "question": fields.get("Q", "").strip(),
                "reference_answer": fields.get("REFERENCE ANSWER", "").strip(),
                "difficulty": fields.get("DIFFICULTY", "unspecified").strip(),
                "answerability": fields.get("ANSWERABILITY", "answerable").strip().lower(),
                "source": fields.get("SOURCE", "").strip()
            })
    if not questions:
        raise ValueError("No questions found. Check the questions.txt block format.")
    return questions

def judge_answer(question, reference, generated, answerability, retrieved_chunks):
    retrieved_context = "\n\n".join(
        f"[Source: {item['source']}, Page: {item['page']}]\n{item['text']}"
        for item in retrieved_chunks
    )
    prompt = f"""You are evaluating a retrieval-augmented question answering system.
Score the generated answer using the reference answer, retrieved context, and expected answerability.
Do not reward unsupported claims.

Return ONLY valid JSON with these keys:
correctness (integer 1-5), faithfulness (integer 1-5),
answerability_handling (integer 1-5), rationale (short string).

Scoring:
- correctness: factual agreement with reference answer; for unanswerable questions, 5 means it correctly says the documents do not provide the answer.
- faithfulness: whether the answer's factual claims are supported by the retrieved context.
- answerability_handling: 5 means it answers answerable questions and abstains on unanswerable questions; 1 means the opposite.

QUESTION: {question}
EXPECTED ANSWERABILITY: {answerability}
REFERENCE ANSWER: {reference}
RETRIEVED CONTEXT: {retrieved_context}
GENERATED ANSWER: {generated}
"""
    response = get_gemini_client().models.generate_content(
        model=GEMINI_MODEL,
        contents=prompt,
        config={"response_mime_type": "application/json"}
    )
    data = json.loads(response.text)
    return {
        "correctness": int(data.get("correctness", 0)),
        "faithfulness": int(data.get("faithfulness", 0)),
        "answerability_handling": int(data.get("answerability_handling", 0)),
        "rationale": str(data.get("rationale", ""))
    }

def source_rank(retrieved, expected_source):
    if not expected_source:
        return None
    expected = Path(expected_source).name.lower()
    for rank, item in enumerate(retrieved, start=1):
        if Path(item["source"]).name.lower() == expected:
            return rank
    return 0

def run_evaluation(questions, store, top_k=4):
    rows = []
    for item in questions:
        retrieved = retrieve(item["question"], store, top_k)
        answer = generate_answer(item["question"], retrieved)
        judge = judge_answer(
            item["question"], item["reference_answer"], answer, item["answerability"], retrieved
        )
        rank = source_rank(retrieved, item["source"])
        rows.append({
            "question": item["question"],
            "difficulty": item["difficulty"],
            "answerability": item["answerability"],
            "expected_source": item["source"],
            "retrieved_sources": ", ".join(dict.fromkeys(x["source"] for x in retrieved)),
            "source_rank": rank,
            "source_hit_at_k": (rank is not None and rank > 0) if rank is not None else None,
            "correctness_1_to_5": judge["correctness"],
            "faithfulness_1_to_5": judge["faithfulness"],
            "answerability_handling_1_to_5": judge["answerability_handling"],
            "generated_answer": answer,
            "judge_rationale": judge["rationale"]
        })

    df = pd.DataFrame(rows)
    ranked = [r for r in df["source_rank"].tolist() if r is not None]
    hit_values = [1 if r > 0 else 0 for r in ranked]
    reciprocal_ranks = [1 / r if r > 0 else 0 for r in ranked]
    metrics = {
        "source_hit_at_k": float(np.mean(hit_values)) if hit_values else 0.0,
        "source_mrr": float(np.mean(reciprocal_ranks)) if reciprocal_ranks else 0.0,
        "mean_correctness": float(df["correctness_1_to_5"].mean()),
        "mean_faithfulness": float(df["faithfulness_1_to_5"].mean()),
        "mean_answerability_handling": float(df["answerability_handling_1_to_5"].mean())
    }
    return {"rows": rows, "dataframe": df, "metrics": metrics}
