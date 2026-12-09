import json, csv, os
from pathlib import Path
from collections import Counter
from pipeline_adapter import run_pipeline

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "golden.jsonl"
OUT = ROOT / "results"
THRESHOLD = float(os.getenv("FAITHFULNESS_THRESHOLD", "0.80"))

def load_golden():
    return [json.loads(x) for x in DATA.read_text(encoding="utf-8").splitlines() if x.strip()]

def simple_claims(text):
    import re
    return [x.strip() for x in re.split(r'(?<=[.!?])\s+', text) if x.strip()]

def claim_supported(claim, contexts):
    # Lightweight lexical baseline only; use RAGAS/judge or human review for real evaluation.
    tokens = {t.lower() for t in claim.split() if len(t) > 3}
    evidence = {t.lower() for c in contexts for t in c.split()}
    return bool(tokens) and len(tokens & evidence) / len(tokens) >= 0.5

def main():
    OUT.mkdir(exist_ok=True)
    rows, scores, hit_count, refusal_correct = [], [], 0, 0
    for item in load_golden():
        result = run_pipeline(item["question"])
        answer = result.get("answer", "")
        contexts = result.get("contexts", [])
        sources = result.get("sources", [])
        source_hit = (not item["answerable"]) or item["source_document"] in sources
        hit_count += int(source_hit)
        if not item["answerable"]:
            refused = any(x in answer.lower() for x in ["cannot answer", "not enough information", "not present", "unable to answer"])
            refusal_correct += int(refused)
        claims = simple_claims(answer)
        score = sum(claim_supported(c, contexts) for c in claims) / len(claims) if claims else 0.0
        scores.append(score)
        rows.append({"id":item["id"],"question":item["question"],"answer":answer,
                     "contexts":contexts,"sources":sources,"expected_source":item["source_document"],
                     "source_hit":source_hit,"faithfulness_proxy":score,"answerable":item["answerable"]})
    with (OUT/"golden_run.jsonl").open("w",encoding="utf-8") as f:
        for r in rows: f.write(json.dumps(r,ensure_ascii=False)+"\n")
    hit_rate = hit_count / len(rows) if rows else 0
    avg_faith = sum(scores)/len(scores) if scores else 0
    unanswerable_n = sum(not x["answerable"] for x in load_golden())
    refusal_acc = f"{refusal_correct}/{unanswerable_n}"
    print(f"Source hit rate: {hit_rate:.2f}")
    print(f"Faithfulness proxy: {avg_faith:.2f} (not RAGAS)")
    print(f"Refusal accuracy: {refusal_acc}")
    # Error table: five lowest faithfulness proxy rows.
    worst = sorted(rows, key=lambda x: (x["source_hit"], x["faithfulness_proxy"]))[:5]
    with (OUT/"worst_5_errors.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.writer(f); w.writerow(["id","question","source_hit","faithfulness_proxy","likely_failure"])
        for r in worst:
            failure = "retrieval failure" if not r["source_hit"] or not r["contexts"] else "generation failure"
            w.writerow([r["id"],r["question"],r["source_hit"],r["faithfulness_proxy"],failure])
    print("Saved results/golden_run.jsonl and results/worst_5_errors.csv")
    if avg_faith < THRESHOLD:
        raise SystemExit(f"FAIL: faithfulness proxy {avg_faith:.2f} below threshold {THRESHOLD:.2f}")
    print("PASS: faithfulness proxy meets threshold.")

if __name__ == "__main__": main()
