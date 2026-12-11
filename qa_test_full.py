import asyncio
from src.agent.graph import RAGAgent

agent = RAGAgent()

test_cases = [
    {
        "id": "Q1",
        "question": "What is the return window for unused items?",
        "expected_source": "company_policy.txt",
        "expected_content": ["30 days", "full refund"]
    },
    {
        "id": "Q2",
        "question": "How many days of paid annual leave?",
        "expected_source": "test_hr_policy.txt",
        "expected_content": ["20 days"]
    },
    {
        "id": "Q3",
        "question": "What is maternity leave policy?",
        "expected_source": "test_hr_policy.txt",
        "expected_content": ["90 days paid"]
    },
    {
        "id": "Q4",
        "question": "What are SmartHome Hub automation features?",
        "expected_source": "test_product_guide.md",
        "expected_content": ["automation rules", "motion", "lights"]
    },
    {
        "id": "Q5",
        "question": "How to report security incidents?",
        "expected_source": "test_security_policy.docx",
        "expected_content": ["security@company.com", "1 hour"]
    },
    {
        "id": "Q6",
        "question": "What is the warranty period for SmartHome Hub?",
        "expected_source": "test_product_guide.md",
        "expected_content": ["2 years"]
    },
    {
        "id": "Q7",
        "question": "What is the termination notice period?",
        "expected_source": "test_hr_policy.txt",
        "expected_content": ["One month notice"]
    },
    {
        "id": "Q8",
        "question": "How to contact HR department?",
        "expected_source": "test_hr_policy.txt",
        "expected_content": ["hr@company.com"]
    },
    {
        "id": "Q9",
        "question": "hi",
        "expected_source": None,
        "expected_content": []
    },
    {
        "id": "Q10",
        "question": "What is the password change frequency?",
        "expected_source": "test_security_policy.docx",
        "expected_content": ["90 days"]
    }
]

passed = 0
failed = 0
results = []

for case in test_cases:
    try:
        answer = asyncio.run(agent.answer(case["question"]))
        
        # Check if expected source is mentioned
        source_ok = True
        content_ok = True
        
        if case["expected_source"]:
            if case["expected_source"] not in answer:
                source_ok = False
        
        if case["expected_content"]:
            for content in case["expected_content"]:
                if content.lower() not in answer.lower():
                    content_ok = False
        
        status = "PASS" if (source_ok and content_ok) else "FAIL"
        
        if status == "PASS":
            passed += 1
        else:
            failed += 1
        
        results.append({
            "id": case["id"],
            "question": case["question"],
            "expected_source": case["expected_source"],
            "status": status,
            "answer_preview": answer[:200] + "..." if len(answer) > 200 else answer
        })
        
    except Exception as e:
        failed += 1
        results.append({
            "id": case["id"],
            "question": case["question"],
            "expected_source": case["expected_source"],
            "status": "ERROR",
            "answer_preview": str(e)[:200]
        })

print("=" * 70)
print("QA TEST RESULTS")
print("=" * 70)
print(f"Total tests: {len(test_cases)}")
print(f"Passed: {passed}")
print(f"Failed: {failed}")
print(f"Success rate: {passed/len(test_cases)*100:.1f}%")
print("=" * 70)

for r in results:
    print(f"{r['id']}: {r['status']} | {r['question'][:50]}")
    if r['status'] != 'PASS':
        print(f"      Expected source: {r['expected_source']}")
        print(f"      Answer preview: {r['answer_preview']}")
    print()

print("=" * 70)
print("DETAILED ANSWERS:")
print("=" * 70)
for case in test_cases:
    answer = asyncio.run(agent.answer(case["question"]))
    print(f"\n[{case['id']}] Q: {case['question']}")
    print(f"    A: {answer}")