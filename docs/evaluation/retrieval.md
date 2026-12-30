# ShopEase retrieval comparison

2026-12-25 16:01, 20 questions, top 5 chunks, no LLM calls (multi-query off).

| Setup | Context recall | Context precision | MRR |
|---|---|---|---|
| Vector search only | 0.90 | 0.49 | 0.87 |
| + keyword search (hybrid) | 0.90 | 0.50 | 0.87 |
| + section labels | 0.90 | 0.52 | 0.84 |
| + reranker | 0.90 | 0.50 | 0.85 |

## Questions with missing evidence

| Setup | Question | Needed | Retrieved |
|---|---|---|---|
| Vector search only | I ordered black shoes and got brown ones | 8.7 | nothing |
| Vector search only | My headphones stopped working after 3 weeks. Can I still return them, or is it a warranty thing? | 8.1/Q5/Q6/15.6 + 11.1/11.2/Q13 | 15.6 Q6 8.1 |
| Vector search only | How will I get my money back if my order has already shipped and can't be cancelled? | 7.2/Q4 + 9.1/9.2/Q8 | Q4 7.2 7.1 7.4 7.3 |
| + keyword search (hybrid) | I ordered black shoes and got brown ones | 8.7 | nothing |
| + keyword search (hybrid) | My headphones stopped working after 3 weeks. Can I still return them, or is it a warranty thing? | 8.1/Q5/Q6/15.6 + 11.1/11.2/Q13 | 15.6 Q6 8.1 |
| + keyword search (hybrid) | How will I get my money back if my order has already shipped and can't be cancelled? | 7.2/Q4 + 9.1/9.2/Q8 | Q4 7.1 Q17 7.2 7.4 |
| + section labels | I ordered black shoes and got brown ones | 8.7 | nothing |
| + section labels | My headphones stopped working after 3 weeks. Can I still return them, or is it a warranty thing? | 8.1/Q5/Q6/15.6 + 11.1/11.2/Q13 | 15.6 Q6 8.1 |
| + section labels | How will I get my money back if my order has already shipped and can't be cancelled? | 7.2/Q4 + 9.1/9.2/Q8 | Q4 7.1 Q17 7.2 7.4 |
| + reranker | I ordered black shoes and got brown ones | 8.7 | nothing |
| + reranker | My headphones stopped working after 3 weeks. Can I still return them, or is it a warranty thing? | 8.1/Q5/Q6/15.6 + 11.1/11.2/Q13 | 15.6 Q6 8.1 |
| + reranker | How will I get my money back if my order has already shipped and can't be cancelled? | 7.2/Q4 + 9.1/9.2/Q8 | 7.1 7.2 Q4 7.3 10.2 |
