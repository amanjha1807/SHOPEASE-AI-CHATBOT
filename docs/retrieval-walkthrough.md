# Retrieval walkthrough: one real query, step by step

This is real output from the advanced-RAG retriever, run on your actual knowledge base and your stored Chroma vectors (97 chunks after removing the table of contents, front matter and other noise). The scores below are real.

Two things differ from a live chat:
- **No reranker scores.** The cross-encoder model couldn't be downloaded in my test environment, so Step 4 keeps the fused order. That is exactly what the app does with reranking turned off. Run `python explain_retrieval.py "<question>"` from your project root to see the same tables with real rerank scores.
- **One query only.** No LLM was called, so the question is searched as typed. In the app, multi-query adds two LLM-written phrasings, and each one adds its own vector and BM25 lists to the fusion.

**Query:** How long will my refund take if I paid by UPI and cancelled the order?

Chunks searched: 97 · candidates per search: 8 · RRF k = 60 · final chunks: 5

BM25 tokens: `long refund take paid upi cancelled order`

## Step 1: vector search (meaning)

| Rank | Section | Vector score |
|---|---|---|
| 1 | 7. Cancellation policy > 7.4 Cancellation of prepaid orders | 0.534 |
| 2 | 14. Frequently asked questions > Q8. How long does a refund take? | 0.453 |
| 3 | 9. Refund policy > 9.2 Refund timelines | 0.393 |
| 4 | 10. Payments, promotions, and gift cards > 10.2 Payment deducted but order not confirmed | 0.345 |
| 5 | 9. Refund policy > 9.6 Refund to a different payment method | 0.303 |
| 6 | 14. Frequently asked questions > Q17. Can I get a refund to a different bank account? | 0.291 |
| 7 | 7. Cancellation policy > 7.2 Cancellation after shipment | 0.280 |
| 8 | 9. Refund policy > 9.1 When a refund is issued | 0.247 |

## Step 2: BM25 keyword search

| Rank | Section | BM25 score | Vector score |
|---|---|---|---|
| 1 | 14. Frequently asked questions > Q8. How long does a refund take? | 13.36 | 0.453 |
| 2 | 14. Frequently asked questions > Q2. How long does standard delivery take? | 11.72 | -0.031 |
| 3 | 9. Refund policy > 9.5 Partial refunds | 6.63 | 0.234 |
| 4 | 9. Refund policy > 9.1 When a refund is issued | 6.31 | 0.247 |
| 5 | 7. Cancellation policy > 7.3 Cancellation of Cash on Delivery orders | 5.34 | 0.222 |
| 6 | 10. Payments, promotions, and gift cards > 10.1 Accepted payment methods | 5.10 | -0.188 |
| 7 | 14. Frequently asked questions > Q4. Can I cancel an order after it has shipped? | 4.81 | 0.233 |
| 8 | 9. Refund policy > 9.2 Refund timelines | 4.80 | 0.393 |

## Step 3: reciprocal rank fusion

RRF = 1/(60 + vector rank) + 1/(60 + keyword rank); a list the chunk is missing from adds 0.

| Fused rank | Section | Vector rank | Keyword rank | RRF score | Kept? |
|---|---|---|---|---|---|
| 1 | 14. Frequently asked questions > Q8. How long does a refund take? | 2 | 1 | 1/62 + 1/61 = 0.0325 | yes |
| 2 | 9. Refund policy > 9.2 Refund timelines | 3 | 8 | 1/63 + 1/68 = 0.0306 | yes |
| 3 | 9. Refund policy > 9.1 When a refund is issued | 8 | 4 | 1/68 + 1/64 = 0.0303 | yes |
| 4 | 7. Cancellation policy > 7.4 Cancellation of prepaid orders | 1 | – | 1/61 = 0.0164 | yes |
| 5 | 14. Frequently asked questions > Q2. How long does standard delivery take? | – | 2 | 1/62 = 0.0161 | no (vector -0.03 < 0.1) |
| 6 | 9. Refund policy > 9.5 Partial refunds | – | 3 | 1/63 = 0.0159 | yes |
| 7 | 10. Payments, promotions, and gift cards > 10.2 Payment deducted but order not confirmed | 4 | – | 1/64 = 0.0156 | yes |
| 8 | 9. Refund policy > 9.6 Refund to a different payment method | 5 | – | 1/65 = 0.0154 | yes |
| 9 | 7. Cancellation policy > 7.3 Cancellation of Cash on Delivery orders | – | 5 | 1/65 = 0.0154 | yes |
| 10 | 14. Frequently asked questions > Q17. Can I get a refund to a different bank account? | 6 | – | 1/66 = 0.0152 | yes |
| 11 | 10. Payments, promotions, and gift cards > 10.1 Accepted payment methods | – | 6 | 1/66 = 0.0152 | no (vector -0.19 < 0.1) |
| 12 | 7. Cancellation policy > 7.2 Cancellation after shipment | 7 | – | 1/67 = 0.0149 | yes |
| 13 | 14. Frequently asked questions > Q4. Can I cancel an order after it has shipped? | – | 7 | 1/67 = 0.0149 | yes |

## Step 4: no reranker (fused order kept)

| Rank | Section | Rerank score | Fused rank | Sent to LLM |
|---|---|---|---|---|
| 1 | 14. Frequently asked questions > Q8. How long does a refund take? | – | 1 | ✅ |
| 2 | 9. Refund policy > 9.2 Refund timelines | – | 2 | ✅ |
| 3 | 9. Refund policy > 9.1 When a refund is issued | – | 3 | ✅ |
| 4 | 7. Cancellation policy > 7.4 Cancellation of prepaid orders | – | 4 | ✅ |
| 5 | 9. Refund policy > 9.5 Partial refunds | – | 6 | ✅ |
| 6 | 10. Payments, promotions, and gift cards > 10.2 Payment deducted but order not confirmed | – | 7 |  |
| 7 | 9. Refund policy > 9.6 Refund to a different payment method | – | 8 |  |
| 8 | 7. Cancellation policy > 7.3 Cancellation of Cash on Delivery orders | – | 9 |  |
| 9 | 14. Frequently asked questions > Q17. Can I get a refund to a different bank account? | – | 10 |  |
| 10 | 7. Cancellation policy > 7.2 Cancellation after shipment | – | 12 |  |
| 11 | 14. Frequently asked questions > Q4. Can I cancel an order after it has shipped? | – | 13 |  |

## Step 5: final context for the LLM

**[Source 1: 14. Frequently asked questions > Q8. How long does a refund take?]**  
A refund to the original online payment method generally takes 5--7 business days after approval. Bank processing may take additional time.

**[Source 2: 9. Refund policy > 9.2 Refund timelines]**  
Refund destination               Typical processing time -------------------------------- ------------------------------------------ Original online payment method   5--7 business days after approval Bank transfer, wher…

**[Source 3: 9. Refund policy > 9.1 When a refund is issued]**  
A refund may be applicable after:   -   An eligible prepaid order is successfully cancelled. -   An eligible return is approved. -   A damaged or incorrect product claim is approved for refund. -   A payment investigati…

**[Source 4: 7. Cancellation policy > 7.4 Cancellation of prepaid orders]**  
For an approved prepaid cancellation:   -   ShopEase initiates the eligible refund after cancellation is confirmed. -   The usual refund timeline is 5--7 business days. -   The actual credit date depends on the payment …

**[Source 5: 9. Refund policy > 9.5 Partial refunds]**  
A partial refund may be applicable when only part of an order is cancelled, returned, or approved for adjustment.   The amount depends on the eligible item value, discounts, shipping charges, and applicable order adjust…


## What hybrid search changed here

- **Vector search alone** would have sent: 7.4 Cancellation of prepaid orders, Q8, 9.2 Refund timelines, 10.2 Payment deducted but order not confirmed, 9.6 Refund to a different payment method.
- **BM25** ranked "9.1 When a refund is issued" 4th because it matches *refund*, *cancelled* and *order*. Vector search had it 8th. Fusion moved it up to 3rd.
- Chunks that **both** searches found (Q8, 9.2, 9.1) rise to the top, because they get two RRF terms instead of one.
- "Q2. How long does standard delivery take?" was BM25's 2nd match, only because it shares the words *how long* and *take*. Its vector score is −0.03, below the 0.10 floor for keyword-only matches, so it was dropped. This floor keeps word-overlap false positives out of the answer.
- 10.2 (payment deducted) slipped from vector rank 4 to outside the final 5. It only matched on meaning, and it's about failed payments, not cancellations.
- With the reranker on, the cross-encoder reads the question and each of the 11 kept chunks together and reorders them. 9.5 Partial refunds is the weakest of the final 5, so it's the most likely to be replaced.
