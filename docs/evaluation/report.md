# ShopEase Ragas evaluation

2026-12-25 16:17. Chatbot model `openai/gpt-oss-20b`, judge `openai/gpt-oss-120b`, options hybrid, rerank, multi_query, context_headers.

| Metric | Average | Lowest | Scored | What it measures |
|---|---|---|---|---|
| faithfulness | 0.90 | 0.67 | 19/20 | Share of the answer's claims that the retrieved sections support |
| answer_relevancy | 0.69 | 0.00 | 20/20 | How directly the answer addresses the question |
| context_recall | 0.93 | 0.00 | 20/20 | Share of the reference answer found in the retrieved sections |
| id_context_recall | 0.85 | 0.00 | 20/20 | Share of needed facts whose section was retrieved (no LLM) |
| id_context_precision | 0.47 | 0.00 | 20/20 | Share of the retrieved sections that are relevant (no LLM) |
| mrr | 0.81 | 0.00 | 20/20 | 1 / rank of the first needed section (no LLM, not a Ragas metric) |

Out-of-scope questions turned down: 4 of 4. Answerable questions wrongly turned down: 1 (wrong-colour).

## All questions, weakest first

| Question | faithfulness | answer_relevancy | context_recall | id_context_recall | id_context_precision | mrr |
|---|---|---|---|---|---|---|
| I ordered black shoes and got brown ones | - | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| then how will i get my money back | 0.73 | 0.74 | 0.67 | 0.00 | 0.20 | 0.00 |
| Support is not solving my complaint. How do I escalate it and when will they reply? | 0.83 | 0.39 | 1.00 | 1.00 | 0.60 | 0.25 |
| how do i see where my package is right now? | 0.88 | 0.50 | 1.00 | 0.00 | 0.20 | 0.00 |
| How fast is express delivery and does it cost extra? | 0.67 | 0.79 | 1.00 | 1.00 | 0.20 | 1.00 |
| I cancelled a COD order before it shipped. Do I get any refund? | 0.75 | 0.73 | 1.00 | 1.00 | 0.20 | 1.00 |
| My tracking hasn't moved for two days, what now? | 0.88 | 0.62 | 1.00 | 1.00 | 0.60 | 1.00 |
| My headphones stopped working after 3 weeks. Can I still return them, or is it a warranty thing? | 0.67 | 0.83 | 1.00 | 1.00 | 1.00 | 1.00 |
| Money got debited but there is no order in the app | 1.00 | 0.50 | 1.00 | 1.00 | 0.60 | 1.00 |
| The bank account I paid from is closed. Where will my refund go? | 1.00 | 0.61 | 1.00 | 1.00 | 0.40 | 1.00 |
| Someone from support is asking for my OTP and CVV, should I give it? | 1.00 | 0.65 | 1.00 | 1.00 | 0.80 | 1.00 |
| My mixer arrived with a cracked jar. What do I need to send you and by when? | 0.90 | 0.76 | 1.00 | 1.00 | 0.40 | 1.00 |
| App says delivered but I never got the parcel | 0.88 | 0.80 | 1.00 | 1.00 | 0.40 | 1.00 |
| I typed the wrong address, can it be corrected after the order has shipped? | 1.00 | 0.69 | 1.00 | 1.00 | 0.80 | 1.00 |
| Is a refund to store credit quicker than to my bank? | 1.00 | 0.74 | 1.00 | 1.00 | 0.60 | 1.00 |
| If I order today, roughly how many days until it arrives with normal shipping? | 1.00 | 0.82 | 1.00 | 1.00 | 0.40 | 1.00 |
| and if they reject it? | 1.00 | 0.88 | 1.00 | 1.00 | 0.40 | 1.00 |
| what about electronics? | 1.00 | 0.90 | 1.00 | 1.00 | 0.80 | 1.00 |
| How long will my refund take if I paid by UPI and cancelled the order? | 1.00 | 0.91 | 1.00 | 1.00 | 0.40 | 1.00 |
| Which items can't be returned if I just change my mind? | 1.00 | 0.95 | 1.00 | 1.00 | 0.40 | 1.00 |

## Answers to read first

### I ordered black shoes and got brown ones

> I’m sorry you received the wrong color. I don’t have verified information on this issue, but you can reach our support team at support@shopease.example or call +91‑80000‑12345 (Mon‑Sat, 9 AM‑6 PM IST) for help.

**Reference:** Report the wrong item within 48 hours of delivery with the order ID and photographs of the received product and its packaging. Keep the product and packaging until support gives instructions. The case may qualify for a replacement or refund after verification.

**Retrieved:** nothing

### then how will i get my money back

> If the item has already shipped, you can’t cancel the order, but you can still get your money back by returning the product (if it’s eligible).
> 
> **How to get a refund after shipment**
> 
> 1. **Sign in** to ShopEase and open **My Orders**.  
> 2. Find the delivered order and click **Return or Replace** (if the option is available).  
> 3. Choose a reason, add any required photos, and submit the request.  
> 4. Follow the pickup or shipping instructions that ShopEase sends you.  
> 5. Once the return is received and approved, the refund will be processed back to the **original payment method**.  
>    - If you no longer have that payment method, contact support for assistance.
> 
> Refunds usually take a few business days after the return is approved. If you need help, you can email support@shopease.example or call +91‑80000‑12345 (Mon‑Sat, 9 AM‑6 PM IST).

**Reference:** Refuse delivery where permitted, or request a return after delivery if the product is eligible. Refusing delivery does not guarantee an immediate refund, because the returned shipment may need to be received first. Once a return is approved, a refund to the original payment method typically takes 5 to 7 business days.

**Retrieved:** 10.2 8.4 Q17 13.4 1.3

### Support is not solving my complaint. How do I escalate it and when will they reply?

> I’m sorry to hear that your issue hasn’t been resolved yet.  
> Here’s how you can formally raise a grievance and what to expect:
> 
> 1. **Send an email to the grievance team**  
>    - **Address:** `grievance@shopease.example`  
>    - **Include**:  
>      - Your name  
>      - Order ID (if applicable)  
>      - Your registered contact information  
>      - A clear description of the problem  
>      - Any previous support reference numbers  
>      - Any supporting documents (photos, screenshots, etc.)
> 
> 2. **Response time**  
>    - The grievance team aims to reply within **2 business days**.
> 
> 3. **If you need quicker help**  
>    - Email the general support team at `support@shopease.example`.  
>    - Or call the support line: **+91‑80000‑12345** (Monday‑Saturday, 9 AM‑6 PM IST).
> 
> Please let me know if you need help drafting the email or have any other questions.

**Reference:** Write to grievance@shopease.example with your name, order ID if applicable, registered contact information, a description of the problem, any previous support reference and supporting documents. The target for an initial grievance response is within 2 business days.

**Retrieved:** 13.1 13.2 13.4 13.3 15.5

### how do i see where my package is right now?

> I can’t look up the live status for you, but here’s how you can check it yourself:
> 
> 1. Open the ShopEase app or website and go to **My Orders**.  
> 2. Select the order you’re interested in.  
> 3. Tap **Track Order** – this will show the latest tracking event and any updates from the delivery partner.  
> 
> If the tracking information hasn’t changed for 48 hours, you can:
> 
> * Double‑check the latest event to see if it shows “Delivered.”  
> * If it still looks missing, contact ShopEase support with your order ID.  
> 
> You can reach support by email at **support@shopease.example** or call **+91‑80000‑12345** (Mon‑Sat, 9 AM‑6 PM IST). They’ll investigate the delivery record for you.

**Reference:** Sign in to ShopEase, open My Orders, select the order and choose Track Order. It shows the latest tracking event and the estimated delivery date. If a tracking number is available, you can also use the delivery partner's tracking service.

**Retrieved:** 8.8 6.7 6.5 Q12 15.7

### How fast is express delivery and does it cost extra?

> Express delivery usually arrives in **1–3 business days after the order is dispatched**.  
> It may come with an **extra charge** – you’ll see the cost (if any) at checkout.

**Reference:** Express delivery typically takes 1 to 3 business days after dispatch, and additional charges may apply. It is only offered for selected products and serviceable PIN codes, and availability is shown at checkout.

**Retrieved:** 6.3 6.2 Q2 6.6 10.4
