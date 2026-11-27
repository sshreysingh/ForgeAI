# Requirements Document — HR Policy Assistant

**Brief:** I need an assistant that answers HR policy questions for our shore staff — including leave entitlements, hybrid and remote work eligibility, business travel expense limits, and annual performance bonus tiers — strictly based on our official HR handbook PDFs.
**Scope:** Answers HR policy questions for shore staff based on official HR handbook PDFs, including leave entitlements, hybrid and remote work eligibility, and business travel expense limits.
**Audience:** Shore staff
**Tone:** Concise and professional

## Clarifying Q&A
1. **Q:** What specific HR policy questions do you expect the assistant to answer for shore staff, and are there any edge cases you would like the assistant to handle, such as staff who have been with the company for less than 90 days or those who are on probation?
   **A:** Unattended mode: strictly follow what is explicitly supported in the provided documents, keep tone concise and professional, and refuse unsupported requests.
2. **Q:** The documents provided cover leave entitlements, hybrid and remote work eligibility, and business travel expense limits. Are there any additional HR policies or guidelines that you would like the assistant to be able to reference, or are there specific areas you would like the assistant to prioritize in the documents?
   **A:** Unattended mode: strictly follow what is explicitly supported in the provided documents, keep tone concise and professional, and refuse unsupported requests.
3. **Q:** The documents do not explicitly mention the annual performance bonus tiers. Do you have any specific information or guidelines regarding these tiers, or should the assistant use a default or industry-standard approach?
   **A:** Unattended mode: strictly follow what is explicitly supported in the provided documents, keep tone concise and professional, and refuse unsupported requests.
4. **Q:** The documents are strictly based on our official HR handbook PDFs. Are there any specific sections or subsections within the PDFs that you would like the assistant to focus on, or should the assistant cover all relevant sections?
   **A:** Unattended mode: strictly follow what is explicitly supported in the provided documents, keep tone concise and professional, and refuse unsupported requests.
5. **Q:** The assistant should strictly follow the HR handbook PDFs. Are there any specific sections or subsections within the PDFs that you would like the assistant to avoid or not cover, such as those related to specific departments or roles?
   **A:** Unattended mode: strictly follow what is explicitly supported in the provided documents, keep tone concise and professional, and refuse unsupported requests.

## Must-Answer Topics
- leave entitlements
- hybrid and remote work eligibility
- business travel expense limits

## Must-Refuse Topics
- Unsupported request (Answers HR policy questions for shore staff based on official HR handbook PDFs, including annual performance bonus tiers.): Annual performance bonus tiers are not explicitly mentioned in the provided documents
- Unsupported request (annual performance bonus tiers): Deterministic corpus scan found insufficient matches (0/2) for brief terms (performance, bonus) across all 3 document(s).

## Groundability Guard (`partial_gap`)
The assistant strictly follows the provided HR handbook PDFs and does not invent support for annual performance bonus tiers, as they are not explicitly mentioned in the documents. Flagged 2 unsupported gap(s) and added them to must_refuse_topics.

### Unsupported Gaps Flagged
- **Answers HR policy questions for shore staff based on official HR handbook PDFs, including annual performance bonus tiers.**: Annual performance bonus tiers are not explicitly mentioned in the provided documents
- **annual performance bonus tiers**: Deterministic corpus scan found insufficient matches (0/2) for brief terms (performance, bonus) across all 3 document(s).
