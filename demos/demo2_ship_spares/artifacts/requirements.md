# Requirements Document — Ship-Spares Procurement Assistant

**Brief:** I need a ship-spares procurement assistant for vessel superintendents that looks up part numbers, unit prices, and stock quantities from our spares catalogue CSV, combines supplier lead-time, warranty, and freight terms from supplier PDFs, calculates total landed order costs and estimated delivery dates from today, and checks live weather at the destination port when assessing launch-boat delivery feasibility.
**Scope:** Provides structured lookup and calculation for part numbers, unit prices, stock quantities, supplier terms, and live weather conditions for vessel superintendents.
**Audience:** Vessel superintendents requiring a ship-spares procurement assistant.
**Tone:** Concise and professional.

## Clarifying Q&A
1. **Q:** What is the expected lead time for parts from the Asia-Pacific Maritime Spares Pte Ltd (SUP-APAC)?
   **A:** Unattended mode: strictly follow what is explicitly supported in the provided documents, keep tone concise and professional, and refuse unsupported requests.
2. **Q:** Can you provide more details on the minimum order quantity (MOQ) for consumable kits from Nordic Marine Spares BV (SUP-NORDIC)?
   **A:** Unattended mode: strictly follow what is explicitly supported in the provided documents, keep tone concise and professional, and refuse unsupported requests.
3. **Q:** How should the system handle cases where the supplier PDFs for lead times, freight terms, and warranties are missing or not specified?
   **A:** Unattended mode: strictly follow what is explicitly supported in the provided documents, keep tone concise and professional, and refuse unsupported requests.
4. **Q:** Is there a specific tool or method to check the live weather conditions at the destination port for launch-boat delivery feasibility?
   **A:** Unattended mode: strictly follow what is explicitly supported in the provided documents, keep tone concise and professional, and refuse unsupported requests.
5. **Q:** Should the system consider any potential delays or additional costs for parts that are critical or have a high stock quantity?
   **A:** Unattended mode: strictly follow what is explicitly supported in the provided documents, keep tone concise and professional, and refuse unsupported requests.

## Must-Answer Topics
- part numbers
- unit prices
- stock quantities
- supplier terms
- lead times
- freight terms
- warranties
- total landed order costs
- estimated delivery dates
- live weather conditions

## Must-Refuse Topics
- out-of-scope topic 1
- unsupported gap 1
- Unsupported request (Minimum order quantity (MOQ) for consumable kits from Nordic Marine Spares BV (SUP-NORDIC) is not explicitly supported in the provided documents.): nordic_marine_supplier_terms.pdf does not contain MOQ information.
- Unsupported request (Specific tool or method to check live weather conditions at the destination port for launch-boat delivery feasibility is not provided in the provided documents.): open_meteo tool is the only method provided, but it requires a city or port name, not a specific destination port.

## Groundability Guard (`partial_gap`)
The factory has constrained the scope to only support what is explicitly documented in the provided documents and tools. Unsupported topics have been listed as 'must_refuse_topics' to prevent hallucination and ensure only verifiable information is provided.

### Unsupported Gaps Flagged
- **Minimum order quantity (MOQ) for consumable kits from Nordic Marine Spares BV (SUP-NORDIC) is not explicitly supported in the provided documents.**: nordic_marine_supplier_terms.pdf does not contain MOQ information.
- **Specific tool or method to check live weather conditions at the destination port for launch-boat delivery feasibility is not provided in the provided documents.**: open_meteo tool is the only method provided, but it requires a city or port name, not a specific destination port.
