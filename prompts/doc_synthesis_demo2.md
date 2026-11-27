# Demo 2 Document Synthesis Prompts (Ship-Spares Procurement Corpus)

These synthesis prompts were used to design the CSV + 2 supplier PDFs for Demo 2 (`demos/demo2_ship_spares/docs/`):

1. `spares_catalogue.csv`
   - Prompt: "Create a structured 18-row marine spares inventory CSV with columns `part_id`, `part_name`, `system`, `supplier_code`, `unit_price_usd`, `stock_qty`, `warehouse_port`, `weight_kg`, `hazmat`, `criticality` spanning two suppliers (`SUP-NORDIC`, `SUP-APAC`)."
2. `nordic_marine_supplier_terms.pdf`
   - Prompt: "Draft supplier commercial terms for `SUP-NORDIC` (Rotterdam hub) detailing standard dispatch lead time, air freight per-kg and minimum charge, MOQ rules for gaskets/seals, bulk order discount threshold, OEM warranty period, and payment terms."
3. `asia_pacific_spares_guide.pdf`
   - Prompt: "Draft port dispatch & customs guide for `SUP-APAC` (Singapore hub) detailing standard dispatch lead time, launch-boat anchorage delivery fee and weather safety thresholds (wind speed and precipitation limits), customs handling fee, critical-part extended warranty, and HAZMAT prior clearance window."
