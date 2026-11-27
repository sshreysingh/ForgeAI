"""Generate realistic PDF and CSV corpora for Demo 1 (HR) and Demo 2 (Ship-Spares)."""

from __future__ import annotations

import csv
from pathlib import Path

from reportlab.lib.pagesizes import letter
from reportlab.lib.units import inch
from reportlab.pdfgen import canvas


def write_pdf(path: Path, title: str, sections: list[tuple[str, list[str]]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    c = canvas.Canvas(str(path), pagesize=letter)
    width, height = letter
    y = height - 0.85 * inch

    c.setFont("Helvetica-Bold", 15)
    c.drawString(0.75 * inch, y, title)
    y -= 26

    for heading, paragraphs in sections:
        if y < 1.3 * inch:
            c.showPage()
            y = height - 0.85 * inch
        c.setFont("Helvetica-Bold", 11.5)
        c.drawString(0.75 * inch, y, heading)
        y -= 16
        c.setFont("Helvetica", 10)
        for para in paragraphs:
            words = para.split()
            line = ""
            for w in words:
                cand = f"{line} {w}".strip()
                if len(cand) > 88:
                    if y < 0.9 * inch:
                        c.showPage()
                        y = height - 0.85 * inch
                        c.setFont("Helvetica", 10)
                    c.drawString(0.75 * inch, y, line)
                    y -= 14
                    line = w
                else:
                    line = cand
            if line:
                if y < 0.9 * inch:
                    c.showPage()
                    y = height - 0.85 * inch
                    c.setFont("Helvetica", 10)
                c.drawString(0.75 * inch, y, line)
                y -= 14
            y -= 6
        y -= 8

    c.save()


def build_demo1_hr(base: Path) -> None:
    demo_dir = base / "demo1_hr_policy"
    docs_dir = demo_dir / "docs"
    docs_dir.mkdir(parents=True, exist_ok=True)

    (demo_dir / "brief.txt").write_text(
        "I need an assistant that answers HR policy questions for our shore staff — including leave entitlements, "
        "hybrid and remote work eligibility, business travel expense limits, and annual performance bonus tiers — "
        "strictly based on our official HR handbook PDFs.",
        encoding="utf-8",
    )

    write_pdf(
        docs_dir / "shore_leave_policy.pdf",
        "OceanLine Maritime — Shore Staff Leave & Attendance Policy (Doc ID: HR-LV-2026)",
        [
            (
                "1. Scope and Eligibility",
                [
                    "This policy applies to all full-time shore-based corporate, operations, and technical superintendent staff.",
                    "Sea-going crew members are governed separately under the Maritime Crew Collective Agreement and are excluded from this handbook.",
                ],
            ),
            (
                "2. Annual Paid Leave",
                [
                    "Confirmed shore employees receive 22 working days of paid annual leave per calendar year, accrued monthly at 1.83 days per month.",
                    "During the initial 90-day probationary period, employees accrue leave but may only take annual leave after completing 60 days of service unless approved by their Department Head.",
                    "Up to 5 unused annual leave days may be carried forward into the next calendar year and must be utilized by March 31, after which carried-forward days expire.",
                ],
            ),
            (
                "3. Sick Leave and Medical Certificates",
                [
                    "Shore staff are entitled to 12 days of paid sick leave per calendar year.",
                    "Absences of 1 or 2 consecutive working days may be self-certified in the HR portal.",
                    "Any sick leave lasting 3 or more consecutive working days requires a licensed physician's medical certificate submitted within 48 hours of returning to work.",
                ],
            ),
            (
                "4. Parental, Bereavement, and Notice Periods",
                [
                    "Primary caregivers receive 16 weeks of paid parental leave; secondary caregivers receive 4 weeks of paid parental leave within 6 months of birth or adoption.",
                    "Paid bereavement leave is 5 working days for an immediate family member (spouse, child, parent, sibling).",
                    "Resignation notice period is 30 calendar days during probation and 60 calendar days for confirmed employees.",
                ],
            ),
        ],
    )

    write_pdf(
        docs_dir / "hybrid_and_workplace_policy.pdf",
        "OceanLine Maritime — Shore Staff Hybrid & Remote Work Policy (Doc ID: HR-HW-2026)",
        [
            (
                "1. Hybrid Schedule and Anchor Days",
                [
                    "Confirmed shore staff who have completed their 90-day probation are eligible for a hybrid schedule of up to 2 work-from-home (WFH) days per week.",
                    "Tuesdays and Thursdays are mandatory in-office anchor collaboration days for all shore teams unless on approved business travel or leave.",
                    "Probationary employees must work on-site 5 days per week during their first 90 days for onboarding and mentorship.",
                ],
            ),
            (
                "2. Core Working Hours and Availability",
                [
                    "Standard shore office working hours are 40 hours per week, Monday to Friday.",
                    "Core collaboration hours are 10:00 to 16:00 local office time, during which all remote and in-office staff must be reachable on Microsoft Teams and email.",
                ],
            ),
            (
                "3. Home-Office Stipend and Security",
                [
                    "Confirmed hybrid staff may claim a one-time ergonomic home-office equipment stipend of USD 400 (for monitor, chair, or keyboard) with itemized receipts.",
                    "All remote work must be conducted on company-managed laptops over the corporate VPN; public Wi-Fi without VPN is strictly prohibited when accessing crew or vessel records.",
                ],
            ),
        ],
    )

    write_pdf(
        docs_dir / "business_travel_and_expenses.pdf",
        "OceanLine Maritime — Shore Business Travel & Expense Policy (Doc ID: HR-TR-2026)",
        [
            (
                "1. Flight Booking Rules",
                [
                    "Shore staff must book Economy Class for all flights with a scheduled leg duration under 6 hours.",
                    "Flights of 6 hours or longer qualify for Premium Economy, subject to prior written approval from a Vice President.",
                    "Business Class is restricted to C-suite executives or medical exemptions approved by HR.",
                ],
            ),
            (
                "2. Accommodation and Meal Per Diem Caps",
                [
                    "Hotel accommodation is capped at USD 180 per night (including taxes) in Tier-1 maritime hubs (Singapore, Rotterdam, London, Tokyo, New York) and USD 130 per night in all other cities.",
                    "Daily meal per diem is USD 65 per day for domestic travel and USD 85 per day for international travel; itemized meal receipts are required for claims exceeding USD 30 per single meal.",
                ],
            ),
            (
                "3. Claim Deadlines and Non-Reimbursable Items",
                [
                    "Expense claims with digital receipts must be submitted within 14 calendar days of travel return; late claims beyond 30 days require CFO sign-off.",
                    "Alcoholic beverages, minibar snacks, personal laundry on trips under 4 nights, and traffic fines are strictly non-reimbursable.",
                ],
            ),
        ],
    )


def build_demo2_spares(base: Path) -> None:
    demo_dir = base / "demo2_ship_spares"
    docs_dir = demo_dir / "docs"
    docs_dir.mkdir(parents=True, exist_ok=True)

    (demo_dir / "brief.txt").write_text(
        "I need a ship-spares procurement assistant for vessel superintendents that looks up part numbers, "
        "unit prices, and stock quantities from our spares catalogue CSV, combines supplier lead-time, warranty, "
        "and freight terms from supplier PDFs, calculates total landed order costs and estimated delivery dates from today, "
        "and checks live weather at the destination port when assessing launch-boat delivery feasibility.",
        encoding="utf-8",
    )

    rows = [
        ["part_id", "part_name", "system", "supplier_code", "unit_price_usd", "stock_qty", "warehouse_port", "weight_kg", "hazmat", "criticality"],
        ["SP-101", "Main Engine Fuel Injector Valve", "Propulsion", "SUP-NORDIC", "640.00", "8", "Rotterdam", "4.5", "No", "Critical"],
        ["SP-102", "Turbocharger Bearing Gasket Kit", "Propulsion", "SUP-NORDIC", "145.00", "24", "Rotterdam", "1.2", "No", "Standard"],
        ["SP-103", "Cylinder Liner O-Ring Set", "Propulsion", "SUP-NORDIC", "95.00", "40", "Rotterdam", "0.8", "No", "Standard"],
        ["SP-104", "Auxiliary Generator Voltage Regulator", "Electrical", "SUP-NORDIC", "820.00", "5", "Rotterdam", "2.4", "No", "Critical"],
        ["SP-105", "Heavy Fuel Purifier Bowl Disc Stack", "Fuel System", "SUP-NORDIC", "1150.00", "3", "Rotterdam", "14.0", "No", "Critical"],
        ["SP-106", "Bilge Pump Mechanical Seal Kit", "Hull & Bilge", "SUP-APAC", "180.00", "18", "Singapore", "1.5", "No", "Standard"],
        ["SP-107", "Fresh Water Generator Titanium Plate", "Auxiliary", "SUP-APAC", "390.00", "14", "Singapore", "3.2", "No", "Standard"],
        ["SP-108", "X-Band Radar Magnetron Assembly", "Navigation", "SUP-APAC", "1450.00", "4", "Singapore", "3.8", "No", "Critical"],
        ["SP-109", "Liferaft Hydrostatic Release Unit", "Safety", "SUP-APAC", "210.00", "22", "Singapore", "0.9", "No", "Critical"],
        ["SP-110", "CO2 Fire Suppression Pilot Cylinder", "Safety", "SUP-APAC", "530.00", "6", "Singapore", "11.5", "Yes", "Critical"],
        ["SP-111", "Hydraulic Steering Gear Solenoid Valve", "Steering", "SUP-NORDIC", "475.00", "9", "Rotterdam", "2.9", "No", "Critical"],
        ["SP-112", "Refrigeration Compressor Shaft Seal", "HVAC", "SUP-APAC", "125.00", "16", "Singapore", "0.7", "No", "Standard"],
        ["SP-113", "Exhaust Gas Economizer Soot Blower Nozzle", "Boiler", "SUP-NORDIC", "310.00", "11", "Rotterdam", "2.1", "No", "Standard"],
        ["SP-114", "Oily Water Separator 15ppm Sensor Cell", "Environmental", "SUP-APAC", "690.00", "7", "Singapore", "1.8", "No", "Critical"],
        ["SP-115", "Ballast Pump Impeller Bronze", "Ballast", "SUP-NORDIC", "980.00", "4", "Rotterdam", "18.5", "No", "Critical"],
        ["SP-116", "Emergency Fire Pump Priming Diaphragm", "Safety", "SUP-APAC", "160.00", "15", "Singapore", "1.1", "No", "Standard"],
        ["SP-117", "Main Switchboard UVR Relay Module", "Electrical", "SUP-NORDIC", "410.00", "6", "Rotterdam", "1.3", "No", "Critical"],
        ["SP-118", "Lithium Battery Pack for SART Beacon", "Safety", "SUP-APAC", "240.00", "10", "Singapore", "0.6", "Yes", "Critical"],
    ]
    with (docs_dir / "spares_catalogue.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerows(rows)

    write_pdf(
        docs_dir / "nordic_marine_supplier_terms.pdf",
        "Nordic Marine Spares BV (SUP-NORDIC) — Commercial & Freight Terms",
        [
            (
                "1. Hub, Lead Time, and Minimum Order Quantity",
                [
                    "All SUP-NORDIC orders ship from our Rotterdam consolidation warehouse with a standard dispatch lead time of 7 calendar days from order confirmation.",
                    "Consumable kits (gaskets, O-rings, and nozzles under USD 350 unit price) have a Minimum Order Quantity (MOQ) of 2 units per line item.",
                ],
            ),
            (
                "2. Air Freight and Bulk Discount Structure",
                [
                    "Air freight is billed at USD 14.50 per kilogram of total order weight, subject to a flat minimum air freight fee of USD 180 per shipment.",
                    "Orders with a parts subtotal of USD 2,000 or more (before freight) qualify for an automatic 5% bulk parts discount.",
                ],
            ),
            (
                "3. Warranty and Payment Terms",
                [
                    "SUP-NORDIC provides a 12-month OEM replacement warranty from vessel installation date on all supplied spares.",
                    "Standard invoice settlement is Net 30 days in USD.",
                ],
            ),
        ],
    )

    write_pdf(
        docs_dir / "asia_pacific_spares_guide.pdf",
        "Asia-Pacific Maritime Spares Pte Ltd (SUP-APAC) — Port Dispatch & Launch Guide",
        [
            (
                "1. Hub Lead Time and Customs Handling",
                [
                    "All SUP-APAC parts dispatch from the Singapore warehouse within 4 calendar days for non-HAZMAT items.",
                    "Every international or anchorage shipment incurs a mandatory customs & documentation handling fee of USD 95 per order.",
                    "HAZMAT-flagged items (hazmat=Yes, such as pressurized cylinders or lithium batteries) require an additional 2 calendar days (48 hours) for port dangerous-goods clearance, making total lead time 6 calendar days.",
                ],
            ),
            (
                "2. Launch-Boat Anchorage Delivery & Weather Limits",
                [
                    "Express launch-boat delivery to vessels at anchorage costs a flat USD 220 per trip (in addition to the USD 95 customs handling fee when applicable).",
                    "Launch-boat delivery is ONLY feasible when forecast wind speed at the destination port is below 30 km/h and daily precipitation is below 10 mm. If wind speed is 30 km/h or higher, or precipitation is 10 mm or more, launch delivery must be marked Weather-Hold.",
                ],
            ),
            (
                "3. Warranty Coverage",
                [
                    "SUP-APAC provides an extended 18-month warranty on parts marked Critical criticality and a 12-month warranty on Standard parts.",
                ],
            ),
        ],
    )


if __name__ == "__main__":
    demos_root = Path(__file__).resolve().parent.parent / "demos"
    build_demo1_hr(demos_root)
    build_demo2_spares(demos_root)
    print("Generated Demo 1 and Demo 2 documents successfully in", demos_root)
