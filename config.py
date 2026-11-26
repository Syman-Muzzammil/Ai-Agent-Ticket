from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "support_tickets_100.csv"
ARTIFACTS_DIR = BASE_DIR / "artifacts"
MODEL_PATH = ARTIFACTS_DIR / "ticket_classifier.joblib"

CATEGORIES = [
    "billing_payments",
    "order_tracking",
    "returns_refunds",
    "account_access",
    "product_inquiries",
    "damaged_defective",
    "order_modification",
    "website_app_bugs",
    "loyalty_rewards",
    "policy_general",
]

CATEGORY_DESCRIPTIONS = {
    "billing_payments": "Charges, invoices, payment failures, billing details and payment methods.",
    "order_tracking": "Shipment status, tracking numbers, delivery dates and delayed packages.",
    "returns_refunds": "Returns, exchanges, refund requests and refund status.",
    "account_access": "Login problems, passwords, locked accounts and account settings.",
    "product_inquiries": "Product features, specifications, availability and compatibility.",
    "damaged_defective": "Items that arrived damaged, broken, defective or with missing parts.",
    "order_modification": "Changing, cancelling or editing an order.",
    "website_app_bugs": "Website errors, app crashes, checkout bugs and technical failures.",
    "loyalty_rewards": "Reward points, loyalty balances, coupons and membership benefits.",
    "policy_general": "General questions about store policies, shipping rules and terms.",
}
