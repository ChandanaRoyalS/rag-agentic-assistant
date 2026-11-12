"""The fictional company the corpus describes: products, plans, regions and features.

Calderwick does not exist. Its domain uses the reserved ``.example`` top-level
domain and its phone numbers use the reserved 555-01xx range, so nothing here
can point at a real person or organization.
"""

from __future__ import annotations

from dataclasses import dataclass

COMPANY = "Calderwick"
DOMAIN = "calderwick.example"
HELP_URL = f"https://help.{DOMAIN}"
SUPPORT_EMAIL = f"support@{DOMAIN}"

PLANS: tuple[str, ...] = ("Starter", "Team", "Business", "Enterprise")
PLAN_MULTIPLIER: tuple[int, ...] = (1, 5, 20, 100)

#: Items over a plan limit after a downgrade stay read-only for this long.
DOWNGRADE_GRACE_DAYS = 30


@dataclass(frozen=True)
class Region:
    key: str
    name: str
    currency: str
    symbol: str
    tax: str
    data_region: str
    support_hours: str
    maintenance_window: str
    prices: tuple[int, int, int, int]  # per seat per month, by plan
    refund_days: int
    refund_processing_days: int
    old_refund_days: int
    old_refund_processing_days: int
    cancel_notice_days: int
    deletion_request_days: int
    breach_notice_hours: int
    invoice_terms_days: int
    late_fee_percent: str
    phone: str


REGIONS: tuple[Region, ...] = (
    Region(
        key="us",
        name="United States",
        currency="USD",
        symbol="$",
        tax="sales tax",
        data_region="us-east",
        support_hours="Monday to Friday, 08:00 to 20:00 Eastern Time",
        maintenance_window="Sundays, 02:00 to 04:00 Eastern Time",
        prices=(9, 19, 39, 79),
        refund_days=30,
        refund_processing_days=10,
        old_refund_days=14,
        old_refund_processing_days=15,
        cancel_notice_days=30,
        deletion_request_days=45,
        breach_notice_hours=72,
        invoice_terms_days=30,
        late_fee_percent="1.5%",
        phone="+1 (555) 010-0142",
    ),
    Region(
        key="eu",
        name="European Union",
        currency="EUR",
        symbol="€",
        tax="VAT",
        data_region="eu-central",
        support_hours="Monday to Friday, 08:00 to 18:00 Central European Time",
        maintenance_window="Sundays, 03:00 to 05:00 Central European Time",
        prices=(9, 18, 37, 75),
        refund_days=14,
        refund_processing_days=7,
        old_refund_days=14,
        old_refund_processing_days=15,
        cancel_notice_days=14,
        deletion_request_days=30,
        breach_notice_hours=72,
        invoice_terms_days=14,
        late_fee_percent="1.0%",
        phone="+1 (555) 010-0155",
    ),
    Region(
        key="uk",
        name="United Kingdom",
        currency="GBP",
        symbol="£",
        tax="VAT",
        data_region="uk-south",
        support_hours="Monday to Friday, 08:00 to 18:00 UK time",
        maintenance_window="Sundays, 02:00 to 04:00 UK time",
        prices=(8, 16, 33, 67),
        refund_days=14,
        refund_processing_days=7,
        old_refund_days=14,
        old_refund_processing_days=12,
        cancel_notice_days=14,
        deletion_request_days=30,
        breach_notice_hours=72,
        invoice_terms_days=14,
        late_fee_percent="1.0%",
        phone="+1 (555) 010-0167",
    ),
    Region(
        key="apac",
        name="Asia-Pacific region",
        currency="AUD",
        symbol="A$",
        tax="GST",
        data_region="ap-southeast",
        support_hours="Monday to Friday, 09:00 to 18:00 Australian Eastern Time",
        maintenance_window="Sundays, 01:00 to 03:00 Australian Eastern Time",
        prices=(14, 29, 59, 119),
        refund_days=21,
        refund_processing_days=10,
        old_refund_days=14,
        old_refund_processing_days=15,
        cancel_notice_days=30,
        deletion_request_days=40,
        breach_notice_hours=96,
        invoice_terms_days=30,
        late_fee_percent="1.5%",
        phone="+1 (555) 010-0178",
    ),
)


@dataclass(frozen=True)
class Feature:
    key: str
    plural: str
    singular: str
    path: str
    min_plan: int  # index into PLANS
    role: str
    base: int  # limit on the Starter multiplier; scaled by PLAN_MULTIPLIER
    fields: tuple[str, str, str]
    purpose: str

    @property
    def a(self) -> str:
        """The singular with its article: "a routing rule", "an alert"."""
        return f"{'an' if self.singular[0].lower() in 'aeiou' else 'a'} {self.singular}"

    def limit(self, plan: int) -> int | None:
        """Maximum number allowed on a plan, or None when the plan lacks the feature."""
        return None if plan < self.min_plan else self.base * PLAN_MULTIPLIER[plan]

    def limit_text(self, plan: int) -> str:
        value = self.limit(plan)
        return "Not available" if value is None else f"{value:,}"


@dataclass(frozen=True)
class Product:
    key: str
    name: str
    prefix: str  # error-code prefix
    tagline: str
    api_base_rpm: int  # API requests per minute on Starter
    features: tuple[Feature, ...]

    @property
    def full_name(self) -> str:
        return f"{COMPANY} {self.name}"


def _f(
    key: str,
    plural: str,
    singular: str,
    path: str,
    min_plan: int,
    role: str,
    base: int,
    fields: tuple[str, str, str],
    purpose: str,
) -> Feature:
    return Feature(key, plural, singular, path, min_plan, role, base, fields, purpose)


# fmt: off
PRODUCTS: tuple[Product, ...] = (
    Product(
        "desk",
        "Desk",
        "DSK",
        "a shared help desk for customer email and chat",
        60,
        (
            _f("canned-replies", "canned replies", "canned reply", "Settings > Desk > Canned replies", 0, "Agent", 20, ("Title", "Shortcut", "Reply text"), "save answers your team sends often and insert them with a shortcut"),
            _f("routing-rules", "routing rules", "routing rule", "Settings > Desk > Routing", 1, "Admin", 2, ("Rule name", "Conditions", "Assign to"), "send new tickets to the right queue automatically"),
            _f("sla-timers", "SLA timers", "SLA timer", "Settings > Desk > SLA", 2, "Admin", 1, ("Timer name", "Target time", "Business hours"), "track response and resolution targets on every ticket"),
            _f("shared-inboxes", "shared inboxes", "shared inbox", "Settings > Desk > Inboxes", 0, "Admin", 1, ("Inbox name", "Email address", "Members"), "let a group of agents answer mail sent to one address"),
            _f("surveys", "satisfaction surveys", "satisfaction survey", "Settings > Desk > Surveys", 1, "Admin", 1, ("Survey name", "Question", "Send delay"), "ask customers to rate a conversation after it is solved"),
            _f("ticket-tags", "ticket tags", "ticket tag", "Settings > Desk > Tags", 0, "Agent", 50, ("Tag name", "Color", "Description"), "label tickets so they can be filtered and reported on"),
            _f("macros", "macros", "macro", "Settings > Desk > Macros", 1, "Agent", 5, ("Macro name", "Actions", "Visibility"), "apply several ticket updates with one click"),
            _f("forwarding-addresses", "forwarding addresses", "forwarding address", "Settings > Desk > Email", 0, "Admin", 2, ("Address", "Display name", "Default inbox"), "receive mail from an address you already own"),
        ),
    ),
    Product(
        "flow",
        "Flow",
        "FLW",
        "workflow automation that connects your tools",
        30,
        (
            _f("recipes", "recipes", "recipe", "Flow > Recipes", 0, "Admin", 5, ("Recipe name", "Trigger", "Actions"), "run a series of actions whenever a trigger fires"),
            _f("schedules", "scheduled runs", "scheduled run", "Flow > Schedules", 1, "Admin", 4, ("Schedule name", "Frequency", "Time zone"), "start a recipe at fixed times instead of on an event"),
            _f("webhooks", "webhooks", "webhook", "Flow > Webhooks", 1, "Admin", 2, ("Endpoint URL", "Events", "Signing secret"), "notify another system when something happens in a recipe"),
            _f("connectors", "custom connectors", "custom connector", "Flow > Connectors", 2, "Admin", 1, ("Connector name", "Base URL", "Authentication"), "call an API that has no built-in integration"),
            _f("approvals", "approval steps", "approval step", "Flow > Approvals", 2, "Admin", 1, ("Step name", "Approvers", "Timeout"), "pause a recipe until a person approves the next action"),
            _f("variables", "environment variables", "environment variable", "Flow > Variables", 0, "Admin", 10, ("Name", "Value", "Scope"), "store values that several recipes share"),
            _f("branches", "branches", "branch", "Flow > Recipes > Branching", 1, "Admin", 1, ("Branch name", "Condition", "Fallback"), "follow different paths in a recipe depending on a condition"),
            _f("folders", "recipe folders", "recipe folder", "Flow > Folders", 0, "Admin", 3, ("Folder name", "Owner", "Access"), "group recipes and control who can edit them"),
        ),
    ),
    Product(
        "vault",
        "Vault",
        "VLT",
        "secure document storage and sharing",
        40,
        (
            _f("shared-folders", "shared folders", "shared folder", "Vault > Shared", 0, "Member", 5, ("Folder name", "Members", "Permission level"), "give a group ongoing access to the same files"),
            _f("share-links", "share links", "share link", "Vault > Links", 0, "Member", 10, ("File", "Expiry date", "Password"), "send a file to someone outside your workspace"),
            _f("retention-labels", "retention labels", "retention label", "Vault > Compliance > Retention", 2, "Admin", 1, ("Label name", "Retention period", "Action at end"), "keep or delete files on a schedule"),
            _f("legal-holds", "legal holds", "legal hold", "Vault > Compliance > Holds", 3, "Admin", 1, ("Hold name", "Custodians", "Scope"), "stop files from being changed or deleted during a legal matter"),
            _f("signatures", "signature requests", "signature request", "Vault > Signatures", 1, "Member", 4, ("Document", "Signers", "Due date"), "collect legally binding signatures on a document"),
            _f("templates", "file templates", "file template", "Vault > Templates", 0, "Member", 5, ("Template name", "Category", "Source file"), "start new documents from an approved layout"),
            _f("upload-rules", "upload rules", "upload rule", "Vault > Rules", 1, "Admin", 2, ("Rule name", "File types", "Destination"), "file incoming uploads into the right folder automatically"),
            _f("spaces", "spaces", "space", "Vault > Spaces", 0, "Admin", 2, ("Space name", "Owner", "Default access"), "separate files by team or project"),
        ),
    ),
    Product(
        "pay",
        "Pay",
        "PAY",
        "invoicing and payment collection",
        20,
        (
            _f("recurring-invoices", "recurring invoices", "recurring invoice", "Pay > Recurring", 0, "Billing admin", 10, ("Customer", "Frequency", "Start date"), "bill a customer the same amount on a schedule"),
            _f("reminders", "payment reminders", "payment reminder", "Pay > Reminders", 0, "Billing admin", 3, ("Reminder name", "Days after due date", "Message"), "nudge customers about unpaid invoices automatically"),
            _f("tax-profiles", "tax profiles", "tax profile", "Pay > Taxes", 1, "Billing admin", 1, ("Profile name", "Tax rate", "Region"), "apply the right tax to invoices for each region"),
            _f("ledgers", "currency ledgers", "currency ledger", "Pay > Currencies", 2, "Billing admin", 1, ("Currency", "Rounding rule", "Default bank account"), "invoice and reconcile in more than one currency"),
            _f("portals", "customer portals", "customer portal", "Pay > Portals", 1, "Admin", 1, ("Portal name", "Branding", "Allowed actions"), "let customers view and pay their invoices themselves"),
            _f("invoice-templates", "invoice templates", "invoice template", "Pay > Templates", 0, "Billing admin", 2, ("Template name", "Logo", "Footer text"), "control how invoices look"),
            _f("dunning-rules", "dunning rules", "dunning rule", "Pay > Dunning", 2, "Billing admin", 1, ("Rule name", "Retry schedule", "Final action"), "retry failed card payments on a schedule"),
            _f("payment-links", "payment links", "payment link", "Pay > Links", 0, "Billing admin", 10, ("Amount", "Description", "Expiry date"), "take a one-off payment without creating an invoice"),
        ),
    ),
    Product(
        "insights",
        "Insights",
        "INS",
        "dashboards and reporting across your workspace",
        50,
        (
            _f("dashboards", "dashboards", "dashboard", "Insights > Dashboards", 0, "Member", 3, ("Dashboard name", "Data source", "Layout"), "see key numbers on one page"),
            _f("reports", "scheduled reports", "scheduled report", "Insights > Reports", 1, "Member", 2, ("Report name", "Recipients", "Schedule"), "email a dashboard to people on a schedule"),
            _f("data-sources", "data sources", "data source", "Insights > Sources", 0, "Admin", 2, ("Source name", "Connection type", "Refresh interval"), "bring data from another system into Insights"),
            _f("metrics", "custom metrics", "custom metric", "Insights > Metrics", 1, "Admin", 5, ("Metric name", "Formula", "Format"), "define a calculation once and reuse it everywhere"),
            _f("alerts", "alerts", "alert", "Insights > Alerts", 1, "Member", 2, ("Alert name", "Threshold", "Notify"), "be told when a number crosses a threshold"),
            _f("exports", "export jobs", "export job", "Insights > Exports", 0, "Member", 5, ("Dataset", "File format", "Destination"), "download the data behind a chart"),
            _f("embeds", "embedded views", "embedded view", "Insights > Embeds", 2, "Admin", 1, ("View name", "Allowed domains", "Token lifetime"), "show a dashboard inside another application"),
            _f("segments", "segments", "segment", "Insights > Segments", 0, "Member", 10, ("Segment name", "Filters", "Visibility"), "save a filter and apply it to any dashboard"),
        ),
    ),
)

# fmt: on

#: SLA uptime commitment by plan: (current, superseded 2025 version).
UPTIME: tuple[tuple[str, str], ...] = (
    ("99.5%", "99.0%"),
    ("99.5%", "99.5%"),
    ("99.9%", "99.5%"),
    ("99.95%", "99.9%"),
)

#: First-response targets by plan for severity 1, 2 and 3.
RESPONSE_TARGETS: tuple[tuple[str, str, str], ...] = (
    ("2 business days", "2 business days", "2 business days"),
    ("8 business hours", "1 business day", "2 business days"),
    ("2 hours", "8 business hours", "1 business day"),
    ("30 minutes", "4 hours", "1 business day"),
)
OLD_BUSINESS_SEV1 = "4 hours"

#: Months covered by release notes, oldest first.
RELEASE_MONTHS: tuple[tuple[int, int], ...] = (
    (2025, 12),
    (2026, 1),
    (2026, 2),
    (2026, 3),
    (2026, 4),
    (2026, 5),
    (2026, 6),
    (2026, 7),
    (2026, 8),
    (2026, 9),
    (2026, 10),
    (2026, 11),
)


def limit_code(product: Product, index: int) -> str:
    """Error shown when a feature's plan limit is reached."""
    return f"{product.prefix}-42{index + 1:02d}"


FAILURE_MODES: tuple[str, ...] = ("permission", "validation", "timeout", "conflict")
_FAILURE_SERIES = {"permission": 43, "validation": 44, "timeout": 45, "conflict": 49}


def failure_mode(index: int) -> str:
    return FAILURE_MODES[index % len(FAILURE_MODES)]


def failure_code(product: Product, index: int) -> str:
    """Second error code of a feature; its meaning depends on the failure mode."""
    return f"{product.prefix}-{_FAILURE_SERIES[failure_mode(index)]}{index + 1:02d}"
